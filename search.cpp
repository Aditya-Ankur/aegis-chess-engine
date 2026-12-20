// =====================================================================
// search.cpp  -  Part 3
//
//   Searcher   : one search worker (one per thread). Iterative deepening, PVS alpha-beta,
//                quiescence, and all the pruning / reduction / extension techniques.
//   ThreadPool : owns the workers, handles time management and Lazy SMP.
//
// IDEA OF THIS PART: alpha-beta already skips lines that cannot matter, but it still searches
// every plausible move to full depth. The techniques below make the search *selective*:
// spend depth where the game is tactical or critical, and almost none where a move is
// obviously irrelevant. Each technique is a bet ("this move is probably bad"), and the bet is
// cheap to verify (a shallow search) or to repair (re-search at full depth if it was wrong).
// =====================================================================
#include "search.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include "eval.h"
#include "history.h"
#include "movegen.h"
#include "movepick.h"
#include "nnue.h"
#ifdef AEGIS_SF19
#include "sf19/bridge.h"
#endif
#include "params.h"
#include "score.h"
#include "see.h"
#include "tt.h"
#ifdef AEGIS_SYZYGY
#include "syzygy.h"
#endif

namespace {

// ---------------------------------------------------------------------
// Late-move-reduction tables: how many plies to shave off the search of the Nth move at depth D.
// Grows with ln(depth) * ln(moveCount): late moves at high depth are reduced the most.
// ---------------------------------------------------------------------
constexpr int LMR_SCALE = 1024;
int lmrQuiet[64][64];   // fixed-point 1/1024 ply
int lmrNoisy[64][64];   // fixed-point 1/1024 ply

inline int historyBonus(int depth) { return std::min(SP.histBonusMult * depth - SP.histBonusBase, SP.histBonusMax); }

// UCI wants "cp 35" or "mate 3" (moves; negative when we are the one being mated).
std::string scoreToUci(int score) {
    if (score >= MATE_IN_MAX)  return "mate " + std::to_string((MATE - score + 1) / 2);
    if (score <= -MATE_IN_MAX) return "mate -" + std::to_string((MATE + score + 1) / 2);
    return "cp " + std::to_string(score);
}

inline bool hasNonPawnMaterial(const Position& pos, Color c) {
    return (pos.pieces(c) & ~(pos.pieces(PAWN) | pos.pieces(KING))) != 0;
}

}  // namespace

// Rebuilds the reduction tables from the current parameters (also called when an option changes).
void initSearchTables() {
    for (int d = 1; d < 64; ++d)
        for (int m = 1; m < 64; ++m) {
            const double l = std::log(double(d)) * std::log(double(m));
            lmrQuiet[d][m] = int(LMR_SCALE * (SP.lmrQuietBase / 100.0 + l / (SP.lmrQuietDiv / 100.0)));
            lmrNoisy[d][m] = int(LMR_SCALE * (l / (SP.lmrNoisyDiv / 100.0)));
        }
}
namespace { struct TablesInit { TablesInit() { initSearchTables(); } } tablesInit; }

// =====================================================================
// Searcher - one worker
// =====================================================================
class Searcher {
public:
    Searcher(ThreadPool& p, int index)
        : pool(p), id(index), isMain(index == 0), hist(std::make_unique<History>()) {
        clearCorrHist();
    }

    void setup(const Position& root, const Limits& lim);
    void iterate();                                   // iterative deepening loop
    void clear() { hist->clear(); clearCorrHist(); }
    Move best() const { return rootBest; }
    int  score() const { return lastValue; }
    int  depthDone() const { return completedDepth; }
    uint64_t publishedNodes() const { return published.load(std::memory_order_relaxed); }
    uint64_t exactNodes() const { return nodes; }

private:
    template <bool PV> int search(int depth, int alpha, int beta, int ply, bool cutNode);
    template <bool PV> int qsearch(int alpha, int beta, int ply);

    // All moves go through these so the NNUE accumulator stack always mirrors the position.
    void doMove(Move m)   { pos.makeMove(m);      nn.push(pos.lastDirty()); }
    void undoMove(Move m) { pos.unmakeMove(m);    nn.pop(); }
    void doNull()         { pos.makeNullMove();   nn.push(pos.lastDirty()); }
    void undoNull()       { pos.unmakeNullMove(); nn.pop(); }
    int  evalPos();                          // NNUE if a network is loaded, else the classical eval
    int  correctedEval(int raw) const;       // raw eval + learned correction for this pawn structure
#ifdef AEGIS_SYZYGY
    // WDL is exact immediately after a capture or pawn move. Other clocks
    // require DTZ, which is only probed at the root.
    int tableScore(int ply) {
        if (pos.halfmoveClock() || popcount(pos.pieces()) > Syzygy::maxPieces) return VALUE_NONE;
        const int score = Syzygy::probeWdl(pos, ply);
        if (score != VALUE_NONE) ++tbHits;
        return score;
    }
    uint64_t tbHits = 0;
#endif

    void checkLimits();
    void printInfo(int depth, int score) const;
    void updateStats(const StackEntry* ss, Move best, int depth, int ply,
                     const Move* quiets, int quietCount, const Move* caps, int capCount);
    void updateQuietHistories(const StackEntry* ss, Move m, int bonus);
    void updateCaptureHistory(Move m, int bonus);

    ThreadPool& pool;
    const int   id;
    const bool  isMain;

    Position pos;                            // private copy of the root position
    Limits   limits;
    std::unique_ptr<History> hist;           // heap allocated: ~2 MB per thread
    StackEntry stack[MAX_PLY + 2 * STACK_OFFSET + 4];

    uint64_t nodes = 0;                      // exact count (only this thread writes it)
    std::atomic<uint64_t> published{0};      // copy of `nodes`, refreshed every 2048 nodes, readable by others
    int      seldepth = 0;
    int      completedDepth = 0;
    bool     stopped = false;                // set when this thread must unwind immediately
    Move     rootBest = MOVE_NONE;
    int      lastValue = 0;                  // score of the last completed iteration
#ifdef AEGIS_SF19
    SFBridge::Stack nn;
#else
    NNUE::AccumulatorStack nn;
#endif

    // Correction history: how much the search result usually differs from the static eval for a
    // given pawn/non-pawn/minor/major piece structure (in 1/64 cp, up to +/-192 cp per table).
    static constexpr int CORR_SIZE  = 16384;
    static constexpr int CORR_GRAIN = 64;
    static constexpr int CORR_MAX_CP = 192;
    static constexpr int CORR_LIMIT = CORR_MAX_CP * CORR_GRAIN;
    int16_t  corrHist[COLOR_NB][CORR_SIZE];
    int16_t  nonPawnCorrHist[COLOR_NB][COLOR_NB][CORR_SIZE];
    int16_t  minorCorrHist[COLOR_NB][CORR_SIZE];
    int16_t  majorCorrHist[COLOR_NB][CORR_SIZE];
    void clearCorrHist() {
        std::memset(corrHist, 0, sizeof(corrHist));
        std::memset(nonPawnCorrHist, 0, sizeof(nonPawnCorrHist));
        std::memset(minorCorrHist, 0, sizeof(minorCorrHist));
        std::memset(majorCorrHist, 0, sizeof(majorCorrHist));
    }
    static void updateCorr(int16_t& entry, int diff, int w) {
        entry = int16_t(std::clamp((int(entry) * (256 - w) + diff * w) / 256, -CORR_LIMIT, CORR_LIMIT));
    }
    uint64_t rootMoveNodes[SQUARE_NB * SQUARE_NB];   // nodes spent under each root move (time management)

    // Triangular principal-variation table: pv[ply][ply..pvLen[ply]) is the best line from `ply`.
    Move pv[MAX_PLY + 2][MAX_PLY + 2];
    int  pvLen[MAX_PLY + 2];
};

void Searcher::setup(const Position& root, const Limits& lim) {
    pos = root;
    limits = lim;
    nodes = 0;
#ifdef AEGIS_SYZYGY
    tbHits = 0;
#endif
    published.store(0, std::memory_order_relaxed);
    seldepth = 0;
    completedDepth = 0;
    stopped = false;
    hist->clearKillers();

    // Sentinel stack entries (the 4 plies "before" the root) so look-backs are always valid.
    for (StackEntry& e : stack) {
        e.currentMove = MOVE_NONE;
        e.excluded = MOVE_NONE;
        e.movedPiece = NO_PIECE;
        e.staticEval = VALUE_NONE;
        e.doubleExtensions = 0;
        e.cont = &hist->contHist[NO_PIECE][0];
    }

    nn.reset(pos);
    lastValue = 0;

    MoveList l;
    generateLegal(pos, l);
    rootBest = l.size() ? l.moves[0] : MOVE_NONE;   // fallback in case we are stopped very early
}

int Searcher::evalPos() {
#ifdef AEGIS_SF19
    if (!SFBridge::enabled && !NNUE::isLoaded()) return evaluate(pos);
#else
    if (!NNUE::isLoaded()) return evaluate(pos);
#endif
    int v = nn.evaluate(pos);
    v = v * (200 - std::min(pos.halfmoveClock(), 100)) / 200;   // drift toward 0 as the 50-move rule nears
    return std::clamp(v, -MATE_IN_MAX + 1, MATE_IN_MAX - 1);
}

int Searcher::correctedEval(int raw) const {
    if (!SP.useCorrHist) return raw;
    const Color us = pos.sideToMove();
    const int p  = corrHist[us][pos.pawnKey() & (CORR_SIZE - 1)];
    const int nw = nonPawnCorrHist[WHITE][us][pos.nonPawnKey(WHITE) & (CORR_SIZE - 1)];
    const int nb = nonPawnCorrHist[BLACK][us][pos.nonPawnKey(BLACK) & (CORR_SIZE - 1)];
    const int mn = minorCorrHist[us][pos.minorKey() & (CORR_SIZE - 1)];
    const int mj = majorCorrHist[us][pos.majorKey() & (CORR_SIZE - 1)];
    // Normalized weights sum to 32 (no overshoot). Max correction +/-192 cp.
    const int corr = (10 * p + 7 * nw + 7 * nb + 4 * mn + 4 * mj) / (32 * CORR_GRAIN);
    return std::clamp(raw + corr, -MATE_IN_MAX + 1, MATE_IN_MAX - 1);
}

// Called every 2048 nodes (reading the clock on every node would be slow).
void Searcher::checkLimits() {
    published.store(nodes, std::memory_order_relaxed);
    if (isMain && completedDepth < 1) return;       // the main thread always finishes depth 1
    if (pool.abort.load(std::memory_order_relaxed)) { stopped = true; return; }
    if (!isMain) return;                            // only the main thread watches the clock
    if (pool.limits.nodes && pool.nodes() >= pool.limits.nodes) { pool.abort = true; stopped = true; return; }
    if (pool.timed && pool.elapsedMs() >= pool.maximum)         { pool.abort = true; stopped = true; return; }
}

// ---------------------------------------------------------------------
// History updates
// ---------------------------------------------------------------------
void Searcher::updateQuietHistories(const StackEntry* ss, Move m, int bonus) {
    const Color  us = pos.sideToMove();
    const Piece  pc = pos.pieceOn(from_sq(m));
    const Square to = to_sq(m);
    updateHistory(hist->butterfly[us][from_sq(m)][to], bonus);
    if (ss[-1].movedPiece != NO_PIECE) updateHistory((*ss[-1].cont)[pc][to], bonus);   // reply to previous move
    if (ss[-2].movedPiece != NO_PIECE) updateHistory((*ss[-2].cont)[pc][to], bonus);   // follow-up to our last move
    if (ss[-4].movedPiece != NO_PIECE) updateHistory((*ss[-4].cont)[pc][to], bonus);   // follow-up to 2 turns ago
}

void Searcher::updateCaptureHistory(Move m, int bonus) {
    const Piece pc = pos.pieceOn(from_sq(m));
    const PieceType victim = (move_flag(m) == EP_CAPTURE) ? PAWN : type_of(pos.pieceOn(to_sq(m)));
    updateHistory(hist->captureHist[pc][to_sq(m)][victim], bonus);
}

// After a beta cutoff by `best`: reward it, and penalise every move of the same kind that was
// tried earlier and did NOT cut off. (Called with the position BEFORE `best` is made.)
void Searcher::updateStats(const StackEntry* ss, Move best, int depth, int ply,
                           const Move* quiets, int quietCount, const Move* caps, int capCount) {
    const int bonus = historyBonus(depth);
    if (!is_capture(best) && !is_promotion(best)) {
        if (hist->killers[ply][0] != best) {                 // killer: remember for sibling nodes
            hist->killers[ply][1] = hist->killers[ply][0];
            hist->killers[ply][0] = best;
        }
        updateQuietHistories(ss, best, bonus);
        for (int i = 0; i < quietCount; ++i) updateQuietHistories(ss, quiets[i], -bonus);
    } else if (is_capture(best)) {
        updateCaptureHistory(best, bonus);
    }
    for (int i = 0; i < capCount; ++i) updateCaptureHistory(caps[i], -bonus);
}

// ---------------------------------------------------------------------
// Quiescence search (unchanged idea from Part 2): keep playing captures until the position is
// quiet, so the static evaluation is not taken in the middle of an exchange.
// ---------------------------------------------------------------------
template <bool PV>
int Searcher::qsearch(int alpha, int beta, int ply) {
    pvLen[ply] = ply;
    ++nodes;
    if ((nodes & 2047) == 0) checkLimits();
    if (stopped) return 0;
    if (ply > seldepth) seldepth = ply;

    const bool inCheck = pos.inCheck();

    if (pos.isRepetition(ply) || insufficientMaterial(pos)) return 0;
    if (pos.halfmoveClock() >= 100) {
        if (!inCheck) return 0;
        MoveList l;
        generateLegal(pos, l);
        return l.size() ? 0 : -MATE + ply;       // checkmate takes precedence over the 50-move rule
    }
#ifdef AEGIS_SYZYGY
    if (const int score = tableScore(ply); score != VALUE_NONE) return score;
#endif
    if (ply >= MAX_PLY - 1) return inCheck ? 0 : evalPos();

    const Key key = pos.key();
    const TTData tt = pool.tt->probe(key, ply);
    if (!PV && tt.found &&
        (tt.bound == BOUND_EXACT ||
         (tt.bound == BOUND_LOWER && tt.score >= beta) ||
         (tt.bound == BOUND_UPPER && tt.score <= alpha)))
        return tt.score;

    int best, eval = VALUE_NONE, rawEval = VALUE_NONE;
    if (inCheck) {
        best = -INF;                              // no standing pat when in check: we must escape
    } else {
        rawEval = (tt.found && tt.eval != VALUE_NONE) ? tt.eval : evalPos();
        eval = correctedEval(rawEval);
        best = eval;                              // "stand pat": not capturing is always an option
        if (best >= beta) return best;
        if (PV && best > alpha) alpha = best;
    }

    const int origAlpha = alpha;
    MovePicker mp(pos, tt.move, *hist);
    Move bestMove = MOVE_NONE;
    int moveCount = 0;
    Move m;

    while ((m = mp.next()) != MOVE_NONE) {
        if (!pos.isLegal(m)) continue;
        ++moveCount;

        // A losing capture (SEE < 0) is normally not worth searching in quiescence. BUT if it gives
        // check it may still be a winning sacrifice or even mate (e.g. Qxh7#), so it is looked at.
        const bool badCapture = mp.lastWasBadCapture();

        // Delta pruning: even winning the captured piece plus a margin cannot reach alpha.
        if (!inCheck && !badCapture && !is_promotion(m)) {
            const int victim = (move_flag(m) == EP_CAPTURE) ? PAWN : type_of(pos.pieceOn(to_sq(m)));
            if (eval + PieceValue[victim] + 200 <= alpha) continue;
        }

        doMove(m);
        if (badCapture && !pos.inCheck()) {      // losing and not even a check: skip it after all
            undoMove(m);
            continue;
        }
        pool.tt->prefetch(pos.key());
        if (PV) pvLen[ply + 1] = ply + 1;
        const int score = -qsearch<PV>(-beta, -alpha, ply + 1);
        undoMove(m);
        if (stopped) return 0;

        if (score > best) {
            best = score;
            if (score > alpha) {
                bestMove = m;
                if (PV) {
                    pv[ply][ply] = m;
                    for (int j = ply + 1; j < pvLen[ply + 1]; ++j) pv[ply][j] = pv[ply + 1][j];
                    pvLen[ply] = pvLen[ply + 1];
                }
                alpha = score;
                if (alpha >= beta) break;
            }
        }
    }

    if (inCheck && moveCount == 0) return -MATE + ply;   // in check with no legal move: checkmate

    const Bound b = best >= beta ? BOUND_LOWER : (best > origAlpha ? BOUND_EXACT : BOUND_UPPER);
    pool.tt->store(key, bestMove, best, rawEval, 0, b, ply, PV);
    return best;
}

// ---------------------------------------------------------------------
// Main alpha-beta search (negamax, fail-soft, principal variation search).
// Basics are explained in Part 2; the comments below focus on what Part 3 adds.
//
//   cutNode : we expect this node to fail HIGH (a "cut" node: one good move is enough).
//             Its opposite is an "all" node (every move fails low, so all must be examined).
//             Reductions are more aggressive at cut nodes, where we only need ONE good move.
// ---------------------------------------------------------------------
template <bool PV>
int Searcher::search(int depth, int alpha, int beta, int ply, bool cutNode) {
    pvLen[ply] = ply;
    if (depth <= 0) return qsearch<PV>(alpha, beta, ply);

    ++nodes;
    if ((nodes & 2047) == 0) checkLimits();
    if (stopped) return 0;
    if (ply > seldepth) seldepth = ply;

    StackEntry* ss = stack + STACK_OFFSET + ply;
    const bool  root = (ply == 0);
    const bool  inCheck = pos.inCheck();
    const Color us = pos.sideToMove();
    const Move  excluded = ss->excluded;          // non-empty only inside a singular-extension search
    (ss + 1)->excluded = MOVE_NONE;
    (ss + 1)->doubleExtensions = ss->doubleExtensions;

    if (!root) {
        // --- draws ---
        if (pos.isRepetition(ply) || insufficientMaterial(pos)) return 0;
        if (pos.halfmoveClock() >= 100) {
            if (!inCheck) return 0;
            MoveList l;
            generateLegal(pos, l);
            return l.size() ? 0 : -MATE + ply;
        }
#ifdef AEGIS_SYZYGY
        if (!excluded) {
            if (const int score = tableScore(ply); score != VALUE_NONE) return score;
        }
#endif
        if (ply >= MAX_PLY - 1) return inCheck ? 0 : evalPos();

        // --- mate distance pruning ---
        alpha = std::max(alpha, -MATE + ply);
        beta  = std::min(beta, MATE - ply - 1);
        if (alpha >= beta) return alpha;
    }

    // --- transposition table ---
    const Key key = pos.key();
    const TTData tt = pool.tt->probe(key, ply);
    // (inside a singular search the TT move is the excluded one, so don't use it)
    Move ttMove = excluded ? MOVE_NONE : (root ? rootBest : tt.move);

    if (!PV && !excluded && tt.found && tt.depth >= depth &&
        (tt.bound == BOUND_EXACT ||
         (tt.bound == BOUND_LOWER && tt.score >= beta) ||
         (tt.bound == BOUND_UPPER && tt.score <= alpha)))
        return tt.score;

    // --- static evaluation ---
    // ttPv: this node is (or once was) on the principal variation. Such nodes are where the real
    // decisions are made, so they are pruned and reduced less.
    const bool ttPv = PV || (SP.useTtPv && tt.found && tt.pv);

    int eval, rawEval = VALUE_NONE;
    if (inCheck) {
        ss->staticEval = eval = VALUE_NONE;
    } else {
        rawEval = (tt.found && tt.eval != VALUE_NONE) ? tt.eval : evalPos();
        ss->staticEval = eval = correctedEval(rawEval);
        // A TT score from a deeper search is a better estimate than the raw static eval,
        // as long as its bound points the right way.
        if (tt.found && tt.score != VALUE_NONE &&
            (tt.bound & (tt.score > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = tt.score;
    }

    // "improving": is our static eval better than two plies ago (our previous turn)?
    // If we are improving we can be more aggressive about pruning, and less about reducing.
    bool improving = true;
    if (!inCheck) {
        if ((ss - 2)->staticEval != VALUE_NONE)      improving = ss->staticEval > (ss - 2)->staticEval;
        else if ((ss - 4)->staticEval != VALUE_NONE) improving = ss->staticEval > (ss - 4)->staticEval;
    }

    // While alpha is a MATE score we are trying to prove a forced mate. Static-eval based guesses
    // ("this node looks hopeless compared to alpha") are meaningless then: the eval of a position
    // that is mate in 2 looks nothing like a mate score. So those prunings are switched off.
    const bool mateSearch = alpha >= MATE_IN_MAX;

    // --- internal iterative reduction (IIR) ---
    // No TT move means we know little about this node and move ordering will be poor.
    // Searching it a bit shallower is cheap, and stores a move in the TT for the next visit.
    if (depth >= 4 && !ttMove && !excluded && (PV || cutNode)) --depth;

    // =================================================================
    // Pruning of the whole node, before looking at any move (only in non-PV, non-check nodes)
    // =================================================================
    if (!PV && !inCheck && !excluded) {

        // --- reverse futility pruning (static null move) ---
        // Our static eval is already far above beta: the opponent would not allow this
        // position, and a shallow search would almost surely agree. Return the eval.
        if (depth <= 8 && !ttPv && eval < MATE_IN_MAX && beta > -MATE_IN_MAX &&
            eval - (SP.rfpMargin * depth - (improving ? SP.rfpImproving : 0)) >= beta)
            return eval;

        // --- null move pruning ---
        // Give the opponent a free move. If we are STILL above beta after that, then a real
        // move would surely be too, so cut off. Skipped when:
        //   * the previous move was already a null move (never two in a row),
        //   * we have only pawns and a king (zugzwang: passing really can be the best move).
        if (ss[-1].currentMove != MOVE_NULL && depth >= 3 && eval >= beta &&
            beta > -MATE_IN_MAX && hasNonPawnMaterial(pos, us)) {
            const int R = SP.nmpBase + depth / SP.nmpDepthDiv + std::min((eval - beta) / SP.nmpEvalDiv, 3);   // deeper & more confident => reduce more
            ss->currentMove = MOVE_NULL;
            ss->movedPiece = NO_PIECE;
            ss->cont = &hist->contHist[NO_PIECE][0];
            doNull();
            const int v = -search<false>(depth - R, -beta, -beta + 1, ply + 1, !cutNode);
            undoNull();
            if (stopped) return 0;
            if (v >= beta) return v >= MATE_IN_MAX ? beta : v;   // never trust an unverified mate score
        }

        // --- ProbCut ---
        // If a capture beats beta by a clear margin even in a quick search, the full-depth search
        // would almost surely fail high too. Check it cheaply (quiescence first, then a search
        // 4 plies shallower) and cut the whole node if it holds up.
        const int probCutBeta = beta + SP.probcutMargin;
        if (SP.useProbCut && depth >= 5 && !mateSearch && std::abs(beta) < MATE_IN_MAX &&
            !(tt.found && tt.depth >= depth - 3 && tt.score != VALUE_NONE && tt.score < probCutBeta)) {
            MovePicker pmp(pos, ttMove, *hist);                       // captures and queen promotions only
            Move pm;
            while ((pm = pmp.next()) != MOVE_NONE) {
                if (!pos.isLegal(pm) || !seeGE(pos, pm, probCutBeta - ss->staticEval)) continue;
                const Piece ppc = pos.pieceOn(from_sq(pm));
                ss->currentMove = pm;
                ss->movedPiece = ppc;
                ss->cont = &hist->contHist[ppc][to_sq(pm)];
                doMove(pm);
                int v = -qsearch<false>(-probCutBeta, -probCutBeta + 1, ply + 1);
                if (v >= probCutBeta)
                    v = -search<false>(depth - 4, -probCutBeta, -probCutBeta + 1, ply + 1, !cutNode);
                undoMove(pm);
                if (stopped) return 0;
                if (v >= probCutBeta) {
                    pool.tt->store(key, pm, v - (probCutBeta - beta), rawEval, depth - 3, BOUND_LOWER, ply, ttPv);
                    return v - (probCutBeta - beta);
                }
            }
        }
    }

    // =================================================================
    // Move loop
    // =================================================================
    const PieceToHistory* cont[3] = {ss[-1].cont, ss[-2].cont, ss[-4].cont};
    MovePicker mp(pos, ttMove, hist->killers[ply], *hist, cont);

    const int origAlpha = alpha;
    int  best = -INF;
    Move bestMove = MOVE_NONE;
    int  moveCount = 0;
    Move quiets[64];  int quietCount = 0;     // tried quiet moves (for the history penalty)
    Move caps[32];    int capCount = 0;       // tried captures (same)
    // Late move pruning: after this many moves at low depth, the remaining quiets are ignored.
    const int lmpLimit = improving ? SP.lmpBase + depth * depth : (SP.lmpBase + depth * depth) / 2;
    Move m;

    while ((m = mp.next()) != MOVE_NONE) {
        if (m == excluded) continue;
        if (!pos.isLegal(m)) continue;
        ++moveCount;

        const bool   noisy = is_capture(m) || is_promotion(m);
        const Piece  pc = pos.pieceOn(from_sq(m));
        const Square to = to_sq(m);

        // -------------------------------------------------------------
        // Per-move pruning. Only when we are not being mated and have real material (so
        // zugzwang-ish endgames are searched properly), and never at the root.
        // A move that turns out to GIVE CHECK is exempt (decided after making it, below).
        // -------------------------------------------------------------
        bool pruneUnlessCheck = false;
        if (!root && !mateSearch && best > -MATE_IN_MAX && hasNonPawnMaterial(pos, us)) {
            const int rBase = noisy ? lmrNoisy[std::min(depth, 63)][std::min(moveCount, 63)]
                                    : lmrQuiet[std::min(depth, 63)][std::min(moveCount, 63)];
            const int lmrDepth = std::max(0, depth - 1 - rBase / LMR_SCALE);     // roughly the depth this move would get

            if (noisy) {
                // SEE pruning: a capture that loses too much material at low depth.
                if (depth <= 8 && !seeGE(pos, m, -SP.seeNoisyMult * depth)) pruneUnlessCheck = true;
            } else if (!PV && !inCheck) {
                if (depth <= 8 && moveCount >= lmpLimit) {                       // late move pruning
                    mp.skipQuiets();
                    pruneUnlessCheck = true;
                } else if (lmrDepth <= 6 && eval + SP.futBase + SP.futMult * lmrDepth <= alpha) {   // futility pruning
                    mp.skipQuiets();
                    pruneUnlessCheck = true;
                } else if (SP.useHistPrune && lmrDepth <= 5 &&                       // history pruning: this move has failed before
                           2 * hist->butterfly[us][from_sq(m)][to] + 2 * (*cont[0])[pc][to] + (*cont[1])[pc][to] + (*cont[2])[pc][to] < -SP.histPruneMult * depth) {
                    pruneUnlessCheck = true;
                } else if (lmrDepth <= 8 && !seeGE(pos, m, -SP.seeQuietMult * lmrDepth)) {        // SEE pruning for quiets
                    pruneUnlessCheck = true;
                }
            }
        }

        // -------------------------------------------------------------
        // Singular extension. If the TT move is much better than every alternative, it is the
        // "only move" and deserves extra depth. Test: search all OTHER moves at reduced depth
        // against a bar slightly below the TT score. If they all fail low, the TT move is singular.
        // -------------------------------------------------------------
        int extension = 0;
        if (!root && depth >= 8 && m == ttMove && !excluded && tt.found &&
            tt.depth >= depth - 3 && (tt.bound & BOUND_LOWER) && std::abs(tt.score) < MATE_IN_MAX) {
            const int sBeta = tt.score - SP.singularMult * depth;
            const int sDepth = (depth - 1) / 2;
            ss->excluded = m;
            const int sv = search<false>(sDepth, sBeta - 1, sBeta, ply, cutNode);   // same position, m excluded
            ss->excluded = MOVE_NONE;
            if (stopped) return 0;
            if (sv < sBeta) {
                extension = 1;                                // singular: extend it
                if (!PV && sv < sBeta - 20 && ss->doubleExtensions <= 6)
                    extension = 2;                            // doubly singular: extend by 2 (capped per path)
            }
            else if (sBeta >= beta)     return sBeta;         // multi-cut: even others beat beta, so cut
            else if (tt.score >= beta)  extension = -2 + PV;  // not singular and TT fails high: stronger negative ext
            else if (cutNode)           extension = -2;       // not singular at cut node: reduce by 2
        }
        if (inCheck) extension = std::max(extension, 1);      // check extension

        // -------------------------------------------------------------
        // Make the move
        // -------------------------------------------------------------
        ss->currentMove = m;
        ss->movedPiece = pc;
        ss->cont = &hist->contHist[pc][to];
        (ss + 1)->doubleExtensions = ss->doubleExtensions + (extension == 2);
        const uint64_t nodesBefore = nodes;
        doMove(m);
        pool.tt->prefetch(pos.key());
        const bool givesCheck = pos.inCheck();

        if (pruneUnlessCheck && !givesCheck) {                // the pruning decision from above
            undoMove(m);
            continue;
        }

        const int newDepth = depth - 1 + extension;
        int score = 0;
        if (PV) pvLen[ply + 1] = ply + 1;

        // -------------------------------------------------------------
        // Late move reductions (LMR) + principal variation search
        //
        // Moves are ordered best-first, so the later ones are rarely better than what we
        // already have. Search them shallower first. If one unexpectedly beats alpha, search it
        // again at full depth to be sure ("re-search").
        // -------------------------------------------------------------
        if (depth >= 3 && moveCount > 1) {
            int r = noisy ? lmrNoisy[std::min(depth, 63)][std::min(moveCount, 63)]
                          : lmrQuiet[std::min(depth, 63)][std::min(moveCount, 63)];
            if (ttPv)       r -= LMR_SCALE;           // important lines (on the PV now or before): reduce less
            if (!improving) r += LMR_SCALE;           // position getting worse: reduce more
            if (cutNode)    r += LMR_SCALE;           // expected cut node: one good move is enough
            if (givesCheck) r -= LMR_SCALE;           // checks are forcing: reduce less
            if (!noisy) {
                if (ttMove && is_capture(ttMove)) r += LMR_SCALE;   // the TT move is a capture, so this quiet is likely worse
                // continuous fractional adjustment from history
                const int h = 2 * hist->butterfly[us][from_sq(m)][to] + 2 * (*cont[0])[pc][to] + (*cont[1])[pc][to] + (*cont[2])[pc][to];
                r -= std::clamp(h * LMR_SCALE / SP.lmrHistDiv, -2 * LMR_SCALE, 2 * LMR_SCALE);
            }
            const int d = std::clamp(newDepth - r / LMR_SCALE, 1, newDepth);

            score = -search<false>(d, -alpha - 1, -alpha, ply + 1, true);
            if (score > alpha && d < newDepth)        // the reduction was wrong: look properly
                score = -search<false>(newDepth, -alpha - 1, -alpha, ply + 1, !cutNode);
        } else if (!PV || moveCount > 1) {
            score = -search<false>(newDepth, -alpha - 1, -alpha, ply + 1, !cutNode);
        }
        // PV node: the first move, and any move that beat alpha in the null-window test, gets a full-window search.
        if (PV && (moveCount == 1 || (score > alpha && score < beta))) {
            pvLen[ply + 1] = ply + 1;
            score = -search<true>(newDepth, -beta, -alpha, ply + 1, false);
        }

        undoMove(m);
        if (stopped) return 0;
        if (root) rootMoveNodes[from_sq(m) * 64 + to_sq(m)] += nodes - nodesBefore;

        if (score > best) {
            best = score;
            if (score > alpha) {
                bestMove = m;
                if (PV) {   // copy the child's line below our move
                    pv[ply][ply] = m;
                    for (int j = ply + 1; j < pvLen[ply + 1]; ++j) pv[ply][j] = pv[ply + 1][j];
                    pvLen[ply] = pvLen[ply + 1];
                }
                alpha = score;
                if (alpha >= beta) {                       // beta cutoff
                    updateStats(ss, m, depth, ply, quiets, quietCount, caps, capCount);
                    break;
                }
            }
        }
        // Remember what was tried (and failed) for the history penalty.
        if (!noisy)                       { if (quietCount < 64) quiets[quietCount++] = m; }
        else if (is_capture(m))           { if (capCount < 32)   caps[capCount++] = m; }
    }

    if (moveCount == 0) return excluded ? alpha : (inCheck ? -MATE + ply : 0);   // mate / stalemate

    if (!excluded) {   // a singular-search result excludes a move, so it must not be stored
        const Bound b = best >= beta ? BOUND_LOWER : (best > origAlpha ? BOUND_EXACT : BOUND_UPPER);
        pool.tt->store(key, bestMove, best, rawEval, depth, b, ply, ttPv);

        // Correction history: learn how far the search result was from the raw static eval across
        // pawn, per-color non-pawn, minor, and major structures. Skipped when the result is only a
        // bound that says nothing new relative to the corrected static eval, on captures/promotions,
        // and for mate scores.
        if (SP.useCorrHist && !inCheck && std::abs(best) < MATE_IN_MAX &&
#ifdef AEGIS_SYZYGY
            std::abs(best) != Syzygy::WIN &&
#endif
            (bestMove == MOVE_NONE || (!is_capture(bestMove) && !is_promotion(bestMove))) &&
            !(b == BOUND_LOWER && best <= ss->staticEval) &&
            !(b == BOUND_UPPER && best >= ss->staticEval)) {
            const int diff = std::clamp(best - rawEval, -CORR_MAX_CP, CORR_MAX_CP) * CORR_GRAIN;
            const int w = std::min(depth + 1, 16);
            updateCorr(corrHist[us][pos.pawnKey() & (CORR_SIZE - 1)], diff, w);
            updateCorr(nonPawnCorrHist[WHITE][us][pos.nonPawnKey(WHITE) & (CORR_SIZE - 1)], diff, w);
            updateCorr(nonPawnCorrHist[BLACK][us][pos.nonPawnKey(BLACK) & (CORR_SIZE - 1)], diff, w);
            updateCorr(minorCorrHist[us][pos.minorKey() & (CORR_SIZE - 1)], diff, w);
            updateCorr(majorCorrHist[us][pos.majorKey() & (CORR_SIZE - 1)], diff, w);
        }
    }
    return best;
}

// ---------------------------------------------------------------------
// UCI "info" line (main thread only)
// ---------------------------------------------------------------------
void Searcher::printInfo(int depth, int score) const {
    if (pool.silent) return;
    const int64_t ms = pool.elapsedMs();
    const uint64_t total = pool.nodes();
    std::cout << "info depth " << depth << " seldepth " << seldepth
              << " score " << scoreToUci(score)
              << " nodes " << total
              << " nps " << (total * 1000 / std::max<int64_t>(1, ms))
              << " hashfull " << pool.tt->hashfull()
#ifdef AEGIS_SYZYGY
              << " tbhits " << tbHits
#endif
              << " time " << ms << " pv";
    for (int i = 0; i < pvLen[0]; ++i) std::cout << ' ' << moveToUci(pv[0][i]);
    std::cout << std::endl;
}

// ---------------------------------------------------------------------
// Iterative deepening driver (runs on every thread; only the main thread prints and
// manages the clock).
// ---------------------------------------------------------------------
void Searcher::iterate() {
    // Lazy SMP: helper threads skip some depths so that the threads are not all doing exactly
    // the same work at the same time (a classic trick: thread i skips in a thread-specific pattern).
    static const int skipSize[20]  = {1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
    static const int skipPhase[20] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

    int prevScore = 0;
    const int maxDepth = limits.depth > 0 ? std::min(limits.depth, MAX_PLY - 8) : MAX_PLY - 8;

    for (int depth = 1; depth <= maxDepth; ++depth) {
        if (!isMain) {
            const int i = (id - 1) % 20;
            if (((depth + skipPhase[i]) / skipSize[i]) % 2) continue;
        }

        const Move bestBefore = rootBest;
        std::memset(rootMoveNodes, 0, sizeof(rootMoveNodes));

        // Aspiration windows: assume the score stays close to the last iteration's. A narrow
        // window prunes much more; if the guess was wrong we widen it and search again.
        int delta = SP.aspDelta;
        int alpha = -INF, beta = INF;
        if (depth >= 5) {
            alpha = std::max(prevScore - delta, -INF);
            beta  = std::min(prevScore + delta, INF);
        }

        int value;
        while (true) {
            value = search<true>(depth, alpha, beta, 0, false);
            if (stopped) break;
            if (value <= alpha) {                // fail low: worse than hoped
                beta  = (alpha + beta) / 2;
                alpha = std::max(value - delta, -INF);
            } else if (value >= beta) {          // fail high: better than hoped
                beta = std::min(value + delta, INF);
                if (pvLen[0] > 0) rootBest = pv[0][0];
            } else {
                break;
            }
            delta += delta / 2;
        }

        if (stopped && depth > 1) break;         // discard the unfinished iteration

        completedDepth = depth;
        lastValue = value;
        published.store(nodes, std::memory_order_relaxed);
        if (pvLen[0] > 0) rootBest = pv[0][0];

        if (isMain) {
            printInfo(depth, value);

            if (limits.nodes && pool.nodes() >= limits.nodes) break;
            // A forced win found in N plies cannot get better with more depth.
            if (pool.timed && value >= MATE_IN_MAX && depth >= (MATE - value) + 2) break;

            // Time: stop starting new iterations once ~60% of the soft limit is used. Think longer
            // when the best move just changed or the score dropped (the position is unclear).
            if (pool.timed) {
                double scale = 1.0;
                if (depth > 1 && rootBest != bestBefore) scale *= 1.4;
                if (depth > 1 && value < prevScore - 25) scale *= 1.2;
                // If almost all the effort went into the best move, the decision is clear: save time.
                // If it was spread over many moves, the position is unclear: think longer.
                if (SP.useNodeTM && depth >= 8) {
                    uint64_t total = 0;
                    for (uint64_t n : rootMoveNodes) total += n;
                    if (total > 0) {
                        const double frac = double(rootMoveNodes[from_sq(rootBest) * 64 + to_sq(rootBest)]) / double(total);
                        scale *= std::clamp(1.55 - frac, 0.55, 1.5);
                    }
                }
                const double limit = std::min<double>(pool.maximum, pool.optimum * 0.6 * scale);
                if (pool.elapsedMs() >= limit) break;
            }
            if (pool.abort.load(std::memory_order_relaxed)) break;
        } else if (pool.abort.load(std::memory_order_relaxed)) {
            break;
        }
        prevScore = value;
    }
    published.store(nodes, std::memory_order_relaxed);
}

// =====================================================================
// ThreadPool
// =====================================================================
ThreadPool::ThreadPool() { setThreads(1); }
ThreadPool::~ThreadPool() = default;

void ThreadPool::setThreads(int n) {
    n = std::max(1, n);
    searchers.clear();
    for (int i = 0; i < n; ++i) searchers.push_back(std::make_unique<Searcher>(*this, i));
}

void ThreadPool::clear() {
    for (auto& s : searchers) s->clear();
}

void ThreadPool::stop() {
    uciStop.store(true, std::memory_order_relaxed);
    abort.store(true, std::memory_order_relaxed);
}

void ThreadPool::resetStop() {
    uciStop.store(false, std::memory_order_relaxed);
    abort.store(false, std::memory_order_relaxed);
}

uint64_t ThreadPool::nodes() const {
    uint64_t total = 0;
    for (const auto& s : searchers) total += s->publishedNodes();
    return total;
}

int64_t ThreadPool::elapsedMs() const {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now() - startTime).count();
}

// Decide how long we may think.
//   optimum : soft target (see Searcher::iterate)
//   maximum : hard cap; the search aborts mid-iteration when it is exceeded.
void ThreadPool::initTime(const Position& root) {
    timed = false;
    const Color us = root.sideToMove();
    if (limits.movetime > 0) {
        timed = true;
        optimum = maximum = std::max<int64_t>(1, limits.movetime - moveOverhead);
    } else if (limits.time[us] > 0 && !limits.infinite) {
        timed = true;
        const int64_t remaining = std::max<int64_t>(1, limits.time[us] - moveOverhead);
        const int mtg = limits.movestogo > 0 ? std::min(limits.movestogo, 40) : 28;
        const int64_t base = remaining / mtg + limits.inc[us] * 3 / 4;
        maximum = std::max<int64_t>(1, std::min(remaining * 6 / 10, base * 4));
        optimum = std::min(base, maximum);
    }
}

void ThreadPool::go(const Position& root, const Limits& lim) {
    limits = lim;
    startTime = std::chrono::steady_clock::now();
    tt->newSearch();
    initTime(root);

    MoveList rootMoves;
    generateLegal(root, rootMoves);
    if (rootMoves.size() == 0) {                 // checkmated or stalemated: nothing to play
        lastBest = MOVE_NONE; lastScore = 0; lastDepth = 0;
        if (!silent) std::cout << "bestmove 0000" << std::endl;
        return;
    }

#ifdef AEGIS_SYZYGY
    // Fathom root probing is single-threaded. Always validate its chosen
    // move against our legal list and fall back to search on missing data.
    const auto tb = Syzygy::probeRoot(root, rootMoves);
    if (tb.move != MOVE_NONE) {
        lastBest = tb.move;
        lastScore = tb.score;
        lastDepth = 0;
        if (!silent) {
            std::cout << "info string Syzygy " << (tb.score > 0 ? "win" : tb.score < 0 ? "loss" : "draw")
                      << " DTZ " << tb.dtz << "\ninfo depth 0 score " << scoreToUci(tb.score)
                      << " nodes 1 tbhits 1 time " << elapsedMs() << " pv " << moveToUci(tb.move) << std::endl;
            while (limits.infinite && !uciStop.load(std::memory_order_relaxed))
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::cout << "bestmove " << moveToUci(lastBest) << std::endl;
        }
        return;
    }
#endif
    for (auto& s : searchers) s->setup(root, limits);

    // Lazy SMP: helpers run the same iterative deepening on their own copy of the position;
    // the main thread (this one) also prints info and watches the clock.
    std::vector<std::thread> helpers;
    for (size_t i = 1; i < searchers.size(); ++i)
        helpers.emplace_back([this, i]() { searchers[i]->iterate(); });
    searchers[0]->iterate();

    abort.store(true, std::memory_order_relaxed);   // main is done: tell the helpers
    for (std::thread& t : helpers) t.join();

    // "go infinite" must not print bestmove until the GUI says "stop".
    while (limits.infinite && !uciStop.load(std::memory_order_relaxed))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));

    lastBest = searchers[0]->best();
    lastScore = searchers[0]->score();
    lastDepth = searchers[0]->depthDone();
    if (!silent) std::cout << "bestmove " << moveToUci(lastBest) << std::endl;
}
