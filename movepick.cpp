// =====================================================================
// movepick.cpp
// =====================================================================
#include "movepick.h"
#include "eval.h"
#include "see.h"

// ---------------------------------------------------------------------
// Construction: validate the TT move (it may come from a hash collision) and pick the first stage.
// ---------------------------------------------------------------------
MovePicker::MovePicker(const Position& p, Move tt, const Move* killers, const History& h,
                       const PieceToHistory* const* c)
    : pos(p), hist(h) {
    cont[0] = c[0];
    cont[1] = c[1];
    cont[2] = c[2];
    killer[0] = killers[0];
    killer[1] = killers[1];
    ttMove = (tt != MOVE_NONE && isPseudoLegal(pos, tt)) ? tt : MOVE_NONE;
    stage = pos.inCheck() ? EVASION_TT : MAIN_TT;
}

MovePicker::MovePicker(const Position& p, Move tt, const History& h) : pos(p), hist(h) {
    const bool inCheck = pos.inCheck();
    // Outside of check, quiescence only wants "noisy" moves.
    const bool noisy = is_capture(tt) || (is_promotion(tt) && promotion_type(tt) == QUEEN);
    ttMove = (tt != MOVE_NONE && isPseudoLegal(pos, tt) && (inCheck || noisy)) ? tt : MOVE_NONE;
    stage = inCheck ? EVASION_TT : QS_TT;
}

// ---------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------
// Captures: Most Valuable Victim first, adjusted by what capture history has learned about this
// (piece, square, victim) combination. Queen promotions get a big bonus.
void MovePicker::scoreCaptures(const MoveList& list) {
    cur = end = 0;
    for (Move m : list) {
        int s = 0;
        if (is_capture(m)) {
            const PieceType victim = (move_flag(m) == EP_CAPTURE) ? PAWN : type_of(pos.pieceOn(to_sq(m)));
            s = 7 * PieceValue[victim] + hist.captureHist[pos.pieceOn(from_sq(m))][to_sq(m)][victim];
        }
        if (is_promotion(m)) s += 7 * PieceValue[promotion_type(m)];
        moves[end++] = {m, s};
    }
}

// Quiet moves: general success of the move + how well it works as a reply to ply-1, ply-2, ply-4.
void MovePicker::scoreQuiets(const MoveList& list) {
    cur = end = 0;
    const Color us = pos.sideToMove();
    for (Move m : list) {
        const Piece pc = pos.pieceOn(from_sq(m));
        const Square to = to_sq(m);
        int s = 2 * hist.butterfly[us][from_sq(m)][to];
        if (cont[0]) s += 2 * (*cont[0])[pc][to];
        if (cont[1]) s += (*cont[1])[pc][to];
        if (cont[2]) s += (*cont[2])[pc][to];
        if (is_promotion(m)) s -= 100000;   // under-promotions: only after everything else
        moves[end++] = {m, s};
    }
}

void MovePicker::scoreEvasions(const MoveList& list) {
    cur = end = 0;
    const Color us = pos.sideToMove();
    for (Move m : list) {
        int s;
        if (is_capture(m)) {
            const PieceType victim = (move_flag(m) == EP_CAPTURE) ? PAWN : type_of(pos.pieceOn(to_sq(m)));
            s = 1000000 + PieceValue[victim] * 16 - int(type_of(pos.pieceOn(from_sq(m))));
        } else {
            s = hist.butterfly[us][from_sq(m)][to_sq(m)];
        }
        moves[end++] = {m, s};
    }
}

// Selection sort, one step at a time: a cutoff usually comes after 1-3 moves, so sorting
// everything up front would waste time.
Move MovePicker::pickBest() {
    int best = cur;
    for (int i = cur + 1; i < end; ++i)
        if (moves[i].score > moves[best].score) best = i;
    std::swap(moves[cur], moves[best]);
    return moves[cur++].move;
}

bool MovePicker::validKiller(Move k) const {
    // Killers come from sibling nodes: they must be valid HERE, and quiet.
    return k != MOVE_NONE && k != ttMove && !is_promotion(k) && isPseudoLegal(pos, k);
}

// ---------------------------------------------------------------------
// The state machine
// ---------------------------------------------------------------------
Move MovePicker::next() {
    lastBad = false;
    while (true) {
        switch (stage) {
        case MAIN_TT:
        case EVASION_TT:
        case QS_TT:
            stage = Stage(stage + 1);
            if (ttMove != MOVE_NONE) return ttMove;
            break;

        case CAPTURE_INIT: {
            MoveList list;
            generate<CAPTURES>(pos, list);
            scoreCaptures(list);
            stage = GOOD_CAPTURE;
            break;
        }
        case GOOD_CAPTURE:
            while (cur < end) {
                Move m = pickBest();
                if (m == ttMove) continue;
                if (seeGE(pos, m, 0)) return m;      // wins or breaks even
                bad[badEnd++] = m;                   // loses material: try it last
            }
            stage = KILLER_1;
            break;

        case KILLER_1:
            if (quietsSkipped) { stage = BAD_CAPTURE; break; }
            stage = KILLER_2;
            if (validKiller(killer[0])) return killer[0];
            break;
        case KILLER_2:
            if (quietsSkipped) { stage = BAD_CAPTURE; break; }
            stage = QUIET_INIT;
            if (killer[1] != killer[0] && validKiller(killer[1])) return killer[1];
            break;

        case QUIET_INIT: {
            if (quietsSkipped) { stage = BAD_CAPTURE; break; }   // never even generate them
            MoveList list;
            generate<QUIETS>(pos, list);
            scoreQuiets(list);
            stage = QUIET;
            break;
        }
        case QUIET:
            while (!quietsSkipped && cur < end) {
                Move m = pickBest();
                if (m == ttMove || m == killer[0] || m == killer[1]) continue;   // already tried
                return m;
            }
            stage = BAD_CAPTURE;
            break;

        case BAD_CAPTURE:
            if (badCur < badEnd) return bad[badCur++];
            stage = DONE;
            break;

        case EVASION_INIT: {
            MoveList list;
            generate<ALL>(pos, list);                // in check, this yields only evasions
            scoreEvasions(list);
            stage = EVASION;
            break;
        }
        case EVASION:
            while (cur < end) {
                Move m = pickBest();
                if (m == ttMove) continue;
                return m;
            }
            stage = DONE;
            break;

        case QS_INIT: {
            MoveList list;
            generate<CAPTURES>(pos, list);
            scoreCaptures(list);
            stage = QS_CAPTURE;
            break;
        }
        case QS_CAPTURE:
            while (cur < end) {
                Move m = pickBest();
                if (m == ttMove) continue;
                if (is_promotion(m) || seeGE(pos, m, 0)) return m;
                bad[badEnd++] = m;                   // losing capture: only worth a look if it gives check
            }
            stage = QS_BAD;
            break;

        case QS_BAD:
            if (badCur < badEnd) { lastBad = true; return bad[badCur++]; }
            stage = DONE;
            break;

        case DONE:
            return MOVE_NONE;
        }
    }
}
