// GPL-3.0-or-later. Stockfish 19 NNUE adapter for Aegis.
// The mirror holds only piece placement and side to move. Move legality,
// search, draw detection, time management and tablebases stay in Aegis.
#include "bridge.h"
#include "vendor/position.h"
#include "vendor/nnue/network.h"
#include "vendor/nnue/nnue_accumulator.h"
#include "vendor/nnue/nnue_misc.h"

namespace Stockfish {
using namespace Attacks;
#include "vendor/threats.inc"
}

namespace SFBridge {
namespace S = Stockfish;
namespace N = S::Eval::NNUE;
static std::unique_ptr<N::Network> model;

bool load(const std::filesystem::path& path) {
    S::Attacks::init();
    auto candidate = std::make_unique<N::Network>();
    N::EvalFile file;
    candidate->load_external({}, path, file);
    if (!file.current) return false;
    model = std::move(candidate);
    enabled = true;
    return true;
}

static_assert(int(W_PAWN) == int(S::W_PAWN) && int(B_KING) == int(S::B_KING));
static_assert(MAX_PLY + 8 <= S::MAX_PLY);

struct Stack::State {
    S::Position board{};
    N::AccumulatorCaches cache{*model};
    N::AccumulatorStack stack;
    DirtyPiece pending[MAX_PLY + 8];
    int top = 0, applied = 0;

    void reset(const Position& p) {
        board.~Position();
        new (&board) S::Position{};
        for (int i = 0; i < 64; ++i)
            if (auto pc = p.pieceOn(Square(i)))
                board.put_piece(S::Piece(pc), S::Square(i));
        top = applied = 0;
        stack.reset();
    }

    void apply(const DirtyPiece& d) {
        if (!d.n) return; // Null moves only change the output perspective.
        auto& changes = stack.push();
        auto& dp = changes.dirtyPiece;
        auto& pawns = changes.dirtyPawnPairs;
        auto* threats = &changes.dirtyThreats;
        for (auto c : {S::WHITE, S::BLACK}) pawns.before[c] = board.pieces(c, S::PAWN);

        // Aegis records victim first, then mover, then promoted piece or rook.
        const int last = d.n - 1;
        const bool promotion = d.from[last] < 0;
        const bool castle = d.n == 2 && d.to[0] >= 0;
        const int mover = castle ? 0 : last - int(promotion);
        dp.pc = S::Piece(d.pc[mover]);
        dp.from = S::Square(d.from[mover]);
        dp.to = promotion ? S::SQ_NONE : S::Square(d.to[mover]);
        dp.remove_sq = dp.add_sq = S::SQ_NONE;
        if (mover || castle) {
            const int i = castle ? last : 0;
            dp.remove_pc = S::Piece(d.pc[i]);
            dp.remove_sq = S::Square(d.from[i]);
        }
        if (promotion || castle) {
            dp.add_pc = S::Piece(d.pc[last]);
            dp.add_sq = S::Square(d.to[last]);
        }
        if (d.n == 1)
            board.aegis_move(dp.from, dp.to, threats);
        else if (mover && d.from[0] == d.to[last]) {
            board.remove_piece(dp.from, threats);
            board.swap_piece(S::Square(d.to[last]), S::Piece(d.pc[last]), threats);
        } else {
            for (int i = 0; i < d.n; ++i)
                if (d.from[i] >= 0) board.remove_piece(S::Square(d.from[i]), threats);
            for (int i = 0; i < d.n; ++i)
                if (d.to[i] >= 0) board.put_piece(S::Piece(d.pc[i]), S::Square(d.to[i]), threats);
        }
        for (auto c : {S::WHITE, S::BLACK}) pawns.after[c] = board.pieces(c, S::PAWN);
    }

    void undo(const DirtyPiece& d) {
        if (!d.n) return;
        stack.pop();
        if (d.n == 1) {
            board.aegis_move(S::Square(d.to[0]), S::Square(d.from[0]), nullptr);
            return;
        }
        for (int i = 0; i < d.n; ++i)
            if (d.to[i] >= 0) board.remove_piece(S::Square(d.to[i]));
        for (int i = 0; i < d.n; ++i)
            if (d.from[i] >= 0) board.put_piece(S::Piece(d.pc[i]), S::Square(d.from[i]));
    }
};

Stack::Stack() = default;
Stack::~Stack() = default;
void Stack::reset(const Position& p) {
    if (!enabled) return fallback.reset(p);
    if (!state) state = std::make_unique<State>();
    state->reset(p);
}
void Stack::push(const DirtyPiece& d) {
    if (!enabled) return fallback.push(d);
    state->pending[state->top++] = d;
}
void Stack::pop() {
    if (!enabled) return fallback.pop();
    if (state->applied == state->top) state->undo(state->pending[--state->applied]);
    --state->top;
}
int Stack::evaluate(const Position& p, int* raw) {
    if (!enabled) return fallback.evaluate(p);
    auto& s = *state;
    while (s.applied < s.top) s.apply(s.pending[s.applied++]);
    s.board.aegis_turn(S::Color(p.sideToMove()));
    auto [psqt, positional] = model->evaluate(s.board, s.stack, s.cache);
    int v = psqt + positional;
    if (raw) *raw = v;
    // Stockfish evaluate.cpp with zero optimism. Aegis owns clock damping
    // and uses approximately 100 units per pawn in its pruning margins.
    v -= int64_t(v) * std::abs(psqt - positional) / 18236;
    int material = 534 * s.board.count<S::PAWN>() + S::KnightValue * s.board.count<S::KNIGHT>()
                 + S::BishopValue * s.board.count<S::BISHOP>() + S::RookValue * s.board.count<S::ROOK>()
                 + S::QueenValue * s.board.count<S::QUEEN>();
    v += int64_t(v) * material / 91000;
    return v / 2;
}
int scratch(const Position& p, int* raw) {
    thread_local auto evaluator = std::make_unique<Stack>();
    evaluator->reset(p);
    return evaluator->evaluate(p, raw);
}
}
