#ifdef AEGIS_SYZYGY
#include "syzygy.h"
#include "third_party/fathom/tbprobe.h"

namespace Syzygy {
int maxPieces = 0;

void configure(const std::string& path) {
    maxPieces = tb_init(path.c_str()) ? int(TB_LARGEST) : 0;
}

static unsigned ep(const Position& p) {
    return p.epSquare() == SQ_NONE ? 0u : unsigned(p.epSquare());
}

// Cursed wins and blessed losses are draws under the fifty-move rule.
static int score(unsigned wdl) {
    return wdl == TB_WIN ? WIN : wdl == TB_LOSS ? -WIN : 0;
}

int probeWdl(const Position& p, int ply) {
    if (p.castlingRights() || p.halfmoveClock()) return VALUE_NONE;
    const unsigned wdl = tb_probe_wdl(p.pieces(WHITE), p.pieces(BLACK), p.pieces(KING),
        p.pieces(QUEEN), p.pieces(ROOK), p.pieces(BISHOP), p.pieces(KNIGHT),
        p.pieces(PAWN), 0, 0, ep(p), p.sideToMove() == WHITE);
    if (wdl == TB_RESULT_FAILED) return VALUE_NONE;
    if (wdl == TB_LOSS && p.inCheck()) {
        MoveList moves;
        generateLegal(p, moves);
        if (!moves.size()) return -MATE + ply;
    }
    return score(wdl);
}

Result probeRoot(const Position& p, const MoveList& legal) {
    if (!maxPieces || popcount(p.pieces()) > maxPieces || p.castlingRights() ||
        p.halfmoveClock() >= 100 || !legal.size()) return {};

    const unsigned r = tb_probe_root(p.pieces(WHITE), p.pieces(BLACK), p.pieces(KING),
        p.pieces(QUEEN), p.pieces(ROOK), p.pieces(BISHOP), p.pieces(KNIGHT),
        p.pieces(PAWN), p.halfmoveClock(), 0, ep(p), p.sideToMove() == WHITE, nullptr);
    if (r == TB_RESULT_FAILED || r == TB_RESULT_CHECKMATE || r == TB_RESULT_STALEMATE)
        return {};

    // Keep Aegis flags for double pushes, en passant and capture promotions.
    for (Move m : legal) {
        const unsigned promo = is_promotion(m) ? 1 + QUEEN - promotion_type(m) : 0;
        if (unsigned(from_sq(m)) != TB_GET_FROM(r) || unsigned(to_sq(m)) != TB_GET_TO(r)
            || promo != TB_GET_PROMOTES(r)) continue;
        int value = score(TB_GET_WDL(r));
        if (value == WIN && TB_GET_DTZ(r) == 1) {
            Position child = p;
            child.makeMove(m);
            if (child.inCheck()) {
                MoveList replies;
                generateLegal(child, replies);
                if (!replies.size()) value = MATE - 1;
            }
        }
        return {m, value, TB_GET_DTZ(r)};
    }
    return {};
}
} // namespace Syzygy
#endif
