// =====================================================================
// see.cpp
// =====================================================================
#include "see.h"

namespace {
// Values used only for exchange evaluation (king is handled separately).
const int SEE_VALUE[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 900, 0, 0};
}

bool seeGE(const Position& pos, Move m, int threshold) {
    // Castling, promotions and en passant are not modelled: treat them as "even trades".
    if (is_castle(m) || is_promotion(m) || move_flag(m) == EP_CAPTURE) return 0 >= threshold;

    const Square from = from_sq(m), to = to_sq(m);

    // `swap` tracks the running balance from the point of view of the side that
    // would like to END the exchange next. Start by capturing the piece on `to`.
    int swap = SEE_VALUE[type_of(pos.pieceOn(to))] - threshold;
    if (swap < 0) return false;        // even winning the victim for free is not enough

    swap = SEE_VALUE[type_of(pos.pieceOn(from))] - swap;
    if (swap <= 0) return true;        // even if our piece is recaptured we still reach the threshold

    // Take the moving piece and the target off the board, and collect everything
    // that attacks `to`. Removing pieces later reveals "x-ray" attackers behind them.
    Bitboard occupied = pos.pieces() ^ square_bb(from) ^ square_bb(to);
    Color    stm = color_of(pos.pieceOn(from));
    Bitboard attackers = pos.attackersTo(to, occupied);
    Bitboard stmAttackers, bb;
    int      res = 1;                  // 1 = the original mover "wins" so far (>= threshold)

    while (true) {
        stm = ~stm;                    // the other side recaptures
        attackers &= occupied;         // ignore pieces already used up
        stmAttackers = attackers & pos.pieces(stm);
        if (!stmAttackers) break;      // nobody left to recapture: exchange over

        res ^= 1;                      // each recapture flips who is ahead

        // Recapture with the LEAST valuable attacker; removing it may uncover a slider behind it.
        if ((bb = stmAttackers & pos.pieces(PAWN))) {
            if ((swap = SEE_VALUE[PAWN] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= bishop_attacks(to, occupied) & pos.pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pos.pieces(KNIGHT))) {
            if ((swap = SEE_VALUE[KNIGHT] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
        } else if ((bb = stmAttackers & pos.pieces(BISHOP))) {
            if ((swap = SEE_VALUE[BISHOP] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= bishop_attacks(to, occupied) & pos.pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pos.pieces(ROOK))) {
            if ((swap = SEE_VALUE[ROOK] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= rook_attacks(to, occupied) & pos.pieces(ROOK, QUEEN);
        } else if ((bb = stmAttackers & pos.pieces(QUEEN))) {
            if ((swap = SEE_VALUE[QUEEN] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= (bishop_attacks(to, occupied) & pos.pieces(BISHOP, QUEEN)) |
                         (rook_attacks(to, occupied) & pos.pieces(ROOK, QUEEN));
        } else {
            // Only the king can recapture. It may do so only if the other side has no attacker left.
            return (attackers & ~pos.pieces(stm)) ? res ^ 1 : res;
        }
    }
    return bool(res);
}
