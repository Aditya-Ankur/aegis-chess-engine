// =====================================================================
// movegen.cpp
// =====================================================================
#include "movegen.h"

namespace {

// Add one move per set bit in `targets`, all starting from `from`.
// Capture-vs-quiet is decided by whether the destination is occupied.
inline void addMoves(MoveList& list, const Position& pos, Square from, Bitboard targets) {
    while (targets) {
        Square to = pop_lsb(targets);
        list.add(make_move(from, to, pos.pieceOn(to) != NO_PIECE ? CAPTURE : QUIET));
    }
}

// Add the promotion moves for one pawn step. Queen promotions belong to the
// CAPTURES group, under-promotions to QUIETS (so the two groups never overlap).
inline void addPromotions(MoveList& list, GenType T, Square from, Square to, bool capture) {
    const int base = capture ? PROMO_CAPTURE_N : PROMO_N;  // +0=N +1=B +2=R +3=Q
    if (T != QUIETS)   list.add(make_move(from, to, base + 3));  // queen
    if (T != CAPTURES) {
        list.add(make_move(from, to, base + 2));  // rook
        list.add(make_move(from, to, base + 1));  // bishop
        list.add(make_move(from, to, base + 0));  // knight
    }
}

// ---------------------------------------------------------------------
// Pawns. Templated on color so all directions/ranks are compile-time constants.
// `evasion` = we are in single check; `dest` then limits destinations to
// "block the check or capture the checker". Otherwise dest = everything.
// ---------------------------------------------------------------------
template <Color Us>
void generatePawnMoves(const Position& pos, MoveList& list, GenType T, bool evasion, Bitboard dest) {
    constexpr Color     Them = ~Us;
    constexpr Direction Up = (Us == WHITE) ? NORTH : SOUTH;
    constexpr Direction UpEast = (Us == WHITE) ? NORTH_EAST : SOUTH_EAST;
    constexpr Direction UpWest = (Us == WHITE) ? NORTH_WEST : SOUTH_WEST;
    constexpr Bitboard  PromoRank = (Us == WHITE) ? Rank7BB : Rank2BB;  // pawns here promote next move
    constexpr Bitboard  DoubleRank = (Us == WHITE) ? Rank3BB : Rank6BB; // rank a pawn lands on after 1 step from home

    const Bitboard empty = ~pos.pieces();
    const Bitboard enemies = pos.pieces(Them);
    const Bitboard pawns = pos.pieces(Us, PAWN);
    const Bitboard promoPawns = pawns & PromoRank;
    const Bitboard normalPawns = pawns & ~PromoRank;

    // ----- quiet pushes (not in the CAPTURES group) -----
    if (T != CAPTURES) {
        Bitboard one = shift<Up>(normalPawns) & empty;                 // single push candidates
        Bitboard two = shift<Up>(one & DoubleRank) & empty & dest;      // double push: from rank 2 via an empty rank 3
        one &= dest;
        while (one) { Square to = pop_lsb(one); list.add(make_move(to - Up, to, QUIET)); }
        while (two) { Square to = pop_lsb(two); list.add(make_move(to - Up - Up, to, DOUBLE_PUSH)); }
    }

    // ----- ordinary captures (not in the QUIETS group) -----
    if (T != QUIETS) {
        Bitboard capE = shift<UpEast>(normalPawns) & enemies & dest;
        Bitboard capW = shift<UpWest>(normalPawns) & enemies & dest;
        while (capE) { Square to = pop_lsb(capE); list.add(make_move(to - UpEast, to, CAPTURE)); }
        while (capW) { Square to = pop_lsb(capW); list.add(make_move(to - UpWest, to, CAPTURE)); }
    }

    // ----- promotions (push and capture; addPromotions filters by group) -----
    if (promoPawns) {
        Bitboard push = shift<Up>(promoPawns) & empty & dest;
        Bitboard capE = shift<UpEast>(promoPawns) & enemies & dest;
        Bitboard capW = shift<UpWest>(promoPawns) & enemies & dest;
        while (push) { Square to = pop_lsb(push); addPromotions(list, T, to - Up, to, false); }
        while (capE) { Square to = pop_lsb(capE); addPromotions(list, T, to - UpEast, to, true); }
        while (capW) { Square to = pop_lsb(capW); addPromotions(list, T, to - UpWest, to, true); }
    }

    // ----- en passant (a capture, so not in QUIETS) -----
    if (T != QUIETS && pos.epSquare() != SQ_NONE) {
        const Square ep = pos.epSquare();
        // When in check, ep helps only if it captures the checking pawn or lands on a blocking square.
        if (!evasion || (dest & square_bb(ep)) || (pos.checkers() & square_bb(Square(ep - Up)))) {
            Bitboard capturers = pawns & PawnAttacks[Them][ep];
            while (capturers) list.add(make_move(pop_lsb(capturers), ep, EP_CAPTURE));
        }
    }
}

// ---------------------------------------------------------------------
// Castling. Generated only when NOT in check. We verify here that the king
// does not pass through or land on an attacked square, so isLegal can skip it.
// ---------------------------------------------------------------------
void generateCastling(const Position& pos, MoveList& list, Color us) {
    const Bitboard occ = pos.pieces();
    const Color    them = ~us;
    const int      rights = pos.castlingRights();

    if (us == WHITE) {
        if ((rights & WHITE_OO) &&
            !(occ & (square_bb(SQ_F1) | square_bb(SQ_G1))) &&
            !pos.attacked(SQ_F1, them) && !pos.attacked(SQ_G1, them))
            list.add(make_move(SQ_E1, SQ_G1, KING_CASTLE));
        // Queenside: b1 must be EMPTY, but it may be attacked (only the king's path matters).
        if ((rights & WHITE_OOO) &&
            !(occ & (square_bb(SQ_B1) | square_bb(SQ_C1) | square_bb(SQ_D1))) &&
            !pos.attacked(SQ_D1, them) && !pos.attacked(SQ_C1, them))
            list.add(make_move(SQ_E1, SQ_C1, QUEEN_CASTLE));
    } else {
        if ((rights & BLACK_OO) &&
            !(occ & (square_bb(SQ_F8) | square_bb(SQ_G8))) &&
            !pos.attacked(SQ_F8, them) && !pos.attacked(SQ_G8, them))
            list.add(make_move(SQ_E8, SQ_G8, KING_CASTLE));
        if ((rights & BLACK_OOO) &&
            !(occ & (square_bb(SQ_B8) | square_bb(SQ_C8) | square_bb(SQ_D8))) &&
            !pos.attacked(SQ_D8, them) && !pos.attacked(SQ_C8, them))
            list.add(make_move(SQ_E8, SQ_C8, QUEEN_CASTLE));
    }
}

}  // namespace

// ---------------------------------------------------------------------
// Main generator
// ---------------------------------------------------------------------
template <GenType T>
void generate(const Position& pos, MoveList& list) {
    const Color    us = pos.sideToMove();
    const Square   ksq = pos.kingSquare(us);
    const Bitboard checkers = pos.checkers();
    const Bitboard occ = pos.pieces();
    const bool     evasion = checkers != 0;
    const GenType  type = evasion ? ALL : T;  // in check, always produce every evasion

    // ----- double check: only the king can move -----
    if (more_than_one(checkers)) {
        addMoves(list, pos, ksq, KingAttacks[ksq] & ~pos.pieces(us));
        return;
    }

    // `target` = squares non-pawn, non-king pieces may move to.
    Bitboard target;
    if (evasion) {
        // Single check: capture the checker, or (if it is a slider) block the ray.
        // BetweenBB is 0 for knight/pawn checkers, leaving just the capture.
        target = BetweenBB[ksq][lsb(checkers)] | checkers;
    } else {
        target = (type == CAPTURES) ? pos.pieces(~us)
               : (type == QUIETS)   ? ~occ
                                    : ~pos.pieces(us);
    }

    // ----- pawns -----
    const Bitboard pawnDest = evasion ? target : ~Bitboard(0);
    if (us == WHITE) generatePawnMoves<WHITE>(pos, list, type, evasion, pawnDest);
    else             generatePawnMoves<BLACK>(pos, list, type, evasion, pawnDest);

    // ----- knights, bishops, rooks, queens -----
    for (PieceType pt : {KNIGHT, BISHOP, ROOK, QUEEN}) {
        Bitboard bb = pos.pieces(us, pt);
        while (bb) {
            Square from = pop_lsb(bb);
            addMoves(list, pos, from, attacks_bb(pt, from, occ) & target);
        }
    }

    // ----- king (in check the king may go anywhere not occupied by a friend; isLegal checks safety) -----
    const Bitboard kingTarget = evasion ? ~pos.pieces(us) : target;
    addMoves(list, pos, ksq, KingAttacks[ksq] & kingTarget);

    // ----- castling -----
    if (!evasion && type != CAPTURES) generateCastling(pos, list, us);
}

template void generate<CAPTURES>(const Position&, MoveList&);
template void generate<QUIETS>(const Position&, MoveList&);
template void generate<ALL>(const Position&, MoveList&);

void generateLegal(const Position& pos, MoveList& list) {
    const int start = list.count;
    generate<ALL>(pos, list);
    // Compact the list in place, keeping only legal moves.
    int j = start;
    for (int i = start; i < list.count; ++i)
        if (pos.isLegal(list.moves[i])) list.moves[j++] = list.moves[i];
    list.count = j;
}

Move parseMove(const Position& pos, const std::string& uci) {
    MoveList list;
    generateLegal(pos, list);
    for (Move m : list)
        if (moveToUci(m) == uci) return m;
    return MOVE_NONE;
}

// ---------------------------------------------------------------------
// isPseudoLegal: must agree EXACTLY with membership in generate<ALL>.
// (Verified by an exhaustive equivalence test, see the project notes.)
// ---------------------------------------------------------------------
bool isPseudoLegal(const Position& pos, Move m) {
    if (m == MOVE_NONE || m == MOVE_NULL) return false;

    const Color  us = pos.sideToMove(), them = ~us;
    const Square from = from_sq(m), to = to_sq(m);
    const int    flag = move_flag(m);
    const Piece  pc = pos.pieceOn(from);

    if (pc == NO_PIECE || color_of(pc) != us) return false;   // must move one of OUR pieces
    const PieceType pt = type_of(pc);
    const Bitboard  occ = pos.pieces();
    const Bitboard  toBB = square_bb(to);
    const Bitboard  checkers = pos.checkers();

    if (pos.pieces(us) & toBB) return false;                  // never onto our own piece
    const bool destEnemy = (pos.pieces(them) & toBB) != 0;

    // While in check a non-king piece may only capture the checker or block it,
    // and with two checkers only the king can move (mirrors the generator).
    Bitboard evasionTarget = ~Bitboard(0);
    if (checkers && pt != KING) {
        if (more_than_one(checkers)) return false;
        evasionTarget = BetweenBB[pos.kingSquare(us)][lsb(checkers)] | checkers;
    }

    // --- castling: reuse the generator so the rules live in exactly one place ---
    if (is_castle(m)) {
        if (pt != KING || checkers) return false;
        MoveList tmp;
        generateCastling(pos, tmp, us);
        for (Move c : tmp) if (c == m) return true;
        return false;
    }

    // --- pawns ---
    if (pt == PAWN) {
        const Direction up = pawn_push(us);
        const bool onPromoRank = rank_of(from) == (us == WHITE ? 6 : 1);

        if (flag == EP_CAPTURE) {
            if (to != pos.epSquare() || !(PawnAttacks[us][from] & toBB)) return false;
            if (checkers) {  // ep must capture the checking pawn or block a slider check
                const Square capSq = to - up;
                if (!((evasionTarget & toBB) || (checkers & square_bb(capSq)))) return false;
            }
            return true;
        }
        if (is_promotion(m) != onPromoRank) return false;     // promote exactly when reaching the last rank
        if (!(evasionTarget & toBB)) return false;

        if (is_capture(m)) {
            // Promotion-captures use flags 12..15 (all valid). A plain capture must be exactly CAPTURE:
            // flags 6 and 7 also have the "capture" bit set but are unused values.
            if (!is_promotion(m) && flag != CAPTURE) return false;
            return destEnemy && (PawnAttacks[us][from] & toBB);
        }

        if (destEnemy) return false;                          // a non-capture flag onto an enemy piece
        if (to == from + up) {                                // single push
            if (occ & toBB) return false;
            return is_promotion(m) || flag == QUIET;
        }
        if (rank_of(from) == (us == WHITE ? 1 : 6) && to == from + up + up) {   // double push
            if (occ & (square_bb(from + up) | toBB)) return false;
            return flag == DOUBLE_PUSH;
        }
        return false;
    }

    // --- knights, bishops, rooks, queens, king (non-castling) ---
    if (flag != (destEnemy ? CAPTURE : QUIET)) return false;
    if (!(attacks_bb(pt, from, occ) & toBB)) return false;
    return pt == KING || (evasionTarget & toBB);
}
