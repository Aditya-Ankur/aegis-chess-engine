// =====================================================================
// position.cpp
// =====================================================================
#include "position.h"
#include "prng.h"
#include <algorithm>
#include <iostream>
#include <sstream>

// ---------------------------------------------------------------------
// Zobrist tables
// ---------------------------------------------------------------------
namespace Zobrist {
Key psq[PIECE_NB][SQUARE_NB];
Key castling[16];
Key ep[8];
Key side;

void init() {
    PRNG rng(1070372ULL);  // fixed seed => reproducible hashes
    for (int p = 0; p < PIECE_NB; ++p)
        for (int s = 0; s < SQUARE_NB; ++s) psq[p][s] = rng.rand64();
    for (int i = 0; i < 16; ++i) castling[i] = rng.rand64();
    for (int i = 0; i < 8; ++i)  ep[i] = rng.rand64();
    side = rng.rand64();
}
}  // namespace Zobrist

namespace {

// CastleMask[sq]: when a move touches sq (as origin OR destination), AND the
// castling rights with this mask. A king move or a rook move/capture on its
// home square therefore removes exactly the right bits - one table does it all.
int CastleMask[SQUARE_NB];

void initCastleMask() {
    for (int i = 0; i < SQUARE_NB; ++i) CastleMask[i] = ALL_CASTLING;
    CastleMask[SQ_A1] &= ~WHITE_OOO;
    CastleMask[SQ_E1] &= ~(WHITE_OO | WHITE_OOO);
    CastleMask[SQ_H1] &= ~WHITE_OO;
    CastleMask[SQ_A8] &= ~BLACK_OOO;
    CastleMask[SQ_E8] &= ~(BLACK_OO | BLACK_OOO);
    CastleMask[SQ_H8] &= ~BLACK_OO;
}

const char* PIECE_CHARS = ".PNBRQK..pnbrqk.";  // indexed by Piece

}  // namespace

void initEngine() {
    initBitboards();
    Zobrist::init();
    initCastleMask();
}

// ---------------------------------------------------------------------
// Raw piece edits (no hashing here; callers update the key themselves)
// ---------------------------------------------------------------------
void Position::putPiece(Piece p, Square s) {
    Bitboard b = square_bb(s);
    board[s] = p;
    byType[type_of(p)] |= b;
    byColor[color_of(p)] |= b;
    occupied |= b;
}

void Position::removePiece(Square s) {
    Piece p = board[s];
    Bitboard b = square_bb(s);
    byType[type_of(p)] ^= b;   // ^= toggles: the bit is known to be set, so this clears it
    byColor[color_of(p)] ^= b;
    occupied ^= b;
    board[s] = NO_PIECE;
}

void Position::movePiece(Square from, Square to) {
    Piece p = board[from];
    Bitboard ft = square_bb(from) | square_bb(to);  // toggling both = clear `from`, set `to`
    byType[type_of(p)] ^= ft;
    byColor[color_of(p)] ^= ft;
    occupied ^= ft;
    board[from] = NO_PIECE;
    board[to] = p;
}

// ---------------------------------------------------------------------
// Attack queries
// ---------------------------------------------------------------------
Bitboard Position::attackersTo(Square s, Bitboard occ) const {
    // A white pawn attacks s iff it stands where a BLACK pawn on s would attack,
    // and vice versa. That is why the colors look "swapped" below.
    return (PawnAttacks[BLACK][s] & pieces(WHITE, PAWN)) |
           (PawnAttacks[WHITE][s] & pieces(BLACK, PAWN)) |
           (KnightAttacks[s] & pieces(KNIGHT)) |
           (rook_attacks(s, occ) & pieces(ROOK, QUEEN)) |
           (bishop_attacks(s, occ) & pieces(BISHOP, QUEEN)) |
           (KingAttacks[s] & pieces(KING));
}

// Pieces of color c that are pinned to c's king: exactly one piece of color c
// stands between the king and an enemy slider on the same line.
Bitboard Position::pinnedFor(Color c) const {
    const Square ksq = kingSquare(c);
    const Color  e = ~c;
    // Enemy sliders that WOULD attack the king if the board were empty.
    Bitboard snipers = (rook_attacks(ksq, 0) & pieces(e, ROOK, QUEEN)) |
                       (bishop_attacks(ksq, 0) & pieces(e, BISHOP, QUEEN));
    Bitboard result = 0;
    while (snipers) {
        Square sniper = pop_lsb(snipers);
        Bitboard between = BetweenBB[ksq][sniper] & occupied;  // blockers on the segment
        // Exactly one blocker, and it is ours => pinned.
        if (between && !more_than_one(between) && (between & pieces(c))) result |= between;
    }
    return result;
}

Key Position::computeKey() const {
    Key k = 0;
    for (int s = 0; s < SQUARE_NB; ++s)
        if (board[s] != NO_PIECE) k ^= Zobrist::psq[board[s]][s];
    k ^= Zobrist::castling[st[sp].castling];
    if (st[sp].ep != SQ_NONE) k ^= Zobrist::ep[file_of(st[sp].ep)];
    if (stm == BLACK) k ^= Zobrist::side;
    return k;
}

// ---------------------------------------------------------------------
// FEN parsing / printing
// ---------------------------------------------------------------------
void Position::setFen(const std::string& fen) {
    for (int i = 0; i < SQUARE_NB; ++i) board[i] = NO_PIECE;
    for (int i = 0; i < PIECE_TYPE_NB; ++i) byType[i] = 0;
    byColor[WHITE] = byColor[BLACK] = occupied = 0;

    std::istringstream ss(fen);
    std::string placement, side, castle, epStr;
    ss >> placement >> side >> castle >> epStr;
    int hm = 0, fm = 1;
    if (!(ss >> hm)) hm = 0;   // counters are optional in many test FENs
    if (!(ss >> fm)) fm = 1;

    // 1) piece placement, from rank 8 down to rank 1
    int file = 0, rank = 7;
    for (char ch : placement) {
        if (ch == '/')                { --rank; file = 0; }
        else if (ch >= '1' && ch <= '8') file += ch - '0';
        else {
            int idx = std::string("PNBRQKpnbrqk").find(ch);
            Piece p = idx < 6 ? make_piece(WHITE, PieceType(idx + 1))
                              : make_piece(BLACK, PieceType(idx - 5));
            putPiece(p, make_square(file, rank));
            ++file;
        }
    }

    // 2) side to move
    stm = (side == "b") ? BLACK : WHITE;

    // 3) castling rights
    int rights = NO_CASTLING;
    for (char ch : castle) {
        if (ch == 'K') rights |= WHITE_OO;
        if (ch == 'Q') rights |= WHITE_OOO;
        if (ch == 'k') rights |= BLACK_OO;
        if (ch == 'q') rights |= BLACK_OOO;
    }

    // 4) en-passant square: only keep it if the side to move can really capture
    //    there. This keeps hashes identical for transposing positions.
    Square ep = SQ_NONE;
    if (epStr.size() == 2 && epStr[0] >= 'a' && epStr[0] <= 'h' && epStr[1] >= '1' && epStr[1] <= '8') {
        Square cand = make_square(epStr[0] - 'a', epStr[1] - '1');
        if (PawnAttacks[~stm][cand] & pieces(stm, PAWN)) ep = cand;
    }

    // 5) fill the root state
    sp = 0;
    st[0].castling = rights;
    st[0].ep = ep;
    st[0].halfmove = hm;
    st[0].captured = NO_PIECE;
    st[0].pliesFromNull = 0;
    st[0].dirty.n = 0;
    fullmove = fm;
    st[0].key = computeKey();
    st[0].pawnKey = 0;
    st[0].nonPawnKey[WHITE] = st[0].nonPawnKey[BLACK] = 0;
    st[0].minorKey = 0;
    st[0].majorKey = 0;
    for (int s = 0; s < SQUARE_NB; ++s) {
        const Piece p = board[s];
        if (p == NO_PIECE) continue;
        const Key zk = Zobrist::psq[p][s];
        const PieceType pt = type_of(p);
        if (pt == PAWN) {
            st[0].pawnKey ^= zk;
        } else {
            st[0].nonPawnKey[color_of(p)] ^= zk;
            if (pt == KNIGHT || pt == BISHOP || pt == KING) st[0].minorKey ^= zk;
            if (pt == ROOK   || pt == QUEEN  || pt == KING) st[0].majorKey ^= zk;
        }
    }
    st[0].checkers = attackersTo(kingSquare(stm), occupied) & pieces(~stm);
    st[0].pinned = pinnedFor(stm);
}

std::string Position::fen() const {
    std::string s;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = board[make_square(f, r)];
            if (p == NO_PIECE) { ++empty; continue; }
            if (empty) { s += char('0' + empty); empty = 0; }
            s += PIECE_CHARS[p];
        }
        if (empty) s += char('0' + empty);
        if (r > 0) s += '/';
    }
    s += (stm == WHITE) ? " w " : " b ";
    int c = st[sp].castling;
    if (c == NO_CASTLING) s += '-';
    else {
        if (c & WHITE_OO)  s += 'K';
        if (c & WHITE_OOO) s += 'Q';
        if (c & BLACK_OO)  s += 'k';
        if (c & BLACK_OOO) s += 'q';
    }
    s += ' ';
    s += (st[sp].ep == SQ_NONE) ? "-" : squareToString(st[sp].ep);
    s += ' ' + std::to_string(st[sp].halfmove) + ' ' + std::to_string(fullmove);
    return s;
}

void Position::print() const {
    for (int r = 7; r >= 0; --r) {
        std::cout << r + 1 << "  ";
        for (int f = 0; f < 8; ++f) std::cout << PIECE_CHARS[board[make_square(f, r)]] << ' ';
        std::cout << '\n';
    }
    std::cout << "\n   a b c d e f g h\n\nFEN: " << fen() << "\nKey: " << std::hex << key() << std::dec << "\n";
}

// ---------------------------------------------------------------------
// Legality of a pseudo-legal move.
// The generator already handled "must resolve check" and castling safety,
// so all that remains is: pins, king safety, and the en-passant special case.
// ---------------------------------------------------------------------
bool Position::isLegal(Move m) const {
    const Color  us = stm, them = ~us;
    const Square from = from_sq(m), to = to_sq(m);
    const Square ksq = kingSquare(us);
    const int    flag = move_flag(m);

    // En passant removes TWO pawns from one rank (the mover and the victim),
    // which can expose our king to a rook on that rank. Simulate it fully.
    if (flag == EP_CAPTURE) {
        Square   capSq = to - pawn_push(us);   // square of the pawn being captured
        Bitboard occ = (occupied ^ square_bb(from) ^ square_bb(capSq)) | square_bb(to);
        // Any enemy piece (other than the captured pawn) hitting our king afterwards?
        return !(attackersTo(ksq, occ) & pieces(them) & ~square_bb(capSq));
    }

    if (type_of(board[from]) == KING) {
        if (is_castle(m)) return true;  // path safety was verified during generation
        // Destination must not be attacked. Remove the king from the occupancy so that a
        // slider "x-rays" through the king's old square (moving away along the ray is illegal).
        return !(attackersTo(to, occupied ^ square_bb(from)) & pieces(them));
    }

    // A pinned piece may only move along the line between it and its king.
    if (st[sp].pinned & square_bb(from)) return (LineBB[from][ksq] & square_bb(to)) != 0;

    return true;
}

// ---------------------------------------------------------------------
// make / unmake
// ---------------------------------------------------------------------
void Position::makeMove(Move m) {
    const StateInfo& prev = st[sp];
    StateInfo& n = st[++sp];
    n = prev;  // start from a copy; we overwrite what changes

    const Color     us = stm, them = ~us;
    const Square    from = from_sq(m), to = to_sq(m);
    const int       flag = move_flag(m);
    const Piece     pc = board[from];
    const PieceType pt = type_of(pc);
    Key k = prev.key;
    Key pk = prev.pawnKey;      // pawn-structure hash, updated alongside k
    Key npk[COLOR_NB] = {prev.nonPawnKey[WHITE], prev.nonPawnKey[BLACK]};
    Key mink = prev.minorKey;
    Key majk = prev.majorKey;
    auto toggleKey = [&](Piece p, Square s) {
        const Key zk = Zobrist::psq[p][s];
        k ^= zk;
        const PieceType pt = type_of(p);
        if (pt == PAWN) {
            pk ^= zk;
        } else {
            npk[color_of(p)] ^= zk;
            if (pt == KNIGHT || pt == BISHOP || pt == KING) mink ^= zk;
            if (pt == ROOK   || pt == QUEEN  || pt == KING) majk ^= zk;
        }
    };

    // 1) The old en-passant square expires after any move.
    if (n.ep != SQ_NONE) { k ^= Zobrist::ep[file_of(n.ep)]; n.ep = SQ_NONE; }

    n.halfmove = prev.halfmove + 1;
    n.pliesFromNull = prev.pliesFromNull + 1;
    n.captured = NO_PIECE;
    n.dirty.n = 0;
    auto markDirty = [&n](Piece p, int from, int to) {   // record a changed piece for NNUE
        n.dirty.pc[n.dirty.n] = int8_t(p);
        n.dirty.from[n.dirty.n] = int8_t(from);
        n.dirty.to[n.dirty.n] = int8_t(to);
        ++n.dirty.n;
    };

    // 2) Remove a captured piece first (so the destination square is free).
    if (flag == EP_CAPTURE) {
        Square capSq = to - pawn_push(us);   // victim is behind the destination square
        n.captured = board[capSq];
        removePiece(capSq);
        toggleKey(n.captured, capSq);        // (en passant always captures a pawn)
        markDirty(n.captured, capSq, -1);
        n.halfmove = 0;
    } else if (is_capture(m)) {
        n.captured = board[to];
        removePiece(to);
        toggleKey(n.captured, to);
        markDirty(n.captured, to, -1);
        n.halfmove = 0;
    }

    // 3) Move the piece (or replace the pawn by its promoted piece).
    if (is_promotion(m)) {
        Piece promo = make_piece(us, promotion_type(m));
        removePiece(from);
        putPiece(promo, to);
        toggleKey(pc, from);            // the pawn leaves the structure
        toggleKey(promo, to);           // ... and the promoted piece joins non-pawn/minor/major keys
        markDirty(pc, from, -1);        // the pawn disappears ...
        markDirty(promo, -1, to);       // ... and the new piece appears
    } else {
        movePiece(from, to);
        toggleKey(pc, from);
        toggleKey(pc, to);
        markDirty(pc, from, to);
    }

    // 4) Castling also moves the rook.
    if (flag == KING_CASTLE || flag == QUEEN_CASTLE) {
        const int  r = rank_of(from);
        const bool kingSide = (flag == KING_CASTLE);
        Square rookFrom = make_square(kingSide ? 7 : 0, r);
        Square rookTo   = make_square(kingSide ? 5 : 3, r);
        Piece  rook = make_piece(us, ROOK);
        movePiece(rookFrom, rookTo);
        toggleKey(rook, rookFrom);
        toggleKey(rook, rookTo);
        markDirty(rook, rookFrom, rookTo);
    }

    // 5) Pawn moves reset the 50-move counter; a double push may create an ep target.
    if (pt == PAWN) {
        n.halfmove = 0;
        if (flag == DOUBLE_PUSH) {
            Square epSq = Square((int(from) + int(to)) / 2);
            // Only record it if an enemy pawn can actually capture (keeps hashes canonical).
            if (PawnAttacks[us][epSq] & pieces(them, PAWN)) {
                n.ep = epSq;
                k ^= Zobrist::ep[file_of(epSq)];
            }
        }
    }

    // 6) Update castling rights via the mask table.
    k ^= Zobrist::castling[n.castling];
    n.castling &= CastleMask[from] & CastleMask[to];
    k ^= Zobrist::castling[n.castling];

    // 7) Flip the side to move.
    stm = them;
    k ^= Zobrist::side;
    if (us == BLACK) ++fullmove;
    n.key = k;
    n.pawnKey = pk;
    n.nonPawnKey[WHITE] = npk[WHITE];
    n.nonPawnKey[BLACK] = npk[BLACK];
    n.minorKey = mink;
    n.majorKey = majk;

    // 8) Precompute check / pin info for the NEW side to move (used by movegen + isLegal).
    n.checkers = attackersTo(kingSquare(them), occupied) & pieces(us);
    n.pinned = pinnedFor(them);
}

void Position::unmakeMove(Move m) {
    stm = ~stm;                         // back to the side that made the move
    const Color  us = stm;
    const Piece  captured = st[sp].captured;
    --sp;                               // restores key/castling/ep/halfmove/checkers/pinned for free

    const Square from = from_sq(m), to = to_sq(m);
    const int    flag = move_flag(m);

    if (is_promotion(m)) {
        removePiece(to);                          // remove the promoted piece
        putPiece(make_piece(us, PAWN), from);     // the pawn comes back
    } else {
        movePiece(to, from);
    }

    if (flag == KING_CASTLE || flag == QUEEN_CASTLE) {
        const int  r = rank_of(from);
        const bool kingSide = (flag == KING_CASTLE);
        movePiece(make_square(kingSide ? 5 : 3, r), make_square(kingSide ? 7 : 0, r));
    }

    if (captured != NO_PIECE) {
        Square capSq = (flag == EP_CAPTURE) ? to - pawn_push(us) : to;
        putPiece(captured, capSq);
    }

    if (us == BLACK) --fullmove;
}

// A null move just passes the turn. Only legal when not in check.
void Position::makeNullMove() {
    const StateInfo& prev = st[sp];
    StateInfo& n = st[++sp];
    n = prev;
    Key k = prev.key;
    if (n.ep != SQ_NONE) { k ^= Zobrist::ep[file_of(n.ep)]; n.ep = SQ_NONE; }
    k ^= Zobrist::side;
    n.key = k;
    n.halfmove = prev.halfmove + 1;
    n.pliesFromNull = 0;            // a null move breaks any repetition chain
    n.captured = NO_PIECE;
    n.dirty.n = 0;                  // no piece moved
    stm = ~stm;
    n.checkers = 0;                 // caller guarantees we were not in check
    n.pinned = pinnedFor(stm);
}

void Position::unmakeNullMove() {
    --sp;
    stm = ~stm;
}

// ---------------------------------------------------------------------
// Repetition detection.
// Only positions since the last irreversible move (capture / pawn move) or
// null move can repeat, and a position can only repeat after an even number
// of plies (same side to move), the earliest being 4 plies back.
// ---------------------------------------------------------------------
bool Position::isRepetition(int ply) const {
    const StateInfo& s = st[sp];
    const int end = std::min({s.halfmove, s.pliesFromNull, sp});   // how far back we may look
    int count = 0;
    for (int i = 4; i <= end; i += 2) {
        if (st[sp - i].key == s.key) {
            if (i <= ply) return true;   // repeat inside the search tree: treat as draw
            if (++count >= 2) return true;  // 3rd occurrence overall
        }
    }
    return false;
}
