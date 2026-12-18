// =====================================================================
// bitboard.h - Bitboard constants, bit tricks and attack lookups.
//
// A bitboard is a uint64_t where bit s says "square s is in the set".
// With it, "all squares a knight on e4 attacks" is a single table lookup
// and "all squares attacked by every white pawn" is a single shift.
// =====================================================================
#pragma once
#include "types.h"

// ---------------------------------------------------------------------
// File and rank masks
// ---------------------------------------------------------------------
constexpr Bitboard FileABB = 0x0101010101010101ULL;
constexpr Bitboard FileBBB = FileABB << 1;
constexpr Bitboard FileCBB = FileABB << 2;
constexpr Bitboard FileDBB = FileABB << 3;
constexpr Bitboard FileEBB = FileABB << 4;
constexpr Bitboard FileFBB = FileABB << 5;
constexpr Bitboard FileGBB = FileABB << 6;
constexpr Bitboard FileHBB = FileABB << 7;

constexpr Bitboard Rank1BB = 0xFFULL;
constexpr Bitboard Rank2BB = Rank1BB << 8;
constexpr Bitboard Rank3BB = Rank1BB << 16;
constexpr Bitboard Rank4BB = Rank1BB << 24;
constexpr Bitboard Rank5BB = Rank1BB << 32;
constexpr Bitboard Rank6BB = Rank1BB << 40;
constexpr Bitboard Rank7BB = Rank1BB << 48;
constexpr Bitboard Rank8BB = Rank1BB << 56;

// ---------------------------------------------------------------------
// Basic bit operations (GCC / Clang builtins; compile to 1 instruction)
// ---------------------------------------------------------------------
constexpr Bitboard square_bb(Square s) { return 1ULL << s; }

inline int popcount(Bitboard b) { return __builtin_popcountll(b); }

// Index of the least significant set bit. Undefined if b == 0.
inline Square lsb(Bitboard b) { return Square(__builtin_ctzll(b)); }

// Return the lsb AND remove it from b. The standard way to loop over a bitboard:
//     while (b) { Square s = pop_lsb(b); ... }
inline Square pop_lsb(Bitboard& b) {
    Square s = lsb(b);
    b &= b - 1;  // b-1 flips the lowest set bit and the zeros below it; & clears it
    return s;
}

// True if b has 2 or more bits set.
constexpr bool more_than_one(Bitboard b) { return (b & (b - 1)) != 0; }

// ---------------------------------------------------------------------
// shift<D>(b): move every bit one step in direction D, discarding bits that
// would wrap around the board edge (e.g. a pawn on the h-file stepping east
// must not appear on the a-file of the next rank).
// ---------------------------------------------------------------------
template <Direction D>
constexpr Bitboard shift(Bitboard b) {
    return D == NORTH      ? b << 8
         : D == SOUTH      ? b >> 8
         : D == EAST       ? (b & ~FileHBB) << 1
         : D == WEST       ? (b & ~FileABB) >> 1
         : D == NORTH_EAST ? (b & ~FileHBB) << 9
         : D == NORTH_WEST ? (b & ~FileABB) << 7
         : D == SOUTH_EAST ? (b & ~FileHBB) >> 7
         : D == SOUTH_WEST ? (b & ~FileABB) >> 9
                           : 0;
}

// ---------------------------------------------------------------------
// Precomputed tables (filled by initBitboards())
// ---------------------------------------------------------------------
extern Bitboard PawnAttacks[COLOR_NB][SQUARE_NB];  // squares a pawn of color c on s attacks
extern Bitboard KnightAttacks[SQUARE_NB];
extern Bitboard KingAttacks[SQUARE_NB];

// BetweenBB[a][b]: squares strictly between a and b if they share a line, else 0
// LineBB[a][b]:    the full edge-to-edge line through a and b if aligned, else 0
extern Bitboard BetweenBB[SQUARE_NB][SQUARE_NB];
extern Bitboard LineBB[SQUARE_NB][SQUARE_NB];

// ---------------------------------------------------------------------
// Magic bitboards: sliding-piece attacks in O(1).
//
// Idea: the attacks of a rook on square s depend only on the pieces on the
// squares it can "see" (the mask, minus board edges since an edge piece never
// blocks anything further). We AND the board occupancy with the mask, multiply
// by a carefully searched 64-bit "magic" number, and shift right. The result
// is a small index that perfectly (or constructively-collision-ly) hashes every
// possible blocker configuration into a table of precomputed attack sets.
// ---------------------------------------------------------------------
struct Magic {
    Bitboard  mask;     // relevant occupancy squares for this piece/square
    Bitboard  magic;    // the magic multiplier
    Bitboard* attacks;  // pointer to this square's slice of the big table
    unsigned  shift;    // 64 - (number of bits in mask)

    unsigned index(Bitboard occ) const {
        return unsigned(((occ & mask) * magic) >> shift);
    }
};

extern Magic RookMagics[SQUARE_NB];
extern Magic BishopMagics[SQUARE_NB];

inline Bitboard rook_attacks(Square s, Bitboard occ) {
    const Magic& m = RookMagics[s];
    return m.attacks[m.index(occ)];
}
inline Bitboard bishop_attacks(Square s, Bitboard occ) {
    const Magic& m = BishopMagics[s];
    return m.attacks[m.index(occ)];
}
inline Bitboard queen_attacks(Square s, Bitboard occ) {
    return rook_attacks(s, occ) | bishop_attacks(s, occ);
}

// Attacks of any non-pawn piece type.
inline Bitboard attacks_bb(PieceType pt, Square s, Bitboard occ) {
    switch (pt) {
        case KNIGHT: return KnightAttacks[s];
        case BISHOP: return bishop_attacks(s, occ);
        case ROOK:   return rook_attacks(s, occ);
        case QUEEN:  return queen_attacks(s, occ);
        case KING:   return KingAttacks[s];
        default:     return 0;
    }
}

// Must be called once at program start.
void initBitboards();
