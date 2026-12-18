// =====================================================================
// bitboard.cpp - builds all the lookup tables at startup.
// =====================================================================
#include "bitboard.h"
#include "prng.h"
#include <cstdlib>  // std::abs

Bitboard PawnAttacks[COLOR_NB][SQUARE_NB];
Bitboard KnightAttacks[SQUARE_NB];
Bitboard KingAttacks[SQUARE_NB];
Bitboard BetweenBB[SQUARE_NB][SQUARE_NB];
Bitboard LineBB[SQUARE_NB][SQUARE_NB];
Magic    RookMagics[SQUARE_NB];
Magic    BishopMagics[SQUARE_NB];

namespace {

// Storage for all the precomputed slider attack sets.
// Sizes = sum over 64 squares of 2^(bits in mask), a known constant.
Bitboard RookTable[0x19000];   // 102400 entries
Bitboard BishopTable[0x1480];  // 5248 entries

// ---------------------------------------------------------------------
// Slow, obviously-correct ray walker. Used ONLY at init time to build the
// tables (and to verify magics). Walks each direction until it falls off the
// board or hits a blocker (the blocker square itself IS included, because
// you can capture it).
// ---------------------------------------------------------------------
Bitboard sliding_attack(PieceType pt, Square sq, Bitboard occ) {
    static const int rookDirs[4]   = {NORTH, SOUTH, EAST, WEST};
    static const int bishopDirs[4] = {NORTH_EAST, SOUTH_EAST, SOUTH_WEST, NORTH_WEST};
    const int* dirs = (pt == ROOK) ? rookDirs : bishopDirs;

    Bitboard attacks = 0;
    for (int i = 0; i < 4; ++i) {
        int s = sq;
        while (true) {
            int to = s + dirs[i];
            if (to < 0 || to > 63) break;  // fell off top/bottom
            // If the file jumped by more than 1, we wrapped around a side edge.
            if (std::abs(file_of(Square(to)) - file_of(Square(s))) > 1) break;
            attacks |= square_bb(Square(to));
            if (occ & square_bb(Square(to))) break;  // blocked: stop after this square
            s = to;
        }
    }
    return attacks;
}

// Attack set for "stepper" pieces (knight, king) from a list of offsets.
// maxFileDist rejects moves that wrapped around the board edge.
Bitboard step_attacks(Square s, const int* steps, int n, int maxFileDist) {
    Bitboard b = 0;
    for (int i = 0; i < n; ++i) {
        int to = int(s) + steps[i];
        if (to < 0 || to > 63) continue;
        if (std::abs(file_of(Square(to)) - file_of(s)) > maxFileDist) continue;
        b |= square_bb(Square(to));
    }
    return b;
}

// ---------------------------------------------------------------------
// Find magic numbers for every square of one slider type and fill the table.
// ---------------------------------------------------------------------
void initMagics(PieceType pt, Bitboard* table, Magic* magics) {
    // One seed per rank: these specific seeds are known to find magics fast.
    static const uint64_t seeds[8] = {8977, 44560, 54343, 38998, 5731, 95205, 104912, 17020};

    Bitboard occupancy[4096];  // every blocker subset of the mask (max 2^12)
    Bitboard reference[4096];  // the true attack set for each subset
    int      epoch[4096] = {}; // trick to avoid clearing the table between tries
    int      attempt = 0;
    int      size = 0;

    for (int s = 0; s < 64; ++s) {
        Magic& m = magics[s];
        Square sq = Square(s);

        // Board edges never matter as blockers (nothing lies beyond them),
        // EXCEPT the edge the piece itself is standing on (rank/file of sq).
        Bitboard edges = ((Rank1BB | Rank8BB) & ~(Rank1BB << (8 * rank_of(sq)))) |
                         ((FileABB | FileHBB) & ~(FileABB << file_of(sq)));

        m.mask  = sliding_attack(pt, sq, 0) & ~edges;
        m.shift = 64 - popcount(m.mask);

        // This square's table slice starts right after the previous square's.
        m.attacks = (s == 0) ? table : magics[s - 1].attacks + size;

        // Enumerate every subset of the mask with the "Carry-Rippler" trick:
        // b = (b - mask) & mask walks through all subsets in increasing order.
        size = 0;
        Bitboard b = 0;
        do {
            occupancy[size] = b;
            reference[size] = sliding_attack(pt, sq, b);
            ++size;
            b = (b - m.mask) & m.mask;
        } while (b);

        PRNG rng(seeds[rank_of(sq)]);

        // Try random sparse numbers until one maps every subset without a
        // "destructive" collision (two subsets with DIFFERENT attacks sharing a slot).
        for (int i = 0; i < size;) {
            m.magic = 0;
            // Quick reject: a good magic must spread the mask into the top byte.
            while (popcount((m.magic * m.mask) >> 56) < 6) m.magic = rng.sparse_rand();

            ++attempt;
            for (i = 0; i < size; ++i) {
                unsigned idx = m.index(occupancy[i]);
                if (epoch[idx] < attempt) {            // slot unused in this attempt
                    epoch[idx] = attempt;
                    m.attacks[idx] = reference[i];
                } else if (m.attacks[idx] != reference[i]) {
                    break;                             // bad collision -> try next magic
                }
            }
            // If the inner loop finished (i == size) the magic works and the outer loop ends.
        }
    }
}

}  // namespace

void initBitboards() {
    initMagics(ROOK,   RookTable,   RookMagics);
    initMagics(BISHOP, BishopTable, BishopMagics);

    static const int knightSteps[8] = {17, 15, 10, 6, -6, -10, -15, -17};
    static const int kingSteps[8]   = {1, -1, 7, -7, 8, -8, 9, -9};

    for (int s = 0; s < 64; ++s) {
        Square sq = Square(s);
        Bitboard b = square_bb(sq);
        PawnAttacks[WHITE][s] = shift<NORTH_EAST>(b) | shift<NORTH_WEST>(b);
        PawnAttacks[BLACK][s] = shift<SOUTH_EAST>(b) | shift<SOUTH_WEST>(b);
        KnightAttacks[s] = step_attacks(sq, knightSteps, 8, 2);
        KingAttacks[s]   = step_attacks(sq, kingSteps, 8, 1);
    }

    // Between / Line tables for every pair of squares.
    for (int a = 0; a < 64; ++a) {
        for (int c = 0; c < 64; ++c) {
            if (a == c) continue;
            Square s1 = Square(a), s2 = Square(c);
            if (bishop_attacks(s1, 0) & square_bb(s2)) {         // same diagonal
                LineBB[a][c] = (bishop_attacks(s1, 0) & bishop_attacks(s2, 0)) |
                               square_bb(s1) | square_bb(s2);
                // Squares reachable from BOTH ends when the other end is the only blocker
                // are exactly the squares strictly between them.
                BetweenBB[a][c] = bishop_attacks(s1, square_bb(s2)) &
                                  bishop_attacks(s2, square_bb(s1));
            } else if (rook_attacks(s1, 0) & square_bb(s2)) {    // same rank or file
                LineBB[a][c] = (rook_attacks(s1, 0) & rook_attacks(s2, 0)) |
                               square_bb(s1) | square_bb(s2);
                BetweenBB[a][c] = rook_attacks(s1, square_bb(s2)) &
                                  rook_attacks(s2, square_bb(s1));
            }
        }
    }
}
