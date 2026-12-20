// =====================================================================
// history.h - Learned move-ordering tables and the per-ply search stack.
//
// "History" = statistics gathered during the search about which moves tend to
// cause beta cutoffs. Moves that cut off before are tried earlier, and (Part 3)
// moves with bad history are searched more shallowly (late move reductions).
//
//   butterfly[side][from][to]          : how good is this quiet move in general?
//   contHist[prevPiece][prevTo][piece][to]
//                                      : how good is this quiet move as a REPLY to the move
//                                        just played (ply-1) or played two plies ago (ply-2)?
//   captureHist[piece][to][victim]     : same idea for captures
//   killers[ply][2]                    : the last two quiet cutoff moves at this ply
//
// Every entry is updated with a "gravity" formula so it stays bounded and old
// information fades away.
// =====================================================================
#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "types.h"

constexpr int MAX_HISTORY = 16384;

inline void updateHistory(int16_t& h, int bonus) {
    // Moves h toward +/-MAX_HISTORY; the h*|bonus|/MAX term slows it down near the limits.
    h = int16_t(h + bonus - h * std::abs(bonus) / MAX_HISTORY);
}

// One "slice" of the continuation history: indexed by [piece][to-square] of the CURRENT move.
using PieceToHistory = int16_t[PIECE_NB][SQUARE_NB];

struct History {
    int16_t        butterfly[COLOR_NB][SQUARE_NB][SQUARE_NB];
    int16_t        captureHist[PIECE_NB][SQUARE_NB][PIECE_TYPE_NB];
    PieceToHistory contHist[PIECE_NB][SQUARE_NB];      // [prevPiece][prevTo] -> slice   (2 MB total)
    Move           killers[MAX_PLY + 2][2];

    void clearKillers() { std::memset(killers, 0, sizeof(killers)); }   // 0 == MOVE_NONE
    void clear()        { std::memset(this, 0, sizeof(*this)); }
};

// What the search remembers about each ply on the current path.
// The first STACK_OFFSET entries are sentinels so code can always look back 4 plies.
struct StackEntry {
    Move            currentMove;      // move being searched at this ply (MOVE_NULL for a null move)
    Move            excluded;         // move to skip (used by the singular-extension verification search)
    Piece           movedPiece;
    int             staticEval;       // static eval at this ply (VALUE_NONE when in check)
    int             doubleExtensions; // count of double singular extensions on the path to this ply
    PieceToHistory* cont;             // continuation-history slice for the move made at this ply
};
constexpr int STACK_OFFSET = 4;
