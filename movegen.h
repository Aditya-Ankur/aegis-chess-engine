// =====================================================================
// movegen.h - Move generation.
//
// We generate PSEUDO-legal moves (obey piece movement, and when in check,
// only moves that address the check) and then filter with Position::isLegal.
// Generation is split into CAPTURES and QUIETS so search can later try
// captures first without generating quiet moves it may never need.
//
//   CAPTURES = all captures + queen promotions (the "noisy" moves)
//   QUIETS   = non-captures + under-promotions
//   ALL      = CAPTURES + QUIETS, with no duplicates
// When the side to move is in check, every type produces the full set of
// evasions.
// =====================================================================
#pragma once
#include <string>
#include "position.h"

enum GenType { CAPTURES, QUIETS, ALL };

struct MoveList {
    Move moves[MAX_MOVES];
    int  count = 0;

    void        add(Move m)       { moves[count++] = m; }
    Move*       begin()           { return moves; }
    Move*       end()             { return moves + count; }
    const Move* begin() const     { return moves; }
    const Move* end() const       { return moves + count; }
    int         size() const      { return count; }
};

// Append pseudo-legal moves of the given type to `list`.
template <GenType T>
void generate(const Position& pos, MoveList& list);

// Append only fully legal moves (all types).
void generateLegal(const Position& pos, MoveList& list);

// Convert a UCI string like "e2e4" or "e7e8q" to a Move (MOVE_NONE if illegal/unknown).
Move parseMove(const Position& pos, const std::string& uci);

// Is `m` a move that generate<ALL> WOULD produce in this position?
// Used to validate moves that come from somewhere else (transposition table,
// killer moves) - they may belong to a different position (hash collision,
// sibling node), so they cannot be trusted blindly.
bool isPseudoLegal(const Position& pos, Move m);
