// =====================================================================
// score.h - Score conventions shared by search, TT and UCI output.
//
// Scores are centipawns from the point of view of the SIDE TO MOVE.
// Mate scores encode the distance: "mate delivered at ply p" = MATE - p,
// so a faster mate is a bigger number and the search prefers it.
// =====================================================================
#pragma once
#include "types.h"

constexpr int INF         = 32000;               // bigger than any real score
constexpr int MATE        = 31000;               // score of mate at the root (ply 0)
constexpr int MATE_IN_MAX = MATE - MAX_PLY;      // anything >= this is a forced mate
constexpr int VALUE_NONE  = 32001;               // "no score" marker (fits in int16)
