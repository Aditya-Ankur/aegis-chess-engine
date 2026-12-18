// =====================================================================
// eval.h - Static evaluation interface.
//
// The WHOLE rest of the engine only ever calls evaluate(). Part 4 replaces
// the body of eval.cpp with an NNUE network; nothing else has to change.
// =====================================================================
#pragma once
#include "position.h"

// Material values in centipawns, indexed by PieceType.
constexpr int PieceValue[PIECE_TYPE_NB] = {0, 100, 320, 330, 500, 900, 0, 0};

// Score in centipawns from the side to move's point of view.
int evaluate(const Position& pos);

// K vs K, K+minor vs K: no side can ever deliver mate.
bool insufficientMaterial(const Position& pos);
