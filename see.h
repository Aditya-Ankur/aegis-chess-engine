// =====================================================================
// see.h - Static Exchange Evaluation.
//
// seeGE(pos, m, t) answers: "if both sides keep capturing on m's destination
// square, always using their cheapest attacker and stopping whenever it is
// better to stop, does the side making m end up with at least t centipawns?"
// It is the standard way to tell winning captures (QxP defended by nothing)
// from losing ones (QxP defended by a pawn).
// =====================================================================
#pragma once
#include "position.h"

bool seeGE(const Position& pos, Move m, int threshold);
