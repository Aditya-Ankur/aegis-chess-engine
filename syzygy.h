#pragma once

#include "movegen.h"
#include "score.h"

namespace Syzygy {
// Only change tables while the UCI worker is idle. Each worker reads the
// same memory-mapped files. Root DTZ probes run before any helpers start.
extern int maxPieces;
constexpr int WIN = 20000;  // Reserved win/loss marker, below the mate band.
void configure(const std::string& path);
int probeWdl(const Position& pos, int ply);
struct Result {
    Move move = MOVE_NONE;
    int score = 0;
    unsigned dtz = 0;
};
Result probeRoot(const Position& pos, const MoveList& legal);
} // namespace Syzygy
