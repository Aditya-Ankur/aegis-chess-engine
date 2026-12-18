// perft.h - node counting helpers (defined in main.cpp, used by the UCI "perft" command too)
#pragma once
#include <cstdint>
#include "position.h"

uint64_t perft(Position& pos, int depth);
uint64_t divide(Position& pos, int depth);
