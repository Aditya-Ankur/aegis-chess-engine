// uci.h - Universal Chess Interface front end.
#pragma once

void uciLoop(const char* executable);  // read commands from stdin until "quit"
void runBench(int depth);    // fixed-depth search over a set of positions: reproducible node count
