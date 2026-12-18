// Checks that the incrementally updated NNUE accumulators equal a from-scratch evaluation.
// Random games with random make / unmake / null-move excursions; the evaluation is requested at
// random moments (so the lazy "catch up several moves at once" path is exercised too).
//   usage: nnue_test <network file>
#include <iostream>
#include <random>
#include "movegen.h"
#include "nnue.h"
#include "position.h"
int main(int argc, char** argv) {
    initEngine();
    std::string msg;
    if (argc < 2 || !NNUE::loadNetwork(argv[1], msg)) { std::cout << "cannot load network: " << msg << "\n"; return 1; }
    std::mt19937 rng(99);
    long checks = 0, bad = 0, promos = 0, castles = 0, eps = 0, nulls = 0;
    for (int game = 0; game < 400; ++game) {
        Position pos;
        NNUE::AccumulatorStack nn;
        nn.reset(pos);
        std::vector<Move> played;
        std::vector<bool> wasNull;
        for (int ply = 0; ply < 100; ++ply) {   // (the stack is sized for search depth, not whole games)
            MoveList l;
            generateLegal(pos, l);
            if (l.size() == 0) break;
            const int r = rng() % 20;
            if (r == 0 && !pos.inCheck()) {                      // null move
                pos.makeNullMove(); nn.push(pos.lastDirty()); played.push_back(MOVE_NONE); wasNull.push_back(true); ++nulls;
            } else if (r == 1 && !played.empty()) {              // take back the last move
                if (wasNull.back()) { pos.unmakeNullMove(); } else { pos.unmakeMove(played.back()); }
                nn.pop(); played.pop_back(); wasNull.pop_back();
            } else {
                Move m = l.moves[rng() % l.size()];
                if (is_promotion(m)) ++promos;
                if (is_castle(m)) ++castles;
                if (move_flag(m) == EP_CAPTURE) ++eps;
                pos.makeMove(m); nn.push(pos.lastDirty()); played.push_back(m); wasNull.push_back(false);
            }
            if (rng() % 4 == 0) {                                // evaluate only sometimes -> lazy multi-step updates
                ++checks;
                if (nn.evaluate(pos) != NNUE::evaluateScratch(pos)) {
                    if (++bad <= 3) std::cout << "MISMATCH in " << pos.fen() << " incremental " << nn.evaluate(pos)
                                              << " scratch " << NNUE::evaluateScratch(pos) << "\n";
                }
            }
        }
    }
    std::cout << checks << " evaluations compared (" << promos << " promotions, " << castles << " castles, " << eps
              << " en passant, " << nulls << " null moves in the games), " << bad << " mismatches\n";
    return bad ? 1 : 0;
}
