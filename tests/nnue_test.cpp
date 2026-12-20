// Checks that the incrementally updated NNUE accumulators (including Finny-table refreshes
// across king-bucket and horizontal-mirror boundaries) equal a from-scratch evaluation.
// Supports testing multiple network files (v1, v2 and v3) in a single process.
//   usage: nnue_test <net1> [net2 ...]
#include <iostream>
#include <random>
#include <vector>
#include "movegen.h"
#include "nnue.h"
#include "position.h"
#ifdef AEGIS_SF19
#include "sf19/bridge.h"
using TestStack = SFBridge::Stack;
static int scratch(const Position& pos) { return SFBridge::scratch(pos); }
#else
using TestStack = NNUE::AccumulatorStack;
static int scratch(const Position& pos) { return NNUE::evaluateScratch(pos); }
#endif

static int testNetwork(const char* path, uint32_t seed) {
#ifdef AEGIS_SF19
    if (!SFBridge::load(path)) return 1;
    const bool stress = true;
#else
    std::string msg;
    if (!NNUE::loadNetwork(path, msg)) {
        std::cout << "cannot load network: " << msg << "\n";
        return 1;
    }
    std::cout << "testing " << msg << "\n";
    const bool stress = NNUE::loadedVersion() == 3;
#endif
    std::mt19937 rng(seed);
    long checks = 0, bad = 0, promos = 0, castles = 0, eps = 0, nulls = 0, kingMoves = 0;
    TestStack nn;

    // Reuse the cache across roots with double attacks, a change of victim
    // type, an opened ray, and a third knight followed by a normal position.
    if (stress) {
        for (const char* fen : {
            "6k1/8/8/3q4/8/2N1N3/8/6K1 w - - 0 1",
            "6k1/8/8/3r4/8/2N1N3/8/6K1 b - - 0 1",
            "6k1/8/8/3r4/3P4/8/8/3R2K1 w - - 0 1",
            "6k1/8/8/3r4/8/8/8/3R2K1 w - - 0 1",
            "6k1/8/8/3r4/8/2N1N3/8/3N2K1 w - - 0 1",
            "6k1/8/8/3r4/8/2N1N3/8/6K1 w - - 0 1"
        }) {
            Position pos;
            pos.setFen(fen);
            nn.reset(pos);
            ++checks;
            if (nn.evaluate(pos) != scratch(pos)) {
                std::cout << "MISMATCH after reset in " << fen << "\n";
                ++bad;
            }
        }
    }

    // Also include castling/king-mirror stress positions.
    const char* starts[] = {
        START_FEN.c_str(),
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    };

    for (int game = 0; game < 400; ++game) {
        Position pos;
        pos.setFen(starts[game % 4]);
        nn.reset(pos);
        std::vector<Move> played;
        std::vector<bool> wasNull;
        for (int ply = 0; ply < 100; ++ply) {
            MoveList l;
            generateLegal(pos, l);
            if (l.size() == 0) break;
            const int r = rng() % 20;
            if (r == 0 && !pos.inCheck()) {
                pos.makeNullMove();
                nn.push(pos.lastDirty());
                played.push_back(MOVE_NONE);
                wasNull.push_back(true);
                ++nulls;
            } else if (r == 1 && !played.empty()) {
                if (wasNull.back()) pos.unmakeNullMove();
                else pos.unmakeMove(played.back());
                nn.pop();
                played.pop_back();
                wasNull.pop_back();
            } else {
                Move m = l.moves[rng() % l.size()];
                if (type_of(pos.pieceOn(from_sq(m))) == KING) ++kingMoves;
                if (is_promotion(m)) ++promos;
                if (is_castle(m)) ++castles;
                if (move_flag(m) == EP_CAPTURE) ++eps;
                pos.makeMove(m);
                nn.push(pos.lastDirty());
                played.push_back(m);
                wasNull.push_back(false);
            }
            if (rng() % 3 == 0) {
                ++checks;
                const int inc = nn.evaluate(pos);
                const int scr = scratch(pos);
                if (inc != scr) {
                    if (++bad <= 5) {
                        std::cout << "MISMATCH in " << pos.fen()
                                  << " incremental " << inc << " scratch " << scr << "\n";
                    }
                }
            }
        }
    }
    std::cout << "  " << checks << " evaluations compared (" << kingMoves << " king moves, "
              << promos << " promotions, " << castles << " castles, " << eps << " en passant, "
              << nulls << " null moves), " << bad << " mismatches\n";
    return bad ? 1 : 0;
}

int main(int argc, char** argv) {
    initEngine();
    if (argc < 2) {
        std::cout << "usage: nnue_test <net1> [net2 ...]\n";
        return 1;
    }
    int fail = 0;
    for (int i = 1; i < argc; ++i)
        fail |= testNetwork(argv[i], 99u + uint32_t(i) * 17u);
    return fail;
}
