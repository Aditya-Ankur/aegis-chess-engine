// =====================================================================
// main.cpp - Entry point.
//
//   ./chess                       start the UCI engine (what a chess GUI runs)
//   ./chess perft <depth> [fen]   count leaf nodes at <depth>
//   ./chess divide <depth> [fen]  node count per root move (for debugging)
//   ./chess test [maxdepth]       run the standard perft suite
//   ./chess bench [depth]         fixed-depth search benchmark
//   ./chess datagen [options]     generate NNUE training data (see: ./chess datagen --help)
// =====================================================================
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include "movegen.h"
#include "nnue.h"
#include "perft.h"
#include "position.h"
#include "datagen.h"
#include "params.h"
#include "uci.h"

// Count leaf nodes of the legal-move tree.
// Recursion depth equals `depth` (single digits), so stack use is negligible.
uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1;
    MoveList list;
    generateLegal(pos, list);
    if (depth == 1) return list.size();  // "bulk counting": no need to make the last move

    uint64_t nodes = 0;
    for (Move m : list) {
        pos.makeMove(m);
        nodes += perft(pos, depth - 1);
        pos.unmakeMove(m);
    }
    return nodes;
}

// Like perft but prints the count under each root move.
uint64_t divide(Position& pos, int depth) {
    MoveList list;
    generateLegal(pos, list);
    uint64_t total = 0;
    for (Move m : list) {
        pos.makeMove(m);
        uint64_t n = perft(pos, depth - 1);
        pos.unmakeMove(m);
        std::cout << moveToUci(m) << ": " << n << "\n";
        total += n;
    }
    return total;
}

struct PerftCase {
    const char*           fen;
    std::vector<uint64_t> nodes;  // nodes[i] = expected count at depth i+1
};

// Well-known positions from the chessprogramming wiki "Perft Results".
static const PerftCase SUITE[] = {
    {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
     {20, 400, 8902, 197281, 4865609, 119060324}},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",  // "Kiwipete"
     {48, 2039, 97862, 4085603, 193690690}},
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
     {14, 191, 2812, 43238, 674624, 11030083}},
    {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
     {6, 264, 9467, 422333, 15833292}},
    {"r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",      // mirror of the above
     {6, 264, 9467, 422333, 15833292}},
    {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
     {44, 1486, 62379, 2103487, 89941194}},
    {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
     {46, 2079, 89890, 3894594, 164075551}},
};

static double nowSeconds() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int runSuite(int maxDepth) {
    int failures = 0;
    uint64_t totalNodes = 0;
    double t0 = nowSeconds();
    for (const PerftCase& tc : SUITE) {
        Position pos;
        pos.setFen(tc.fen);
        std::cout << tc.fen << "\n";
        for (int d = 1; d <= maxDepth && d <= (int)tc.nodes.size(); ++d) {
            uint64_t got = perft(pos, d);
            totalNodes += got;
            bool ok = (got == tc.nodes[d - 1]);
            std::cout << "  depth " << d << ": " << got << (ok ? "  OK" : "  FAIL (expected " + std::to_string(tc.nodes[d - 1]) + ")") << "\n";
            if (!ok) ++failures;
        }
    }
    double dt = nowSeconds() - t0;
    std::cout << "\n" << totalNodes << " nodes in " << dt << " s  (" << uint64_t(totalNodes / dt / 1e6) << " Mnps)\n";
    std::cout << (failures ? "SOME TESTS FAILED\n" : "ALL TESTS PASSED\n");
    return failures ? 1 : 0;
}

#ifdef AEGIS_SF19
#include "sf19/bridge.h"
#endif
int main(int argc, char** argv) {
    initEngine();
#ifdef AEGIS_RUN4
    // Tournament builds use the tuned defaults in params.h regardless of the GUI's working directory.
    initSearchTables();
    if (argc == 1 || std::string(argv[1]) == "bench") {
#ifdef AEGIS_SF19
        const auto path = std::filesystem::absolute(argv[0]).parent_path() / SFBridge::fileName;
        if (!SFBridge::load(path)) {
            std::cerr << "Failed to load Stockfish 19 NNUE from " << path << std::endl;
            return 1;
        }
#endif
        std::string message;
        if (!NNUE::loadNetwork("embedded", message)) {
            std::cerr << "Failed to load embedded network: " << message << std::endl;
            return 1;
        }
    }
#else
    loadParamFile("params.txt");
#endif

    if (argc == 1) { uciLoop(argv[0]); return 0; }   // GUIs start us with no arguments
    std::string cmd = argv[1];
    if (cmd == "datagen") return runDatagen(argc - 2, argv + 2);
    if (cmd == "bench") { runBench(argc > 2 ? std::stoi(argv[2]) : 10); return 0; }

    if (cmd == "test") return runSuite(argc > 2 ? std::stoi(argv[2]) : 5);

    if (cmd == "perft" || cmd == "divide") {
        int depth = argc > 2 ? std::stoi(argv[2]) : 5;
        std::string fen;
        for (int i = 3; i < argc; ++i) fen += std::string(argv[i]) + " ";
        if (fen.empty()) fen = START_FEN;

        Position pos;
        pos.setFen(fen);
        double t0 = nowSeconds();
        uint64_t n = (cmd == "divide") ? divide(pos, depth) : perft(pos, depth);
        double dt = nowSeconds() - t0;
        std::cout << "nodes: " << n << "  time: " << dt << " s  (" << uint64_t(n / dt / 1e6) << " Mnps)\n";
        return 0;
    }

    std::cout << "usage: chess [test [maxdepth] | perft <depth> [fen] | divide <depth> [fen] | bench [depth]]\n";
    return 1;
}
