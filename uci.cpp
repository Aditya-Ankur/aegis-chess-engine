// =====================================================================
// uci.cpp - The UCI protocol: how a chess GUI (Cute Chess, Arena, lichess-bot...)
// talks to the engine through stdin/stdout.
//
//   GUI -> engine : uci / isready / ucinewgame / position ... / go ... / stop / quit
//   engine -> GUI : id / option / uciok / readyok / info ... / bestmove ...
//
// The search runs on a separate thread so this loop stays responsive to "stop".
// =====================================================================
#include "uci.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "params.h"
#include "perft.h"
#include "position.h"
#include "search.h"
#include "tt.h"

namespace {

constexpr const char* ENGINE_NAME   = "Aegis";   // rename freely
constexpr const char* ENGINE_AUTHOR = "you";

// IMPORTANT: Position's constructor parses a FEN, which needs the attack tables built by
// initEngine(). Globals are constructed BEFORE main() runs, so these two must not be plain
// globals. A function-local static is constructed on first use, i.e. after initEngine().
Position& rootPosition() { static Position p; return p; }   // the game position set by "position ..."
ThreadPool& theSearcher() { static ThreadPool p; return p; }  // owns the search threads (Lazy SMP)
std::thread worker;                                         // the thread running go()

// Stop any running search and wait for it to finish printing "bestmove".
void stopSearch() {
    theSearcher().stop();
    if (worker.joinable()) worker.join();
}

// position [startpos | fen <FEN>] [moves m1 m2 ...]
void cmdPosition(std::istringstream& is) {
    std::string token, fen;
    is >> token;
    if (token == "startpos") {
        fen = START_FEN;
        is >> token;                              // consume the optional "moves"
    } else if (token == "fen") {
        while (is >> token && token != "moves") fen += token + " ";
    }
    rootPosition().setFen(fen);

    if (token == "moves") {
        int applied = 0;
        while (is >> token) {
            Move m = parseMove(rootPosition(), token);   // match against the legal moves
            if (m == MOVE_NONE) break;               // illegal/garbage move: stop here
            rootPosition().makeMove(m);
            // The state stack is finite (MAX_STATES). In very long games, re-seed it from the FEN.
            // (This forgets older repetition history, which is irrelevant that far into a game.)
            if (++applied % 800 == 0) rootPosition().setFen(rootPosition().fen());
        }
    }
}

// go [wtime x] [btime x] [winc x] [binc x] [movestogo x] [depth x] [nodes x] [movetime x] [infinite]
void cmdGo(std::istringstream& is) {
    Limits limits;
    std::string token;
    while (is >> token) {
        if      (token == "wtime")     is >> limits.time[WHITE];
        else if (token == "btime")     is >> limits.time[BLACK];
        else if (token == "winc")      is >> limits.inc[WHITE];
        else if (token == "binc")      is >> limits.inc[BLACK];
        else if (token == "movestogo") is >> limits.movestogo;
        else if (token == "depth")     is >> limits.depth;
        else if (token == "nodes")     is >> limits.nodes;
        else if (token == "movetime")  is >> limits.movetime;
        else if (token == "infinite")  limits.infinite = true;
        // "ponder", "searchmoves", ... are accepted and ignored
    }
    stopSearch();                                   // never run two searches at once
    theSearcher().resetStop();
    Position rootCopy = rootPosition();                 // the thread gets its own copy
    worker = std::thread([rootCopy, limits]() { theSearcher().go(rootCopy, limits); });
}

// setoption name <Name> value <Value>
void cmdSetOption(std::istringstream& is) {
    std::string token, name, value;
    is >> token;                                    // "name"
    while (is >> token && token != "value") name += (name.empty() ? "" : " ") + token;
    while (is >> token) value += (value.empty() ? "" : " ") + token;

    stopSearch();
    for (const ParamInfo& p : tunables())                       // tunable search parameter?
        if (name == p.name) { *p.ptr = std::clamp(std::stoi(value), p.lo, p.hi); initSearchTables(); return; }
    for (const ToggleInfo& t : toggles())
        if (name == t.name) { *t.ptr = (value == "true" || value == "1"); return; }
    if (name == "Hash")                 TT.resize(std::max(1, std::stoi(value)));
    else if (name == "EvalFile") {
        std::string msg;
        if (value.empty() || value == "none") { NNUE::unload(); msg = "network unloaded: using the classical evaluation"; }
        else NNUE::loadNetwork(value, msg);
        std::cout << "info string " << msg << std::endl;
    }
    else if (name == "Threads")         theSearcher().setThreads(std::clamp(std::stoi(value), 1, 256));
    else if (name == "Move Overhead")   theSearcher().moveOverhead = std::max(0, std::stoi(value));
}

}  // namespace

// ---------------------------------------------------------------------
// Bench: deterministic fixed-depth search over several positions. The total node count is
// a "fingerprint" of the search: if it changes, search behaviour changed. Part 3 will use it
// to prove that a speed-only change did not alter the search.
// ---------------------------------------------------------------------
void runBench(int depth) {
    static const char* FENS[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1",
        "8/8/4k3/8/8/4K3/4P3/8 w - - 0 1",
        "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1",
    };
    ThreadPool s;
    s.silent = true;
    uint64_t total = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const char* fen : FENS) {
        TT.clear();
        s.clear();
        Position p;
        p.setFen(fen);
        Limits lim;
        lim.depth = depth;
        s.resetStop();
        // go() prints "bestmove"; that is fine for bench output
        s.go(p, lim);
        total += s.nodes();
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "nodes " << total << " time " << int(sec * 1000) << " ms nps "
              << uint64_t(total / std::max(sec, 1e-9)) << std::endl;
}

void uciLoop() {
    // Use a network automatically if one called nn.bin sits in the working directory.
    { std::string msg; if (std::ifstream("nn.bin")) { NNUE::loadNetwork("nn.bin", msg); std::cout << "info string " << msg << std::endl; } }
    std::string line, cmd;
    while (std::getline(std::cin, line)) {
        std::istringstream is(line);
        is >> cmd;

        if (cmd == "uci") {
            std::cout << "id name " << ENGINE_NAME << "\n"
                      << "id author " << ENGINE_AUTHOR << "\n"
                      << "option name Hash type spin default 64 min 1 max 65536\n"
                      << "option name Threads type spin default 1 min 1 max 256\n"
                      << "option name EvalFile type string default nn.bin\n"
                      << "option name Move Overhead type spin default 10 min 0 max 5000\n"
;
            for (const ParamInfo& p : tunables())
                std::cout << "option name " << p.name << " type spin default " << *p.ptr << " min " << p.lo << " max " << p.hi << "\n";
            for (const ToggleInfo& t : toggles())
                std::cout << "option name " << t.name << " type check default " << (*t.ptr ? "true" : "false") << "\n";
            std::cout << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "ucinewgame") {
            stopSearch();
            TT.clear();
            theSearcher().clear();
        } else if (cmd == "position") {
            stopSearch();
            cmdPosition(is);
        } else if (cmd == "go") {
            cmdGo(is);
        } else if (cmd == "stop") {
            stopSearch();
        } else if (cmd == "setoption") {
            cmdSetOption(is);
        } else if (cmd == "quit") {
            break;
        }
        // ----- non-standard debugging commands -----
        else if (cmd == "d") {
            rootPosition().print();
        } else if (cmd == "eval") {
            std::cout << "classical eval (side to move): " << evaluate(rootPosition()) << " cp" << std::endl;
            if (NNUE::isLoaded()) std::cout << "NNUE eval (side to move): " << NNUE::evaluateScratch(rootPosition()) << " cp" << std::endl;
        } else if (cmd == "perft") {
            int depth = 5;
            is >> depth;
            Position p = rootPosition();
            std::cout << "nodes " << perft(p, depth) << std::endl;
        } else if (cmd == "params") {          // name current min max  (read by tests/spsa.py)
            for (const ParamInfo& p : tunables()) std::cout << p.name << " " << *p.ptr << " " << p.lo << " " << p.hi << "\n";
        } else if (cmd == "bench") {
            int depth = 10;
            is >> depth;
            stopSearch();
            runBench(depth);
        }
    }
    stopSearch();   // "quit" or end of input: don't leave a search thread running
}
