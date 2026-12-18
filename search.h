// =====================================================================
// search.h - Public interface of the search: Limits + ThreadPool.
//
// The actual searcher (one per thread) lives in search.cpp. With N threads we use
// "Lazy SMP": every thread searches the SAME root position independently and they
// share only the transposition table. Threads that finish a position first leave
// results in the TT for the others, and slightly different depths/timings make the
// threads explore different parts of the tree. It is simple and scales well.
// =====================================================================
#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>
#include "position.h"
#include "tt.h"

// Everything a "go" command can specify.
struct Limits {
    int64_t  time[COLOR_NB] = {0, 0};   // remaining clock time per side (ms)
    int64_t  inc[COLOR_NB]  = {0, 0};   // increment per move (ms)
    int      movestogo = 0;             // moves until the next time control (0 = unknown)
    int      depth = 0;                 // search to this depth (0 = no limit)
    uint64_t nodes = 0;                 // stop after this many nodes (0 = no limit)
    int64_t  movetime = 0;              // search exactly this long (ms)
    bool     infinite = false;          // search until "stop"
};

class Searcher;   // one search worker per thread (defined in search.cpp)

class ThreadPool {
public:
    ThreadPool();
    ~ThreadPool();

    void setThreads(int n);             // (re)create n workers; call only while idle
    int  threadCount() const { return int(searchers.size()); }
    void clear();                       // "ucinewgame": forget all history tables

    // Blocking: searches `root`, prints "info ..." lines and finally "bestmove ...".
    // Run it on its own thread so the UCI loop can still receive "stop".
    void go(const Position& root, const Limits& limits);

    void stop();                        // GUI said "stop"
    void resetStop();
    uint64_t nodes() const;             // total nodes searched by all threads

    int  moveOverhead = 10;             // ms reserved for GUI/network latency
    bool silent = false;                // suppress "info" output (used by bench)

    // ---- results of the last search (used by the data generator) ----
    Move lastBest = MOVE_NONE;
    int  lastScore = 0;               // centipawns, side to move's point of view
    int  lastDepth = 0;

    // The transposition table this pool searches with. Normally the global one; the data
    // generator gives every game-playing thread its own so games do not disturb each other.
    TranspositionTable* tt = &TT;

    // ---- shared with the workers ----
    std::atomic<bool> abort{false};     // tells every worker to unwind immediately
    std::atomic<bool> uciStop{false};   // set by the GUI's "stop" (needed to end "go infinite")
    Limits  limits;
    bool    timed = false;
    int64_t optimum = 0;                // soft time limit (don't START a new iteration beyond ~this)
    int64_t maximum = 0;                // hard time limit (abort mid-iteration)
    std::chrono::steady_clock::time_point startTime;
    int64_t elapsedMs() const;

private:
    void initTime(const Position& root);
    std::vector<std::unique_ptr<Searcher>> searchers;
};
