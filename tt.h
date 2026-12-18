// =====================================================================
// tt.h - Transposition table.
//
// Search reaches the same position by different move orders ("transpositions").
// We cache what we learned (score, best move, depth) keyed by the Zobrist hash,
// so the work is not repeated, and the stored best move improves move ordering.
//
// Layout: a cluster is 32 bytes = 3 entries of 10 bytes + padding, so a probe
// touches a single cache line. Entries from older searches are replaced first.
// =====================================================================
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "score.h"
#include "types.h"

// What the stored score means relative to the true value of the position:
enum Bound : uint8_t {
    BOUND_NONE  = 0,   // empty slot
    BOUND_UPPER = 1,   // true score <= stored (search failed low)
    BOUND_LOWER = 2,   // true score >= stored (search failed high / beta cutoff)
    BOUND_EXACT = 3    // true score == stored
};

struct TTData {
    bool  found = false;
    Move  move = MOVE_NONE;
    int   score = VALUE_NONE;
    int   eval = VALUE_NONE;   // cached static evaluation
    int   depth = 0;
    Bound bound = BOUND_NONE;
    bool  pv = false;          // this position was on the principal variation when it was stored
};

class TranspositionTable {
public:
    TranspositionTable() { resize(64); }

    void resize(size_t megabytes);   // also clears
    void clear();
    void newSearch() { generation = (generation + 1) & 31; }   // age entries of older searches

    TTData probe(Key key, int ply) const;
    void   store(Key key, Move m, int score, int eval, int depth, Bound b, int ply, bool pv = false);
    int    hashfull() const;         // permille of entries used, for UCI "info hashfull"
    // Ask the CPU to start loading this key's cluster into cache. Call it as soon as the child's
    // key is known; by the time the child node probes the table, the memory has arrived.
    void   prefetch(Key key) const { __builtin_prefetch(&table[index(key)]); }

private:
    struct Entry {
        uint16_t key16;     // low 16 bits of the hash: cheap collision filter
        uint16_t move;
        int16_t  score;
        int16_t  eval;
        uint8_t  depth8;
        uint8_t  genBound;  // generation (5 bits) << 3 | pv flag (1 bit) << 2 | bound (2 bits)
    };
    struct alignas(32) Cluster { Entry e[3]; };

    size_t index(Key key) const {   // map the 64-bit key to [0, size) without a slow modulo
        return size_t((static_cast<__uint128_t>(key) * table.size()) >> 64);
    }
    int relAge(const Entry& e) const { return (32 + generation - (e.genBound >> 3)) & 31; }

    std::vector<Cluster> table;
    uint8_t generation = 0;
};

extern TranspositionTable TT;
