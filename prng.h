// =====================================================================
// prng.h - tiny deterministic random number generator (xorshift64*).
// Deterministic on purpose: same seed => same Zobrist keys and magics
// every run, which makes bugs reproducible.
// =====================================================================
#pragma once
#include <cstdint>

class PRNG {
    uint64_t s;  // the whole generator state

public:
    explicit PRNG(uint64_t seed) : s(seed) {}

    uint64_t rand64() {
        s ^= s >> 12;                       // three xor-shifts scramble the bits
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;  // final multiply improves the quality
    }

    // AND-ing three random numbers keeps ~1/8 of the bits set ("sparse").
    // Good magic numbers tend to have few set bits, so we search with these.
    uint64_t sparse_rand() { return rand64() & rand64() & rand64(); }
};
