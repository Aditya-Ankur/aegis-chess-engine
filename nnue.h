// =====================================================================
// nnue.h - NNUE ("Efficiently Updatable Neural Network") evaluation.
//
// Supported formats (loaded at runtime in the same binary):
//
//   AEGISNN1 (legacy, backwards-compatible):
//     768 inputs per perspective -> HIDDEN (512) x 2 -> 8 output buckets, SCReLU.
//
//   AEGISNN3 appends a residual branch to V2. Bit 2 enables 72 contact
//   counts and bit 3 enables two clipped 16-unit layers (see nnue/v3.md).
//   AEGISNN2 (king-bucketed, runtime HIDDEN):
//     (768 * KING_BUCKETS) inputs per perspective with optional horizontal king mirroring
//     -> HIDDEN (512/768/1024/1536, or any multiple of 16; multiple of 32 for pairwise)
//     -> 8 output buckets, SCReLU (flag bit 0 = 0) or PairwiseMul SCReLU (flag bit 0 = 1).
//
// QUANTISATION: layer 1 QA = 255, output layer QB = 64, SCALE = 400 centipawns.
// =====================================================================
#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include "position.h"

#ifndef NNUE_HIDDEN
#define NNUE_HIDDEN 512
#endif

namespace NNUE {

constexpr int BASE_INPUTS    = 768;
constexpr int INPUTS         = BASE_INPUTS;   // AEGISNN1 compatibility alias
constexpr int HIDDEN         = NNUE_HIDDEN;   // default build alias (runtime nets may differ)
constexpr int OUTPUT_BUCKETS = 8;
constexpr int QA             = 255;
constexpr int QB             = 64;
constexpr int SCALE          = 400;

constexpr int KING_BUCKETS_V2 = 8;
constexpr uint16_t FLAG_PAIRWISE = 1 << 0;
constexpr uint16_t FLAG_MIRROR   = 1 << 1;

// Mirrored king-bucket layout (must match nnue/nnue_format.py exactly).
// Indexed by perspective-relative king square (white: ksq, black: ksq ^ 56).
//   Rank 1 (home): a1/h1 -> 0, b1/g1 -> 1, c1/f1 -> 2, d1/e1 -> 3
//   Rank 2:        a2/b2/g2/h2 -> 4, c2/d2/e2/f2 -> 5
//   Ranks 3..4:    6
//   Ranks 5..8:    7
constexpr int KING_BUCKET_LAYOUT_V2[64] = {
    0, 1, 2, 3, 3, 2, 1, 0,
    4, 4, 5, 5, 5, 5, 4, 4,
    6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
};

// Load an AEGISNN1 or AEGISNN2 network file. On failure returns false and explains why.
bool     loadNetwork(const std::string& path, std::string& message);
bool     isLoaded();
void     unload();
int      loadedVersion();           // 0 if unloaded, else 1, 2 or 3
int      loadedHidden();
uint64_t networkEpoch();            // incremented on every load/unload (invalidates caches)

// AEGISNN1 feature index (no king buckets / no mirroring).
inline int featureIndex(Color persp, Piece pc, Square sq) {
    return (color_of(pc) == persp ? 0 : 384) + (type_of(pc) - 1) * 64 +
           (persp == WHITE ? int(sq) : int(sq) ^ 56);
}

// AEGISNN2 bucket/mirror helpers for perspective `persp` with own king on `ksq`.
inline int kingBucketV2(Color persp, Square ksq) {
    const int relK = (persp == WHITE) ? int(ksq) : (int(ksq) ^ 56);
    return KING_BUCKET_LAYOUT_V2[relK];
}

inline bool kingMirrorV2(Color persp, Square ksq) {
    const int relK = (persp == WHITE) ? int(ksq) : (int(ksq) ^ 56);
    return (relK & 7) >= 4;
}

inline int featureIndexV2(Color persp, Piece pc, Square sq, Square ksq, bool mirror) {
    const int relK = (persp == WHITE) ? int(ksq) : (int(ksq) ^ 56);
    const int flip = (mirror && (relK & 7) >= 4) ? 7 : 0;
    const int bucket = KING_BUCKET_LAYOUT_V2[relK];
    const int relSq = ((persp == WHITE) ? int(sq) : (int(sq) ^ 56)) ^ flip;
    return bucket * BASE_INPUTS + (color_of(pc) == persp ? 0 : 384) + (type_of(pc) - 1) * 64 + relSq;
}

// Evaluate a position from scratch (slow; for tools and the UCI "eval" command). Centipawns,
// from the point of view of the side to move.
int evaluateScratch(const Position& pos);

#if defined(__AVX512F__) && defined(__BMI__)
#define AEGIS_ATTACK_CACHE
// One lane per color and attacker type (knight through queen).
struct alignas(64) AttackCache {
    Bitboard sources[8]{}, attacks[8]{}, twice[8]{};
    Bitboard occupied = 0;
};
#endif

// Lazily updated accumulator stack with per-(perspective, bucket, mirror) Finny cache tables.
class AccumulatorStack {
public:
    void reset(const Position& root);                 // compute the root accumulators (and sync net size)
    void push(const DirtyPiece& changes);             // a move was made
    void pop() { --top; }                             // the move was undone
    int  evaluate(const Position& pos);               // centipawns, side to move's point of view

private:
    static constexpr int SIZE = MAX_PLY + 8;
    static constexpr int MAX_FINNY_SLOTS = KING_BUCKETS_V2 * 2;

    struct FinnyMeta {
        bool     initialized = false;
        Bitboard byColor[COLOR_NB] = {0, 0};
        Bitboard byType[PIECE_TYPE_NB] = {0};
    };

    void syncNet();
    void ensure(int persp, const Position& pos);
    void refreshFinny(int16_t* dst, const Position& pos, int persp, Square ksq);
    int16_t* accPtr(int ply, int persp) {
        return accBase + (size_t(ply) * 2 + size_t(persp)) * size_t(cachedHidden);
    }
    int16_t* finnyPtr(int persp, int slot) {
        return finnyBase + (size_t(persp) * MAX_FINNY_SLOTS + size_t(slot)) * size_t(cachedHidden);
    }

    std::vector<uint8_t> accStorage;
    std::vector<uint8_t> finnyStorage;
    int16_t*             accBase = nullptr;
    int16_t*             finnyBase = nullptr;
    FinnyMeta            finny[2][MAX_FINNY_SLOTS];
#ifdef AEGIS_ATTACK_CACHE
    AttackCache          attackCache;
#endif

    bool       computed[SIZE][2] = {};
    DirtyPiece dirty[SIZE];
    int        top = 0;
    uint64_t   cachedEpoch = 0;
    int        cachedHidden = 0;
};

}  // namespace NNUE
