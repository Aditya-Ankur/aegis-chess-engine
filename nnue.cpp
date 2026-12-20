// =====================================================================
// nnue.cpp - AEGISNN1 / AEGISNN2 / AEGISNN3 engine with SIMD kernels
//            and Finny-table bucket refreshes.
// =====================================================================
#include "nnue.h"
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#ifdef AEGIS_RUN4
#include <sstream>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace NNUE {
namespace {

template <typename T>
struct AlignedBuf {
    std::vector<uint8_t> raw;
    T*                   ptr = nullptr;
    size_t               count = 0;

    void allocate(size_t n) {
        count = n;
        raw.assign(n * sizeof(T) + 63, 0);
        uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
        uintptr_t aligned = (addr + 63) & ~uintptr_t(63);
        ptr = reinterpret_cast<T*>(aligned);
    }
    T* data() { return ptr; }
    const T* data() const { return ptr; }
    size_t bytes() const { return count * sizeof(T); }
};

inline int16_t* align64Buf(std::vector<uint8_t>& raw, size_t count) {
    raw.assign(count * sizeof(int16_t) + 63, 0);
    uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
    uintptr_t aligned = (addr + 63) & ~uintptr_t(63);
    return reinterpret_cast<int16_t*>(aligned);
}

#pragma pack(push, 1)
struct HeaderV1 {          // 32 bytes ("AEGISNN1")
    char     magic[8];
    uint32_t hidden;
    uint32_t inputs;
    uint32_t buckets;
    uint16_t qa;
    uint16_t qb;
    int32_t  scale;
    uint32_t reserved;
};

struct HeaderV2 {          // 32 bytes ("AEGISNN2")
    char     magic[8];
    uint32_t hidden;
    uint32_t inputs;
    uint32_t buckets;
    uint16_t qa;
    uint16_t qb;
    int32_t  scale;
    uint16_t kingBuckets;
    uint16_t flags;        // bit 0: pairwiseMul, bit 1: horizontalMirror
};
#pragma pack(pop)
static_assert(sizeof(HeaderV1) == 32, "v1 header must be 32 bytes");
static_assert(sizeof(HeaderV2) == 32, "v2 header must be 32 bytes");

// Input-major int16 weights. A contact is an occupied enemy square under
// geometric attack. Multiple attackers on the same target count separately.
constexpr int QH = 4096;
constexpr uint16_t FLAG_THREATS = 4, FLAG_DEEP = 8;

#ifdef AEGIS_ATTACK_CACHE
// Revalidate against the last position actually evaluated by this worker.
// A slider ray can only change when a square up to and including its first
// blocker changes occupancy. Changes beyond that blocker are irrelevant.
bool refreshAttacks(AttackCache& cache, const Position& pos) {
    const auto types = _mm256_set_epi64x(pos.pieces(QUEEN), pos.pieces(ROOK),
                                         pos.pieces(BISHOP), pos.pieces(KNIGHT));
    const auto white = _mm512_set1_epi64(pos.pieces(WHITE));
    const auto both = _mm512_mask_set1_epi64(white, 0xf0, pos.pieces(BLACK));
    const auto sources = _mm512_and_si512(both, _mm512_maskz_broadcast_i64x4(0xff, types));
    const auto diff = _mm512_set1_epi64(cache.occupied ^ pos.pieces());
    // Lanes 0 and 4 are knights. Only a source change affects their attacks.
    const unsigned update = _mm512_cmpneq_epi64_mask(sources, _mm512_load_si512(cache.sources))
                          | _mm512_mask_test_epi64_mask(0xee, diff, _mm512_load_si512(cache.attacks));
    alignas(64) Bitboard current[8];
    _mm512_store_si512(current, sources);
    auto refresh = [&](int i) {
        if (!(update & (1u << i))) return Bitboard(0);
        const PieceType pt = PieceType(KNIGHT + (i & 3));
        Bitboard pieces = current[i];
        // TZCNT(0) = 64. Mask to a safe lookup index and discard the
        // resulting attacks for absent pieces, avoiding two branches.
        const Square x = Square(_tzcnt_u64(pieces) & 63);
        const Bitboard a = attacks_bb(pt, x, pos.pieces()) & -Bitboard(pieces != 0);
        pieces &= pieces - 1;
        const Square y = Square(_tzcnt_u64(pieces) & 63);
        const Bitboard b = attacks_bb(pt, y, pos.pieces()) & -Bitboard(pieces != 0);
        cache.attacks[i] = a | b;
        cache.twice[i] = a & b;
        return pieces & (pieces - 1);
    };
    if (refresh(0) | refresh(1) | refresh(2) | refresh(3)
        | refresh(4) | refresh(5) | refresh(6) | refresh(7)) {
        // A promotion left more than two attackers in a lane. Discard
        // partially refreshed data and let the full scan count them.
        cache = {};
        return false;
    }
    _mm512_store_si512(cache.sources, sources);
    cache.occupied = pos.pieces();
    return true;
}
#else
struct AttackCache {};
#endif

struct Residual {
    bool threats = false, deep = false;
    int16_t contacts[72 * 16]{};
    int16_t w1[32][16]{}, b1[16]{}, w2[16][16]{}, b2[16]{}, readout[16][8]{};
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
    // Each lane accumulates a pair of inputs into one of 16 outputs.
    alignas(64) int16_t packed[24][32]{};
    template<int Pairs>
    static __m256i layer(const int16_t* x, const int16_t (*w)[32], __m512i bias) {
        __m512i a = bias, b = _mm512_setzero_si512();
        for (int i = 0; i < Pairs; i += 2) {
            int32_t p, q;
            std::memcpy(&p, x + 2 * i, 4);
            std::memcpy(&q, x + 2 * i + 2, 4);
            a = _mm512_dpwssd_epi32(a, _mm512_set1_epi32(p), _mm512_load_si512(w[i]));
            b = _mm512_dpwssd_epi32(b, _mm512_set1_epi32(q), _mm512_load_si512(w[i+1]));
        }
        const auto scaled = _mm512_maskz_srai_epi32(0xffff, _mm512_add_epi32(a, b), 12);
        const auto positive = _mm512_maskz_max_epi32(0xffff, scaled, _mm512_setzero_si512());
        return _mm512_maskz_cvtepi32_epi16(0xffff, _mm512_maskz_min_epi32(0xffff, positive, _mm512_set1_epi32(QA)));
    }
#endif

    bool read(std::istream& in) {
        auto tensor = [&](int16_t* dst, int count) {
            if (!in.read(reinterpret_cast<char*>(dst), count * sizeof(int16_t))) return false;
            for (int i = 0; i < count; ++i)
                if (dst[i] < -2 * QH || dst[i] > 2 * QH) return false;
            return true;
        };
        if (threats && !tensor(contacts, 72 * (deep ? 16 : OUTPUT_BUCKETS))) return false;
        if (!deep) return true;
        for (auto& row : w1) if (!tensor(row, 16)) return false;
        if (!tensor(b1, 16)) return false;
        for (auto& row : w2) if (!tensor(row, 16)) return false;
        if (!tensor(b2, 16)) return false;
        for (auto& row : readout) if (!tensor(row, OUTPUT_BUCKETS)) return false;
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
        static_assert(QH == 1 << 12);
        for (int i = 0; i < 48; ++i)
            for (int j = 0; j < 16; ++j)
                packed[i / 2][2 * j + i % 2] = i < 32 ? w1[i][j] : w2[i-32][j];
#endif
        return true;
    }

#ifdef AEGIS_ATTACK_CACHE
    template<bool Deep>
    void project(const AttackCache& cache, const Position& pos, int bucket, int32_t* first) const {
        const auto enemies = _mm512_mask_set1_epi64(_mm512_set1_epi64(pos.pieces(BLACK)),
                                                    0xf0, pos.pieces(WHITE));
        const Bitboard w = pos.pieces(WHITE, PAWN), b = pos.pieces(BLACK, PAWN);
        const auto other = _mm512_setr_epi64(shift<NORTH_EAST>(w), shift<NORTH_WEST>(w),
            KingAttacks[pos.kingSquare(WHITE)], 0, shift<SOUTH_EAST>(b), shift<SOUTH_WEST>(b),
            KingAttacks[pos.kingSquare(BLACK)], 0);
        const auto a = _mm512_and_si512(_mm512_load_si512(cache.attacks), enemies);
        const auto d = _mm512_and_si512(_mm512_load_si512(cache.twice), enemies);
        const auto p = _mm512_and_si512(other, enemies);
        alignas(64) Bitboard targets[24];
        _mm512_store_si512(targets, a);
        _mm512_store_si512(targets + 8, p);
        _mm512_store_si512(targets + 16, d);
        unsigned mask = _mm512_test_epi64_mask(a, a) | (_mm512_test_epi64_mask(p, p) << 8)
                      | (_mm512_test_epi64_mask(d, d) << 16);
        // Lanes 0..7 are N/B/R/Q, 8..15 are pawn east/west and king,
        // 16..23 repeat N/B/R/Q for double attacks. XOR 4 swaps colors.
        static constexpr int base[] = {6,12,18,24,42,48,54,60, 0,0,30,0,36,36,66,0};
        while (mask) {
            const int i = __builtin_ctz(mask);
            mask &= mask - 1;
            Bitboard hits = targets[i];
            const int offset = base[(i & 15) ^ (4 * pos.sideToMove())];
            do {
                const int id = offset + type_of(pos.pieceOn(pop_lsb(hits))) - 1;
                if constexpr (Deep) {
                    for (int j = 0; j < 16; ++j) first[j] += contacts[id * 16 + j];
                } else {
                    first[0] += contacts[id * OUTPUT_BUCKETS + bucket];
                }
            } while (hits);
        }
    }
#endif

    template<bool Deep>
    int score(const int16_t* us, const int16_t* them, const Position& pos, int bucket, AttackCache* cache) const {
        int32_t first[16]{};
#ifdef AEGIS_ATTACK_CACHE
        if (threats && cache && refreshAttacks(*cache, pos))
            project<Deep>(*cache, pos, bucket, first);
        else
#else
        (void)cache;
#endif
        if (threats) {
            for (Color c : {WHITE, BLACK}) {
                const int offset = c == pos.sideToMove() ? 0 : 36;
                const auto addHits = [&](PieceType pt, Bitboard hits) {
                    hits &= pos.pieces(~c);
                    while (hits) {
                        const int victim = type_of(pos.pieceOn(pop_lsb(hits))) - 1;
                        const int id = offset + (pt - 1) * 6 + victim;
                        if constexpr (Deep) {
                            for (int j = 0; j < 16; ++j) first[j] += contacts[id * 16 + j];
                        } else {
                            first[0] += contacts[id * OUTPUT_BUCKETS + bucket];
                        }
                    }
                };
                // Keep the two pawn directions separate so a forked target counts twice.
                const Bitboard pawns = pos.pieces(c, PAWN);
                addHits(PAWN, c == WHITE ? shift<NORTH_EAST>(pawns) : shift<SOUTH_EAST>(pawns));
                addHits(PAWN, c == WHITE ? shift<NORTH_WEST>(pawns) : shift<SOUTH_WEST>(pawns));
                Bitboard sources = pos.pieces(c) ^ pawns;
                while (sources) {
                    const Square from = pop_lsb(sources);
                    const PieceType pt = type_of(pos.pieceOn(from));
                    addHits(pt, attacks_bb(pt, from, pos.pieces()));
                }
            }
        }
        if constexpr (!Deep) return first[0] * QA / (QH / QB);

#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
        alignas(32) int16_t x[32];
        for (int i = 0; i < 16; ++i) {
            x[i] = std::clamp<int>(us[i], 0, QA);
            x[16+i] = std::clamp<int>(them[i], 0, QA);
        }
        const auto bias = [](const int16_t* p) {
            return _mm512_maskz_cvtepi16_epi32(0xffff, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
        };
        const auto qa = _mm512_set1_epi32(QA);
        const auto base = _mm512_add_epi32(bias(b1), _mm512_loadu_si512(first));
        const auto hidden = layer<16>(x, packed, _mm512_mullo_epi32(base, qa));
        _mm256_store_si256(reinterpret_cast<__m256i*>(x), hidden);
        const auto final = layer<8>(x, packed + 16, _mm512_mullo_epi32(bias(b2), qa));
        _mm256_store_si256(reinterpret_cast<__m256i*>(x), final);
        int32_t result = 0;
        for (int j = 0; j < 16; ++j) result += x[j] * readout[j][bucket];
#else
        int32_t second[16];
        for (int j = 0; j < 16; ++j) {
            first[j] = (first[j] + b1[j]) * QA;
            second[j] = b2[j] * QA;
        }
        for (int i = 0; i < 32; ++i) {
            const int x = std::clamp<int>(i < 16 ? us[i] : them[i - 16], 0, QA);
            for (int j = 0; j < 16; ++j) first[j] += x * w1[i][j];
        }
        for (int i = 0; i < 16; ++i) {
            const int x = std::clamp(first[i] / QH, 0, QA);
            for (int j = 0; j < 16; ++j) second[j] += x * w2[i][j];
        }
        int32_t result = 0;
        for (int j = 0; j < 16; ++j)
            result += std::clamp(second[j] / QH, 0, QA) * readout[j][bucket];
#endif
        return result / (QH / QB);
    }
};

struct Network {
    std::unique_ptr<Residual> head;
    int      version = 1;
    int      hidden = 0;
    int      inputs = 0;
    int      kingBuckets = 1;
    int      outBuckets = OUTPUT_BUCKETS;
    bool     mirrorKing = false;
    bool     pairwise = false;
    uint64_t epoch = 0;

    AlignedBuf<int16_t> ftWeights;   // [inputs * hidden]
    AlignedBuf<int16_t> ftBias;      // [hidden]
    AlignedBuf<int16_t> outWeights;  // [outBuckets * (pairwise ? hidden : 2 * hidden)]
    AlignedBuf<int32_t> outBias;     // [outBuckets]
};

std::unique_ptr<Network> net;
std::atomic<uint64_t> g_epoch{1};

// ---------------------------------------------------------------------
// Feature index helpers (work for both v1 and v2)
// ---------------------------------------------------------------------
inline void featureParams(const Network& n, Color persp, Square ksq, int& bucketBase, int& flip) {
    if (n.kingBuckets == 1 && !n.mirrorKing) {
        bucketBase = 0;
        flip = 0;
        return;
    }
    const int relK = (persp == WHITE) ? int(ksq) : (int(ksq) ^ 56);
    flip = (n.mirrorKing && (relK & 7) >= 4) ? 7 : 0;
    bucketBase = (n.kingBuckets > 1 ? KING_BUCKET_LAYOUT_V2[relK] : 0) * BASE_INPUTS;
}

inline int featIdxFast(int bucketBase, int flip, Color persp, Piece pc, Square sq) {
    const int relSq = ((persp == WHITE) ? int(sq) : (int(sq) ^ 56)) ^ flip;
    return bucketBase + (color_of(pc) == persp ? 0 : 384) + (type_of(pc) - 1) * 64 + relSq;
}

inline int slotOf(const Network& n, Color persp, Square ksq) {
    if (n.kingBuckets == 1 && !n.mirrorKing) return 0;
    const int relK = (persp == WHITE) ? int(ksq) : (int(ksq) ^ 56);
    const int bk = n.kingBuckets > 1 ? KING_BUCKET_LAYOUT_V2[relK] : 0;
    const int mr = (n.mirrorKing && (relK & 7) >= 4) ? 1 : 0;
    return bk * 2 + mr;
}

// ---------------------------------------------------------------------
// SIMD kernels (compile-time H for hot sizes + generic runtime H fallback)
// ---------------------------------------------------------------------
#if defined(__AVX2__)
inline int32_t hsum256_epi32(__m256i sum) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

template <int FixedH>
inline int32_t screluDotImpl(const int16_t* acc, const int16_t* w, int runtimeH) {
    const int H = FixedH > 0 ? FixedH : runtimeH;
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(QA);
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < H; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
        const __m256i ww = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        const __m256i vw = _mm256_mullo_epi16(v, ww);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(vw, v));
    }
    return hsum256_epi32(sum);
#else
    int32_t sum = 0;
    for (int i = 0; i < H; ++i) {
        const int v = acc[i] < 0 ? 0 : (acc[i] > QA ? QA : acc[i]);
        const int vw = int(int16_t(v * w[i]));
        sum += vw * v;
    }
    return sum;
#endif
}

template <int FixedH>
inline int32_t pairwiseDotImpl(const int16_t* acc, const int16_t* w, int runtimeH) {
    const int H = FixedH > 0 ? FixedH : runtimeH;
    const int half = H / 2;
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(QA);
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < half; i += 16) {
        __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + half + i));
        v0 = _mm256_min_epi16(_mm256_max_epi16(v0, zero), qa);
        v1 = _mm256_min_epi16(_mm256_max_epi16(v1, zero), qa);
        const __m256i ww = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i));
        const __m256i vw = _mm256_mullo_epi16(v0, ww);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(vw, v1));
    }
    return hsum256_epi32(sum);
#else
    int32_t sum = 0;
    for (int i = 0; i < half; ++i) {
        const int a = acc[i] < 0 ? 0 : (acc[i] > QA ? QA : acc[i]);
        const int b = acc[half + i] < 0 ? 0 : (acc[half + i] > QA ? QA : acc[half + i]);
        const int aw = int(int16_t(a * w[i]));
        sum += aw * b;
    }
    return sum;
#endif
}

template <int FixedH>
inline void vecSubAddImpl(int16_t* dst, const int16_t* src, const int16_t* sub0, const int16_t* add0, int runtimeH) {
    const int H = FixedH > 0 ? FixedH : runtimeH;
#if defined(__AVX512BW__)
    if constexpr (FixedH == 1024) {
        for (int i = 0; i < FixedH; i += 32) {
            const __m512i delta = _mm512_sub_epi16(_mm512_load_si512(add0 + i), _mm512_load_si512(sub0 + i));
            _mm512_store_si512(dst + i, _mm512_add_epi16(_mm512_load_si512(src + i), delta));
        }
        return;
    }
#endif
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
        v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < H; ++i) dst[i] = int16_t(src[i] - sub0[i] + add0[i]);
#endif
}

template <int FixedH>
inline void vecSubSubAddImpl(int16_t* dst, const int16_t* src,
                             const int16_t* sub0, const int16_t* sub1, const int16_t* add0, int runtimeH) {
    const int H = FixedH > 0 ? FixedH : runtimeH;
#if defined(__AVX512BW__)
    if constexpr (FixedH == 1024) {
        for (int i = 0; i < FixedH; i += 32) {
            const __m512i delta = _mm512_sub_epi16(_mm512_load_si512(add0 + i), _mm512_load_si512(sub0 + i));
            const __m512i base = _mm512_sub_epi16(_mm512_load_si512(src + i), _mm512_load_si512(sub1 + i));
            _mm512_store_si512(dst + i, _mm512_add_epi16(base, delta));
        }
        return;
    }
#endif
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + i));
        v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub0 + i)));
        v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(sub1 + i)));
        v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(add0 + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < H; ++i) dst[i] = int16_t(src[i] - sub0[i] - sub1[i] + add0[i]);
#endif
}

template <int FixedH>
inline void vecAddImpl(int16_t* dst, const int16_t* w, int runtimeH) {
    const int H = FixedH > 0 ? FixedH : runtimeH;
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
        v = _mm256_add_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < H; ++i) dst[i] = int16_t(dst[i] + w[i]);
#endif
}

template <int FixedH>
inline void vecSubImpl(int16_t* dst, const int16_t* w, int runtimeH) {
    const int H = FixedH > 0 ? FixedH : runtimeH;
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 16) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i*>(dst + i));
        v = _mm256_sub_epi16(v, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), v);
    }
#else
    for (int i = 0; i < H; ++i) dst[i] = int16_t(dst[i] - w[i]);
#endif
}

template <int FixedH>
inline void applyDeltaRowsImpl(int16_t* acc, const int16_t* const* addRows, int nAdd,
                               const int16_t* const* remRows, int nRem, int runtimeH) {
    const int H = FixedH > 0 ? FixedH : runtimeH;
#if defined(__AVX2__)
    int i = 0;
    for (; i + 128 <= H; i += 128) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 48));
        __m256i r4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 64));
        __m256i r5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 80));
        __m256i r6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 96));
        __m256i r7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i + 112));
        for (int k = 0; k < nRem; ++k) {
            const int16_t* w = remRows[k] + i;
            r0 = _mm256_sub_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
            r1 = _mm256_sub_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_sub_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_sub_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
            r4 = _mm256_sub_epi16(r4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
            r5 = _mm256_sub_epi16(r5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
            r6 = _mm256_sub_epi16(r6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
            r7 = _mm256_sub_epi16(r7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
        }
        for (int k = 0; k < nAdd; ++k) {
            const int16_t* w = addRows[k] + i;
            r0 = _mm256_add_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
            r1 = _mm256_add_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_add_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_add_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
            r4 = _mm256_add_epi16(r4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
            r5 = _mm256_add_epi16(r5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
            r6 = _mm256_add_epi16(r6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
            r7 = _mm256_add_epi16(r7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 48), r3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 64), r4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 80), r5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 96), r6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i + 112), r7);
    }
    for (; i < H; i += 16) {
        __m256i r = _mm256_load_si256(reinterpret_cast<const __m256i*>(acc + i));
        for (int k = 0; k < nRem; ++k)
            r = _mm256_sub_epi16(r, _mm256_load_si256(reinterpret_cast<const __m256i*>(remRows[k] + i)));
        for (int k = 0; k < nAdd; ++k)
            r = _mm256_add_epi16(r, _mm256_load_si256(reinterpret_cast<const __m256i*>(addRows[k] + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(acc + i), r);
    }
#else
    for (int k = 0; k < nRem; ++k) {
        const int16_t* w = remRows[k];
        for (int i = 0; i < H; ++i) acc[i] = int16_t(acc[i] - w[i]);
    }
    for (int k = 0; k < nAdd; ++k) {
        const int16_t* w = addRows[k];
        for (int i = 0; i < H; ++i) acc[i] = int16_t(acc[i] + w[i]);
    }
#endif
}

template <int FixedH>
inline void refreshFromScratchImpl(int16_t* dst, const int16_t* bias,
                                   const int16_t* const* rows, int nrows, int runtimeH) {
    const int H = FixedH > 0 ? FixedH : runtimeH;
#if defined(__AVX2__)
    int i = 0;
    for (; i + 128 <= H; i += 128) {
        __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i));
        __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 16));
        __m256i r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 32));
        __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 48));
        __m256i r4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 64));
        __m256i r5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 80));
        __m256i r6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 96));
        __m256i r7 = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i + 112));
        for (int k = 0; k < nrows; ++k) {
            const int16_t* w = rows[k] + i;
            r0 = _mm256_add_epi16(r0, _mm256_load_si256(reinterpret_cast<const __m256i*>(w)));
            r1 = _mm256_add_epi16(r1, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 16)));
            r2 = _mm256_add_epi16(r2, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 32)));
            r3 = _mm256_add_epi16(r3, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 48)));
            r4 = _mm256_add_epi16(r4, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 64)));
            r5 = _mm256_add_epi16(r5, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 80)));
            r6 = _mm256_add_epi16(r6, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 96)));
            r7 = _mm256_add_epi16(r7, _mm256_load_si256(reinterpret_cast<const __m256i*>(w + 112)));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), r0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 16), r1);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 32), r2);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 48), r3);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 64), r4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 80), r5);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 96), r6);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i + 112), r7);
    }
    for (; i < H; i += 16) {
        __m256i r = _mm256_load_si256(reinterpret_cast<const __m256i*>(bias + i));
        for (int k = 0; k < nrows; ++k)
            r = _mm256_add_epi16(r, _mm256_load_si256(reinterpret_cast<const __m256i*>(rows[k] + i)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), r);
    }
#else
    std::memcpy(dst, bias, sizeof(int16_t) * H);
    for (int k = 0; k < nrows; ++k) {
        const int16_t* w = rows[k];
        for (int i = 0; i < H; ++i) dst[i] = int16_t(dst[i] + w[i]);
    }
#endif
}

inline int32_t dotDispatch(const Network& n, const int16_t* acc, const int16_t* w) {
    if (n.pairwise) {
        switch (n.hidden) {
            case 512:  return pairwiseDotImpl<512>(acc, w, 512);
            case 768:  return pairwiseDotImpl<768>(acc, w, 768);
            case 1024: return pairwiseDotImpl<1024>(acc, w, 1024);
            case 1536: return pairwiseDotImpl<1536>(acc, w, 1536);
            default:   return pairwiseDotImpl<0>(acc, w, n.hidden);
        }
    }
    switch (n.hidden) {
        case 512:  return screluDotImpl<512>(acc, w, 512);
        case 768:  return screluDotImpl<768>(acc, w, 768);
        case 1024: return screluDotImpl<1024>(acc, w, 1024);
        case 1536: return screluDotImpl<1536>(acc, w, 1536);
        default:   return screluDotImpl<0>(acc, w, n.hidden);
    }
}

inline void subAddDispatch(int H, int16_t* dst, const int16_t* src, const int16_t* sub0, const int16_t* add0) {
    switch (H) {
        case 512:  vecSubAddImpl<512>(dst, src, sub0, add0, 512); break;
        case 768:  vecSubAddImpl<768>(dst, src, sub0, add0, 768); break;
        case 1024: vecSubAddImpl<1024>(dst, src, sub0, add0, 1024); break;
        case 1536: vecSubAddImpl<1536>(dst, src, sub0, add0, 1536); break;
        default:   vecSubAddImpl<0>(dst, src, sub0, add0, H); break;
    }
}

inline void subSubAddDispatch(int H, int16_t* dst, const int16_t* src,
                              const int16_t* sub0, const int16_t* sub1, const int16_t* add0) {
    switch (H) {
        case 512:  vecSubSubAddImpl<512>(dst, src, sub0, sub1, add0, 512); break;
        case 768:  vecSubSubAddImpl<768>(dst, src, sub0, sub1, add0, 768); break;
        case 1024: vecSubSubAddImpl<1024>(dst, src, sub0, sub1, add0, 1024); break;
        case 1536: vecSubSubAddImpl<1536>(dst, src, sub0, sub1, add0, 1536); break;
        default:   vecSubSubAddImpl<0>(dst, src, sub0, sub1, add0, H); break;
    }
}

inline void addDispatch(int H, int16_t* dst, const int16_t* w) {
    switch (H) {
        case 512:  vecAddImpl<512>(dst, w, 512); break;
        case 768:  vecAddImpl<768>(dst, w, 768); break;
        case 1024: vecAddImpl<1024>(dst, w, 1024); break;
        case 1536: vecAddImpl<1536>(dst, w, 1536); break;
        default:   vecAddImpl<0>(dst, w, H); break;
    }
}

inline void subDispatch(int H, int16_t* dst, const int16_t* w) {
    switch (H) {
        case 512:  vecSubImpl<512>(dst, w, 512); break;
        case 768:  vecSubImpl<768>(dst, w, 768); break;
        case 1024: vecSubImpl<1024>(dst, w, 1024); break;
        case 1536: vecSubImpl<1536>(dst, w, 1536); break;
        default:   vecSubImpl<0>(dst, w, H); break;
    }
}

inline void applyDeltaRowsDispatch(int H, int16_t* acc, const int16_t* const* addRows, int nAdd,
                                   const int16_t* const* remRows, int nRem) {
    switch (H) {
        case 512:  applyDeltaRowsImpl<512>(acc, addRows, nAdd, remRows, nRem, 512); break;
        case 768:  applyDeltaRowsImpl<768>(acc, addRows, nAdd, remRows, nRem, 768); break;
        case 1024: applyDeltaRowsImpl<1024>(acc, addRows, nAdd, remRows, nRem, 1024); break;
        case 1536: applyDeltaRowsImpl<1536>(acc, addRows, nAdd, remRows, nRem, 1536); break;
        default:   applyDeltaRowsImpl<0>(acc, addRows, nAdd, remRows, nRem, H); break;
    }
}

inline void refreshRowsDispatch(int H, int16_t* dst, const int16_t* bias,
                                const int16_t* const* rows, int nrows) {
    switch (H) {
        case 512:  refreshFromScratchImpl<512>(dst, bias, rows, nrows, 512); break;
        case 768:  refreshFromScratchImpl<768>(dst, bias, rows, nrows, 768); break;
        case 1024: refreshFromScratchImpl<1024>(dst, bias, rows, nrows, 1024); break;
        case 1536: refreshFromScratchImpl<1536>(dst, bias, rows, nrows, 1536); break;
        default:   refreshFromScratchImpl<0>(dst, bias, rows, nrows, H); break;
    }
}

#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
// Accumulate both perspectives before the horizontal reduction. Separate sums
// keep the non-saturating VNNI dot products independent across loop iterations.
template<bool Pairwise>
inline int32_t dot1024(const int16_t* us, const int16_t* them, const int16_t* weights) {
    constexpr int width = Pairwise ? 512 : 1024;
    const auto clipped = [](const int16_t* p) {
        return _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(p), _mm512_setzero_si512()),
                                _mm512_set1_epi16(QA));
    };
    const auto accumulate = [&](const int16_t* a, const int16_t* w, __m512i sum) {
        const __m512i x = clipped(a);
        const __m512i y = Pairwise ? clipped(a + 512) : x;
        return _mm512_dpwssd_epi32(sum, _mm512_mullo_epi16(x, _mm512_load_si512(w)), y);
    };
    __m512i s0 = _mm512_setzero_si512(), s1 = s0, s2 = s0, s3 = s0;
    for (int i = 0; i < width; i += 64) {
        s0 = accumulate(us + i, weights + i, s0);
        s1 = accumulate(us + i + 32, weights + i + 32, s1);
        s2 = accumulate(them + i, weights + width + i, s2);
        s3 = accumulate(them + i + 32, weights + width + i + 32, s3);
    }
    const __m512i sum = _mm512_add_epi32(_mm512_add_epi32(s0, s1), _mm512_add_epi32(s2, s3));
    return hsum256_epi32(_mm256_add_epi32(_mm512_maskz_extracti64x4_epi64(15, sum, 0),
                                          _mm512_maskz_extracti64x4_epi64(15, sum, 1)));
}
#endif

int output(const Network& n, const int16_t* accUs, const int16_t* accThem, const Position& pos, AttackCache* cache = nullptr) {
    int bucket = (popcount(pos.pieces()) - 2) / 4;               // 2..32 pieces -> 0..7
    bucket = bucket < 0 ? 0 : (bucket >= n.outBuckets ? n.outBuckets - 1 : bucket);
    const int half = n.pairwise ? (n.hidden / 2) : n.hidden;
    const int16_t* w = n.outWeights.data() + size_t(bucket) * 2 * size_t(half);

    int32_t sum;
#if defined(__AVX512BW__) && defined(__AVX512VNNI__)
    if (n.hidden == 1024)
        sum = n.pairwise ? dot1024<true>(accUs, accThem, w) : dot1024<false>(accUs, accThem, w);
    else
#endif
        sum = dotDispatch(n, accUs, w) + dotDispatch(n, accThem, w + half);
    sum /= QA;                                                   // remove one factor QA
    sum += n.outBias.data()[bucket];
    if (n.head) {
        const int delta = n.head->deep ? n.head->score<true>(accUs, accThem, pos, bucket, cache)
                                       : n.head->score<false>(accUs, accThem, pos, bucket, cache);
        return int((int64_t(sum) + delta) * SCALE / (QA * QB));
    }
    return sum * SCALE / (QA * QB);                              // to centipawns
}

void refreshPerspectiveScratch(const Network& n, int16_t* dst, const Position& pos, int persp) {
    const Color c = Color(persp);
    int bucketBase, flip;
    featureParams(n, c, pos.kingSquare(c), bucketBase, flip);
    const int16_t* rows[32];
    int nrows = 0;
    const int16_t* ftw = n.ftWeights.data();
    const size_t H = size_t(n.hidden);
    Bitboard b = pos.pieces();
    while (b) {
        const Square s = pop_lsb(b);
        rows[nrows++] = ftw + size_t(featIdxFast(bucketBase, flip, c, pos.pieceOn(s), s)) * H;
    }
    refreshRowsDispatch(n.hidden, dst, n.ftBias.data(), rows, nrows);
}

}  // namespace

// ---------------------------------------------------------------------
// Loading (supports AEGISNN1 through AEGISNN3 in the same binary)
// ---------------------------------------------------------------------
static bool readNetwork(std::istream& in, const std::string& path, std::string& message) {
    char rawHeader[32];
    in.read(rawHeader, sizeof(rawHeader));
    if (!in) { message = "cannot read header from " + path; return false; }

    auto fresh = std::make_unique<Network>();
    if (std::memcmp(rawHeader, "AEGISNN1", 8) == 0) {
        HeaderV1 h;
        std::memcpy(&h, rawHeader, sizeof(h));
        if (h.hidden == 0 || (h.hidden % 16) != 0 || h.hidden > 4096) {
            message = "unsupported hidden size " + std::to_string(h.hidden);
            return false;
        }
        if (h.inputs != BASE_INPUTS || h.buckets != OUTPUT_BUCKETS || h.qa != QA || h.qb != QB || h.scale != SCALE) {
            message = "network layout/quantisation does not match AEGISNN1";
            return false;
        }
        fresh->version = 1;
        fresh->hidden = int(h.hidden);
        fresh->inputs = int(h.inputs);
        fresh->kingBuckets = 1;
        fresh->outBuckets = int(h.buckets);
        fresh->mirrorKing = false;
        fresh->pairwise = false;
    } else if (std::memcmp(rawHeader, "AEGISNN2", 8) == 0 || std::memcmp(rawHeader, "AEGISNN3", 8) == 0) {
        const bool v3 = rawHeader[7] == '3';
        HeaderV2 h;
        std::memcpy(&h, rawHeader, sizeof(h));
        const bool pairwise = (h.flags & FLAG_PAIRWISE) != 0;
        const bool mirror = (h.flags & FLAG_MIRROR) != 0;
        const uint16_t knownFlags = FLAG_PAIRWISE | FLAG_MIRROR | FLAG_THREATS | FLAG_DEEP;
        if ((h.flags & ~knownFlags) || v3 != bool(h.flags & (FLAG_THREATS | FLAG_DEEP))) {
            message = "unsupported NNUE flags " + std::to_string(h.flags);
            return false;
        }
        if (h.hidden == 0 || (h.hidden % (pairwise ? 32 : 16)) != 0 || h.hidden > 4096) {
            message = "unsupported AEGISNN2 hidden size " + std::to_string(h.hidden);
            return false;
        }
        if (h.kingBuckets != 1 && h.kingBuckets != KING_BUCKETS_V2) {
            message = "unsupported AEGISNN2 kingBuckets " + std::to_string(h.kingBuckets);
            return false;
        }
        if (h.inputs != uint32_t(BASE_INPUTS) * h.kingBuckets || h.buckets != OUTPUT_BUCKETS ||
            h.qa != QA || h.qb != QB || h.scale != SCALE) {
            message = "network layout/quantisation does not match AEGISNN2";
            return false;
        }
        fresh->version = v3 ? 3 : 2;
        if (v3) {
            fresh->head = std::make_unique<Residual>();
            fresh->head->threats = h.flags & FLAG_THREATS;
            fresh->head->deep = h.flags & FLAG_DEEP;
        }
        fresh->hidden = int(h.hidden);
        fresh->inputs = int(h.inputs);
        fresh->kingBuckets = int(h.kingBuckets);
        fresh->outBuckets = int(h.buckets);
        fresh->mirrorKing = mirror;
        fresh->pairwise = pairwise;
    } else {
        message = path + " is not an Aegis network file (expected AEGISNN1, AEGISNN2 or AEGISNN3)";
        return false;
    }

    const size_t H = size_t(fresh->hidden);
    const size_t outIn = fresh->pairwise ? H : (2 * H);
    fresh->ftWeights.allocate(size_t(fresh->inputs) * H);
    fresh->ftBias.allocate(H);
    fresh->outWeights.allocate(size_t(fresh->outBuckets) * outIn);
    fresh->outBias.allocate(size_t(fresh->outBuckets));

    in.read(reinterpret_cast<char*>(fresh->ftWeights.data()), std::streamsize(fresh->ftWeights.bytes()));
    in.read(reinterpret_cast<char*>(fresh->ftBias.data()), std::streamsize(fresh->ftBias.bytes()));
    in.read(reinterpret_cast<char*>(fresh->outWeights.data()), std::streamsize(fresh->outWeights.bytes()));
    in.read(reinterpret_cast<char*>(fresh->outBias.data()), std::streamsize(fresh->outBias.bytes()));
    if (!in) { message = "network file is truncated"; return false; }
    if (fresh->head && !fresh->head->read(in)) {
        message = "invalid or truncated AEGISNN3 residual weights";
        return false;
    }
    if (in.peek() != std::ifstream::traits_type::eof()) { message = "network file has extra data (wrong size)"; return false; }

    fresh->epoch = g_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
    const int ver = fresh->version;
    const int hid = fresh->hidden;
    const int kb = fresh->kingBuckets;
    const bool pw = fresh->pairwise;
    const bool mr = fresh->mirrorKing;
    net = std::move(fresh);

    if (ver == 1) {
        message = "loaded " + path + " (hidden " + std::to_string(hid) + ")";
    } else {
        message = "loaded " + path + " (AEGISNN" + std::to_string(ver) + ", hidden " + std::to_string(hid) +
                  ", kb " + std::to_string(kb) + (mr ? " mirrored" : "") +
                  (pw ? ", pairwise" : ", screlu") +
                  (net->head && net->head->threats ? ", threats" : "") +
                  (net->head && net->head->deep ? ", deep" : "") + ")";
    }
    return true;
}

bool loadNetwork(const std::string& path, std::string& message) {
#ifdef AEGIS_RUN4
    if (path == "embedded") {
#ifdef AEGIS_DISTILL_130M
        constexpr const char* label = "embedded Aegis Distill 130M";
        static constexpr unsigned char weights[] = {
#embed "nn_best_distill.bin"
        };
#elif defined(AEGIS_V3_E4)
        constexpr const char* label = "embedded V3 epoch 4";
        static constexpr unsigned char weights[] = {
#embed "nn_best_v3.bin"
        };
#else
        constexpr const char* label = "embedded Run 4";
        static constexpr unsigned char weights[] = {
#embed "nn_run4.bin"
        };
#endif
        std::istringstream input(std::string(reinterpret_cast<const char*>(weights), sizeof(weights)));
        return readNetwork(input, label, message);
    }
#endif
    std::ifstream in(path, std::ios::binary);
    if (!in) { message = "cannot open " + path; return false; }
    return readNetwork(in, path, message);
}

bool     isLoaded()      { return net != nullptr; }
void     unload()        { net.reset(); g_epoch.fetch_add(1, std::memory_order_relaxed); }
int      loadedVersion() { return net ? net->version : 0; }
int      loadedHidden()  { return net ? net->hidden : 0; }
uint64_t networkEpoch()  { return net ? net->epoch : 0; }

// ---------------------------------------------------------------------
// Evaluation & AccumulatorStack
// ---------------------------------------------------------------------
int evaluateScratch(const Position& pos) {
    if (!net) return 0;
    const Network& n = *net;
    std::vector<uint8_t> raw;
    int16_t* buf = align64Buf(raw, size_t(2) * size_t(n.hidden));
    int16_t* a0 = buf;
    int16_t* a1 = buf + n.hidden;
    refreshPerspectiveScratch(n, a0, pos, 0);
    refreshPerspectiveScratch(n, a1, pos, 1);
    const Color us = pos.sideToMove();
    return output(n, us == WHITE ? a0 : a1, us == WHITE ? a1 : a0, pos);
}

void AccumulatorStack::syncNet() {
    if (!net) {
        cachedEpoch = 0;
        cachedHidden = 0;
        return;
    }
    if (cachedEpoch == net->epoch && cachedHidden == net->hidden) return;
    cachedEpoch = net->epoch;
    cachedHidden = net->hidden;
    accBase = align64Buf(accStorage, size_t(SIZE) * 2 * size_t(cachedHidden));
    finnyBase = align64Buf(finnyStorage, size_t(2) * MAX_FINNY_SLOTS * size_t(cachedHidden));
    for (int p = 0; p < 2; ++p)
        for (int s = 0; s < MAX_FINNY_SLOTS; ++s)
            finny[p][s] = FinnyMeta{};
    for (int i = 0; i < SIZE; ++i) computed[i][0] = computed[i][1] = false;
}

void AccumulatorStack::refreshFinny(int16_t* dst, const Position& pos, int persp, Square ksq) {
    const Network& n = *net;
    const Color c = Color(persp);
    const int slot = slotOf(n, c, ksq);
    FinnyMeta& fm = finny[persp][slot];
    int16_t* cached = finnyPtr(persp, slot);

    if (!fm.initialized) {
        std::memcpy(cached, n.ftBias.data(), size_t(n.hidden) * sizeof(int16_t));
        fm.byColor[WHITE] = fm.byColor[BLACK] = 0;
        for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) fm.byType[pt] = 0;
        fm.initialized = true;
    }

    int bucketBase, flip;
    featureParams(n, c, ksq, bucketBase, flip);
    const int16_t* ftw = n.ftWeights.data();
    const size_t H = size_t(n.hidden);

    const int16_t* addRows[32];
    const int16_t* remRows[32];
    int nAdd = 0, nRem = 0;

    for (int col = 0; col < COLOR_NB; ++col) {
        const Color pcColor = Color(col);
        for (int pt = PAWN; pt <= KING; ++pt) {
            const PieceType pieceType = PieceType(pt);
            const Piece pc = make_piece(pcColor, pieceType);
            const Bitboard curr = pos.pieces(pcColor, pieceType);
            const Bitboard prev = fm.byColor[col] & fm.byType[pt];
            Bitboard added = curr & ~prev;
            Bitboard removed = prev & ~curr;
            while (added) {
                const Square sq = pop_lsb(added);
                addRows[nAdd++] = ftw + size_t(featIdxFast(bucketBase, flip, c, pc, sq)) * H;
            }
            while (removed) {
                const Square sq = pop_lsb(removed);
                remRows[nRem++] = ftw + size_t(featIdxFast(bucketBase, flip, c, pc, sq)) * H;
            }
        }
    }

#if defined(__AVX512BW__)
    // Update the bucket and the stack directly from the same registers.
    if (H == 1024 && (nAdd || nRem)) {
        for (int i = 0; i < 1024; i += 256) {
            __m512i block[8];
            for (int j = 0; j < 8; ++j)
                block[j] = _mm512_load_si512(cached + i + j * 32);
            for (int k = 0; k < nRem; ++k)
                for (int j = 0; j < 8; ++j)
                    block[j] = _mm512_sub_epi16(block[j], _mm512_load_si512(remRows[k] + i + j * 32));
            for (int k = 0; k < nAdd; ++k)
                for (int j = 0; j < 8; ++j)
                    block[j] = _mm512_add_epi16(block[j], _mm512_load_si512(addRows[k] + i + j * 32));
            for (int j = 0; j < 8; ++j) {
                _mm512_store_si512(cached + i + j * 32, block[j]);
                _mm512_store_si512(dst + i + j * 32, block[j]);
            }
        }
    } else
#endif
    {
        if (nAdd || nRem)
            applyDeltaRowsDispatch(n.hidden, cached, addRows, nAdd, remRows, nRem);
        std::memcpy(dst, cached, H * sizeof(int16_t));
    }

    fm.byColor[WHITE] = pos.pieces(WHITE);
    fm.byColor[BLACK] = pos.pieces(BLACK);
    for (int pt = 0; pt < PIECE_TYPE_NB; ++pt) fm.byType[pt] = pos.pieces(PieceType(pt));
}

void AccumulatorStack::reset(const Position& root) {
    top = 0;
    syncNet();
    if (net) {
        refreshFinny(accPtr(0, 0), root, 0, root.kingSquare(WHITE));
        refreshFinny(accPtr(0, 1), root, 1, root.kingSquare(BLACK));
    }
    computed[0][0] = computed[0][1] = true;
}

void AccumulatorStack::push(const DirtyPiece& changes) {
    ++top;
    dirty[top] = changes;
    computed[top][0] = computed[top][1] = false;
}

void AccumulatorStack::ensure(int persp, const Position& pos) {
    if (computed[top][persp]) return;
    const Network& n = *net;
    const Color c = Color(persp);
    const Square ksq = pos.kingSquare(c);
    const bool hasKingSlots = (n.kingBuckets > 1 || n.mirrorKing);

    int a = top;
    bool needRefresh = false;
    if (hasKingSlots) {
        const Piece ourKing = make_piece(c, KING);
        while (!computed[a][persp]) {
            const DirtyPiece& d = dirty[a];
            for (int k = 0; k < d.n; ++k) {
                if (Piece(d.pc[k]) == ourKing && d.from[k] >= 0 && d.to[k] >= 0) {
                    if (slotOf(n, c, Square(d.from[k])) != slotOf(n, c, Square(d.to[k]))) {
                        needRefresh = true;
                        break;
                    }
                }
            }
            if (needRefresh) break;
            --a;
        }
    } else {
        while (!computed[a][persp]) --a;
    }

    if (needRefresh) {
        refreshFinny(accPtr(top, persp), pos, persp, ksq);
        computed[top][persp] = true;
        return;
    }

    int bucketBase, flip;
    featureParams(n, c, ksq, bucketBase, flip);
    const int16_t* ftw = n.ftWeights.data();
    const int H = n.hidden;
    const size_t Hs = size_t(H);

    for (int i = a + 1; i <= top; ++i) {
        const int16_t* src = accPtr(i - 1, persp);
        int16_t* dst = accPtr(i, persp);
        const DirtyPiece& d = dirty[i];
        if (d.n == 1 && d.from[0] >= 0 && d.to[0] >= 0) {
            const Piece pc = Piece(d.pc[0]);
            subAddDispatch(H, dst, src,
                           ftw + size_t(featIdxFast(bucketBase, flip, c, pc, Square(d.from[0]))) * Hs,
                           ftw + size_t(featIdxFast(bucketBase, flip, c, pc, Square(d.to[0]))) * Hs);
        } else if (d.n == 2 && d.from[0] >= 0 && d.to[0] < 0 && d.from[1] >= 0 && d.to[1] >= 0) {
            const Piece cap = Piece(d.pc[0]);
            const Piece mv = Piece(d.pc[1]);
            subSubAddDispatch(H, dst, src,
                              ftw + size_t(featIdxFast(bucketBase, flip, c, cap, Square(d.from[0]))) * Hs,
                              ftw + size_t(featIdxFast(bucketBase, flip, c, mv, Square(d.from[1]))) * Hs,
                              ftw + size_t(featIdxFast(bucketBase, flip, c, mv, Square(d.to[1]))) * Hs);
        } else {
            std::memcpy(dst, src, Hs * sizeof(int16_t));
            for (int k = 0; k < d.n; ++k) {
                const Piece pc = Piece(d.pc[k]);
                if (d.from[k] >= 0) subDispatch(H, dst, ftw + size_t(featIdxFast(bucketBase, flip, c, pc, Square(d.from[k]))) * Hs);
                if (d.to[k] >= 0)   addDispatch(H, dst, ftw + size_t(featIdxFast(bucketBase, flip, c, pc, Square(d.to[k]))) * Hs);
            }
        }
        computed[i][persp] = true;
    }
}

int AccumulatorStack::evaluate(const Position& pos) {
    ensure(0, pos);
    ensure(1, pos);
    const Color us = pos.sideToMove();
    const int16_t* a0 = accPtr(top, 0);
    const int16_t* a1 = accPtr(top, 1);
#ifdef AEGIS_ATTACK_CACHE
    return output(*net, us == WHITE ? a0 : a1, us == WHITE ? a1 : a0, pos, &attackCache);
#else
    return output(*net, us == WHITE ? a0 : a1, us == WHITE ? a1 : a0, pos);
#endif
}

}  // namespace NNUE
