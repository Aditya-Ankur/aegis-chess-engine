// =====================================================================
// nnue.cpp
// =====================================================================
#include "nnue.h"
#include <cstring>
#include <fstream>
#include <memory>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace NNUE {
namespace {

// The network parameters, exactly as stored in the file (little endian).
struct Network {
    alignas(64) int16_t ftWeights[INPUTS * HIDDEN];            // [input][hidden]
    alignas(64) int16_t ftBias[HIDDEN];
    alignas(64) int16_t outWeights[OUTPUT_BUCKETS * 2 * HIDDEN];   // [bucket][ 2*hidden ]
    int32_t             outBias[OUTPUT_BUCKETS];
};

#pragma pack(push, 1)
struct Header {            // 32 bytes at the start of the file
    char     magic[8];     // "AEGISNN1"
    uint32_t hidden;
    uint32_t inputs;
    uint32_t buckets;
    uint16_t qa;
    uint16_t qb;
    int32_t  scale;
    uint32_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(Header) == 32, "header must be 32 bytes");

std::unique_ptr<Network> net;

// Sum over i of  screlu(acc[i]) * w[i]  in integers.
//   acc[i] is clamped to [0, QA], then v*w (fits in int16 because |w| <= 127) is multiplied by v again.
// The AVX2 and scalar versions compute the same integer.
inline int32_t screluDot(const int16_t* acc, const int16_t* w) {
#if defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(QA);
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < HIDDEN; i += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
        v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);                       // clamp(v, 0, QA)
        const __m256i ww = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        const __m256i vw = _mm256_mullo_epi16(v, ww);                              // v * w   (16-bit)
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(vw, v));                     // (v*w)*v, pairs added into 32-bit lanes
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
#else
    int32_t sum = 0;
    for (int i = 0; i < HIDDEN; ++i) {
        const int v = acc[i] < 0 ? 0 : (acc[i] > QA ? QA : acc[i]);
        const int vw = int(int16_t(v * w[i]));
        sum += vw * v;
    }
    return sum;
#endif
}

// Turn a pair of accumulators into a centipawn score for the side to move.
int output(const Accumulator& a, const Position& pos) {
    const Color us = pos.sideToMove();
    int bucket = (popcount(pos.pieces()) - 2) / 4;               // 2..32 pieces -> 0..7
    bucket = bucket < 0 ? 0 : (bucket >= OUTPUT_BUCKETS ? OUTPUT_BUCKETS - 1 : bucket);
    const int16_t* w = net->outWeights + bucket * 2 * HIDDEN;

    int32_t sum = screluDot(a.v[us], w) + screluDot(a.v[~us], w + HIDDEN);
    sum /= QA;                                                   // remove one factor QA (from the squared activation)
    sum += net->outBias[bucket];
    return sum * SCALE / (QA * QB);                              // to centipawns
}

}  // namespace

// ---------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------
bool loadNetwork(const std::string& path, std::string& message) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { message = "cannot open " + path; return false; }

    Header h;
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || std::memcmp(h.magic, "AEGISNN1", 8) != 0) { message = path + " is not an Aegis network file"; return false; }
    if (h.hidden != HIDDEN) {
        message = "network has hidden size " + std::to_string(h.hidden) + " but this engine was built with " +
                  std::to_string(HIDDEN) + " (rebuild with: make clean && make HIDDEN=" + std::to_string(h.hidden) + ")";
        return false;
    }
    if (h.inputs != INPUTS || h.buckets != OUTPUT_BUCKETS || h.qa != QA || h.qb != QB || h.scale != SCALE) {
        message = "network layout/quantisation does not match this engine";
        return false;
    }

    auto fresh = std::make_unique<Network>();
    in.read(reinterpret_cast<char*>(fresh->ftWeights), sizeof(fresh->ftWeights));
    in.read(reinterpret_cast<char*>(fresh->ftBias), sizeof(fresh->ftBias));
    in.read(reinterpret_cast<char*>(fresh->outWeights), sizeof(fresh->outWeights));
    in.read(reinterpret_cast<char*>(fresh->outBias), sizeof(fresh->outBias));
    if (!in) { message = "network file is truncated"; return false; }
    if (in.peek() != std::ifstream::traits_type::eof()) { message = "network file has extra data (wrong size)"; return false; }

    net = std::move(fresh);
    message = "loaded " + path + " (hidden " + std::to_string(HIDDEN) + ")";
    return true;
}

bool isLoaded() { return net != nullptr; }
void unload() { net.reset(); }

// ---------------------------------------------------------------------
// Accumulator maintenance
// ---------------------------------------------------------------------
namespace {

void refresh(Accumulator& a, const Position& pos) {
    for (int c = 0; c < 2; ++c) {
        int16_t* v = a.v[c];
        std::memcpy(v, net->ftBias, sizeof(int16_t) * HIDDEN);
        Bitboard b = pos.pieces();
        while (b) {
            const Square s = pop_lsb(b);
            const int16_t* w = &net->ftWeights[featureIndex(Color(c), pos.pieceOn(s), s) * HIDDEN];
            for (int i = 0; i < HIDDEN; ++i) v[i] = int16_t(v[i] + w[i]);
        }
    }
}

}  // namespace

int evaluateScratch(const Position& pos) {
    if (!net) return 0;
    Accumulator a;
    refresh(a, pos);
    return output(a, pos);
}

void AccumulatorStack::reset(const Position& root) {
    top = 0;
    if (net) refresh(acc[0], root);          // (without a net the stack is never evaluated)
    computed[0][0] = computed[0][1] = true;
}

void AccumulatorStack::push(const DirtyPiece& changes) {
    ++top;
    dirty[top] = changes;
    computed[top][0] = computed[top][1] = false;     // not updated until someone asks for it
}

// Bring the top entry's accumulator for `persp` up to date: find the nearest ancestor that is
// already computed (the root always is) and apply the recorded piece changes forward from there.
void AccumulatorStack::ensure(int persp) {
    if (computed[top][persp]) return;
    int a = top;
    while (!computed[a][persp]) --a;
    for (int i = a + 1; i <= top; ++i) {
        int16_t* dst = acc[i].v[persp];
        std::memcpy(dst, acc[i - 1].v[persp], sizeof(int16_t) * HIDDEN);
        const DirtyPiece& d = dirty[i];
        for (int k = 0; k < d.n; ++k) {
            const Piece pc = Piece(d.pc[k]);
            if (d.from[k] >= 0) {                    // the piece left this square: subtract its row
                const int16_t* w = &net->ftWeights[featureIndex(Color(persp), pc, Square(d.from[k])) * HIDDEN];
                for (int j = 0; j < HIDDEN; ++j) dst[j] = int16_t(dst[j] - w[j]);
            }
            if (d.to[k] >= 0) {                      // the piece arrived on this square: add its row
                const int16_t* w = &net->ftWeights[featureIndex(Color(persp), pc, Square(d.to[k])) * HIDDEN];
                for (int j = 0; j < HIDDEN; ++j) dst[j] = int16_t(dst[j] + w[j]);
            }
        }
        computed[i][persp] = true;
    }
}

int AccumulatorStack::evaluate(const Position& pos) {
    ensure(0);
    ensure(1);
    return output(acc[top], pos);
}

}  // namespace NNUE
