// =====================================================================
// nnue.h - NNUE ("Efficiently Updatable Neural Network") evaluation.
//
// ARCHITECTURE  (must match nnue/train.py exactly)
//
//   inputs : 768 = 2 colours x 6 piece types x 64 squares, seen from ONE side's point of view.
//            "own pieces" use the first 384 inputs, "enemy pieces" the next 384, and for the
//            black perspective the board is flipped vertically (sq ^ 56).
//   layer 1: each perspective has an accumulator of HIDDEN int16 values:
//                acc = bias + sum of the weight rows of every piece on the board.
//            A move only changes 2-3 pieces, so the accumulator is UPDATED (add/subtract a few
//            rows) instead of recomputed. That is the "efficiently updatable" part.
//   activation: SCReLU = clamp(x, 0, 1)^2
//   output : concat(acc of side-to-move, acc of the other side)  ->  1 value, using one of
//            8 weight sets chosen by the number of pieces on the board ("output buckets").
//
// QUANTISATION: weights are stored as integers (QA = 255 for layer 1, QB = 64 for the output
// layer); the final value is scaled by SCALE (400) to centipawns.
// =====================================================================
#pragma once
#include <cstdint>
#include <string>
#include "position.h"

#ifndef NNUE_HIDDEN
#define NNUE_HIDDEN 512          // size of the accumulator; rebuild with `make HIDDEN=1024` etc.
#endif

namespace NNUE {

constexpr int INPUTS         = 768;
constexpr int HIDDEN         = NNUE_HIDDEN;
constexpr int OUTPUT_BUCKETS = 8;
constexpr int QA             = 255;
constexpr int QB             = 64;
constexpr int SCALE          = 400;
static_assert(HIDDEN % 16 == 0, "HIDDEN must be a multiple of 16 (SIMD width)");

// Load a network file written by nnue/train.py. On failure returns false and explains why.
bool loadNetwork(const std::string& path, std::string& message);
bool isLoaded();
void unload();                      // go back to the classical evaluation

// Index of the input for `piece` standing on `sq`, as seen from perspective `persp`.
inline int featureIndex(Color persp, Piece pc, Square sq) {
    return (color_of(pc) == persp ? 0 : 384) + (type_of(pc) - 1) * 64 + (persp == WHITE ? int(sq) : int(sq) ^ 56);
}

// Both perspectives' accumulators for one position.
struct Accumulator {
    alignas(64) int16_t v[2][HIDDEN];
};

// Evaluate a position from scratch (slow; for tools and the UCI "eval" command). Centipawns,
// from the point of view of the side to move.
int evaluateScratch(const Position& pos);

// A stack of accumulators that follows the search: push() after every move, pop() after undoing it.
// Accumulators are updated lazily: only when evaluate() is called do we bring the top entry up to
// date (from the nearest up-to-date ancestor), so nodes that never evaluate cost nothing.
class AccumulatorStack {
public:
    void reset(const Position& root);                 // compute the root accumulators from scratch
    void push(const DirtyPiece& changes);             // a move was made
    void pop() { --top; }                             // the move was undone
    int  evaluate(const Position& pos);               // centipawns, side to move's point of view

private:
    static constexpr int SIZE = MAX_PLY + 8;
    void ensure(int persp);

    Accumulator acc[SIZE];
    bool        computed[SIZE][2];
    DirtyPiece  dirty[SIZE];
    int         top = 0;
};

}  // namespace NNUE
