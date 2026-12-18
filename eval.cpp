// =====================================================================
// eval.cpp - PLACEHOLDER evaluation: material + piece-square tables (PST),
// with the king's table blended between middlegame and endgame.
// It only exists so search can be built and tested; NNUE replaces it.
// =====================================================================
#include "eval.h"
#include <algorithm>

namespace {

// Tables are written from White's point of view with rank 8 on the FIRST row
// (the way a diagram looks). Our squares count A1 = 0, so for White the table
// index is (s ^ 56) (flip the rank), and for Black it is simply s (the mirror).
const int PST_PAWN[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0};
const int PST_KNIGHT[64] = {
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50};
const int PST_BISHOP[64] = {
   -20,-10,-10,-10,-10,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5, 10, 10,  5,  0,-10,
   -10,  5,  5, 10, 10,  5,  5,-10,
   -10,  0, 10, 10, 10, 10,  0,-10,
   -10, 10, 10, 10, 10, 10, 10,-10,
   -10,  5,  0,  0,  0,  0,  5,-10,
   -20,-10,-10,-10,-10,-10,-10,-20};
const int PST_ROOK[64] = {
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10, 10, 10, 10, 10,  5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
    -5,  0,  0,  0,  0,  0,  0, -5,
     0,  0,  0,  5,  5,  0,  0,  0};
const int PST_QUEEN[64] = {
   -20,-10,-10, -5, -5,-10,-10,-20,
   -10,  0,  0,  0,  0,  0,  0,-10,
   -10,  0,  5,  5,  5,  5,  0,-10,
    -5,  0,  5,  5,  5,  5,  0, -5,
     0,  0,  5,  5,  5,  5,  0, -5,
   -10,  5,  5,  5,  5,  5,  0,-10,
   -10,  0,  5,  0,  0,  0,  0,-10,
   -20,-10,-10, -5, -5,-10,-10,-20};
const int PST_KING_MG[64] = {
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -30,-40,-40,-50,-50,-40,-40,-30,
   -20,-30,-30,-40,-40,-30,-30,-20,
   -10,-20,-20,-20,-20,-20,-20,-10,
    20, 20,  0,  0,  0,  0, 20, 20,
    20, 30, 10,  0,  0, 10, 30, 20};
const int PST_KING_EG[64] = {
   -50,-40,-30,-20,-20,-30,-40,-50,
   -30,-20,-10,  0,  0,-10,-20,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 30, 40, 40, 30,-10,-30,
   -30,-10, 20, 30, 30, 20,-10,-30,
   -30,-30,  0,  0,  0,  0,-30,-30,
   -50,-30,-30,-30,-30,-30,-30,-50};

const int* const PST[PIECE_TYPE_NB] = {
    nullptr, PST_PAWN, PST_KNIGHT, PST_BISHOP, PST_ROOK, PST_QUEEN, PST_KING_MG, nullptr};

// How much each piece type contributes to the "game phase" (24 = full middlegame).
const int PHASE_WEIGHT[PIECE_TYPE_NB] = {0, 0, 1, 1, 2, 4, 0, 0};
constexpr int TEMPO = 10;  // small bonus for having the move

}  // namespace

int evaluate(const Position& pos) {
    int mg[COLOR_NB] = {0, 0};   // middlegame score per color
    int eg[COLOR_NB] = {0, 0};   // endgame score per color
    int phase = 0;

    for (int c = 0; c < COLOR_NB; ++c) {
        for (int pt = PAWN; pt <= KING; ++pt) {
            Bitboard bb = pos.pieces(Color(c), PieceType(pt));
            while (bb) {
                Square s = pop_lsb(bb);
                int idx = (c == WHITE) ? (s ^ 56) : s;
                int v = PieceValue[pt];
                mg[c] += v + PST[pt][idx];
                // Only the king's table differs between middlegame and endgame.
                eg[c] += v + (pt == KING ? PST_KING_EG[idx] : PST[pt][idx]);
                phase += PHASE_WEIGHT[pt];
            }
        }
    }
    phase = std::min(phase, 24);

    const Color us = pos.sideToMove(), them = ~us;
    const int mgScore = mg[us] - mg[them];
    const int egScore = eg[us] - eg[them];
    // Linear blend: phase 24 = pure middlegame, phase 0 = pure endgame.
    return (mgScore * phase + egScore * (24 - phase)) / 24 + TEMPO;
}

bool insufficientMaterial(const Position& pos) {
    if (pos.pieces(PAWN) | pos.pieces(ROOK) | pos.pieces(QUEEN)) return false;
    // Only kings and minor pieces remain: drawn unless each side could build a mate,
    // which needs at least 2 minors in total. (K+B vs K+B and similar edge cases are
    // treated as non-drawn on purpose, they are rare and not always drawn.)
    return popcount(pos.pieces(KNIGHT) | pos.pieces(BISHOP)) <= 1;
}
