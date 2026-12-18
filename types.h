// =====================================================================
// types.h  -  Basic vocabulary of the engine: colors, pieces, squares,
//             moves. Everything else is built on these.
// =====================================================================
#pragma once
#include <cstdint>
#include <string>

// A Bitboard is a 64-bit integer: bit i is 1 if "something" is on square i.
using Bitboard = uint64_t;
// A Zobrist hash key (also 64 bits).
using Key = uint64_t;

constexpr int MAX_MOVES = 256;  // max legal moves in any position is 218
constexpr int MAX_PLY   = 128;  // max search depth we will ever support

// ---------------------------------------------------------------------
// Color
// ---------------------------------------------------------------------
enum Color : int { WHITE, BLACK, COLOR_NB = 2 };
// ~WHITE == BLACK, ~BLACK == WHITE (flip the lowest bit)
constexpr Color operator~(Color c) { return Color(c ^ 1); }

// ---------------------------------------------------------------------
// Piece types and pieces
// A Piece packs color in bit 3 and type in bits 0-2:
//   W_PAWN = 0b0001 ... W_KING = 0b0110,  B_PAWN = 0b1001 ... B_KING = 0b1110
// ---------------------------------------------------------------------
enum PieceType : int {
    NO_PIECE_TYPE, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING,
    PIECE_TYPE_NB = 8
};

enum Piece : int {
    NO_PIECE,
    W_PAWN = 1, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN = 9, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    PIECE_NB = 16
};

constexpr Piece     make_piece(Color c, PieceType pt) { return Piece((c << 3) | pt); }
constexpr PieceType type_of(Piece p)                  { return PieceType(p & 7); }
// NOTE: color_of(NO_PIECE) returns WHITE, so only call it on real pieces.
constexpr Color     color_of(Piece p)                 { return Color(p >> 3); }

// ---------------------------------------------------------------------
// Squares: A1 = 0, B1 = 1, ... H1 = 7, A2 = 8, ... H8 = 63
// square = rank * 8 + file
// ---------------------------------------------------------------------
enum Square : int {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE,
    SQUARE_NB = 64
};

constexpr int    file_of(Square s)               { return s & 7; }   // 0 = a-file
constexpr int    rank_of(Square s)               { return s >> 3; }  // 0 = rank 1
constexpr Square make_square(int file, int rank) { return Square(rank * 8 + file); }

// Direction = how much the square index changes when you step that way.
enum Direction : int {
    NORTH = 8, EAST = 1, SOUTH = -8, WEST = -1,
    NORTH_EAST = 9, NORTH_WEST = 7, SOUTH_EAST = -7, SOUTH_WEST = -9
};
constexpr Square operator+(Square s, Direction d) { return Square(int(s) + int(d)); }
constexpr Square operator-(Square s, Direction d) { return Square(int(s) - int(d)); }

// The direction a pawn of color c moves in.
constexpr Direction pawn_push(Color c) { return c == WHITE ? NORTH : SOUTH; }

// ---------------------------------------------------------------------
// Castling rights: 4 bits, one per (color, side)
// ---------------------------------------------------------------------
enum CastlingRights : int {
    NO_CASTLING = 0,
    WHITE_OO = 1, WHITE_OOO = 2, BLACK_OO = 4, BLACK_OOO = 8,
    ALL_CASTLING = 15
};

// ---------------------------------------------------------------------
// Moves: 16 bits  =  [ flag:4 | to:6 | from:6 ]
// The 4-bit flag follows the well-known "chessprogramming wiki" scheme:
//   bit 2 (value 4) set  => the move is a capture
//   bit 3 (value 8) set  => the move is a promotion
//   for promotions, low 2 bits choose the piece: 0=N 1=B 2=R 3=Q
// ---------------------------------------------------------------------
enum MoveFlag : int {
    QUIET = 0,
    DOUBLE_PUSH = 1,
    KING_CASTLE = 2,
    QUEEN_CASTLE = 3,
    CAPTURE = 4,
    EP_CAPTURE = 5,
    PROMO_N = 8, PROMO_B = 9, PROMO_R = 10, PROMO_Q = 11,
    PROMO_CAPTURE_N = 12, PROMO_CAPTURE_B = 13,
    PROMO_CAPTURE_R = 14, PROMO_CAPTURE_Q = 15
};

enum Move : uint16_t { MOVE_NONE = 0, MOVE_NULL = 65 };

constexpr Move   make_move(Square from, Square to, int flag) {
    return Move(int(from) | (int(to) << 6) | (flag << 12));
}
constexpr Square from_sq(Move m)      { return Square(m & 63); }
constexpr Square to_sq(Move m)        { return Square((m >> 6) & 63); }
constexpr int    move_flag(Move m)    { return m >> 12; }
constexpr bool   is_capture(Move m)   { return move_flag(m) & 4; }    // includes en passant
constexpr bool   is_promotion(Move m) { return move_flag(m) & 8; }
constexpr bool   is_castle(Move m)    { return move_flag(m) == KING_CASTLE || move_flag(m) == QUEEN_CASTLE; }
constexpr PieceType promotion_type(Move m) { return PieceType((move_flag(m) & 3) + KNIGHT); }

// ---------------------------------------------------------------------
// String helpers (for UCI / debugging)
// ---------------------------------------------------------------------
inline std::string squareToString(Square s) {
    return std::string{char('a' + file_of(s)), char('1' + rank_of(s))};
}

inline std::string moveToUci(Move m) {
    if (m == MOVE_NONE) return "0000";
    std::string s = squareToString(from_sq(m)) + squareToString(to_sq(m));
    if (is_promotion(m)) s += "nbrq"[promotion_type(m) - KNIGHT];
    return s;
}
