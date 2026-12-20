// =====================================================================
// position.h - The chess position: where every piece is, whose turn it is,
// castling rights, en-passant square, hash key, plus make/unmake of moves.
// =====================================================================
#pragma once
#include <string>
#include "types.h"
#include "bitboard.h"

// ---------------------------------------------------------------------
// Zobrist hashing: every (piece, square), castling-rights value, en-passant
// file and side-to-move gets a random 64-bit number. A position's key is the
// XOR of the numbers for everything true about it. Because XOR undoes itself,
// make-move can update the key incrementally in O(1).
// ---------------------------------------------------------------------
namespace Zobrist {
extern Key psq[PIECE_NB][SQUARE_NB];
extern Key castling[16];
extern Key ep[8];
extern Key side;
}

// ---------------------------------------------------------------------
// The pieces that changed in the last move (at most 3: e.g. a capturing promotion removes the pawn,
// removes the victim and adds the new piece). The NNUE evaluation uses this to update its
// accumulator incrementally instead of recomputing it from scratch.
//   from == -1 : the piece APPEARS on `to` (promotion)      to == -1 : the piece DISAPPEARS from `from`
// ---------------------------------------------------------------------
struct DirtyPiece {
    int    n = 0;
    int8_t pc[3];
    int8_t from[3];
    int8_t to[3];
};

// ---------------------------------------------------------------------
// Everything that cannot be recomputed cheaply when we undo a move is stored
// here, one copy per ply. Unmake then just "pops" this stack: no recomputing.
// ---------------------------------------------------------------------
struct StateInfo {
    Key      key;                   // Zobrist hash of the position
    Key      pawnKey;               // hash of the pawn structure only (used by correction history)
    Key      nonPawnKey[COLOR_NB];  // hash of non-pawn pieces per color (including king)
    Key      minorKey;              // hash of knights, bishops, and kings (both colors)
    Key      majorKey;              // hash of rooks, queens, and kings (both colors)
    int      castling;              // castling rights bits (see CastlingRights)
    Square   ep;         // en-passant target square, or SQ_NONE (only set if a capture is possible)
    int      halfmove;   // plies since last capture/pawn move (50-move rule)
    Piece    captured;   // piece captured by the move that LED to this state
    Bitboard checkers;   // enemy pieces giving check to the side to move
    Bitboard pinned;     // side-to-move pieces pinned to its own king
    int      pliesFromNull;  // plies since the last null move (repetition scan must not cross one)
    DirtyPiece dirty;        // what the move that led to this state changed on the board
};

constexpr int MAX_STATES = 1024 + MAX_PLY;
const std::string START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Call ONCE before creating any Position (builds bitboard + Zobrist tables).
void initEngine();

class Position {
public:
    Position() { setFen(START_FEN); }

    void        setFen(const std::string& fen);
    std::string fen() const;
    void        print() const;

    // ----- simple accessors ------------------------------------------
    Piece    pieceOn(Square s) const { return board[s]; }
    Bitboard pieces() const                              { return occupied; }
    Bitboard pieces(Color c) const                       { return byColor[c]; }
    Bitboard pieces(PieceType pt) const                  { return byType[pt]; }
    Bitboard pieces(PieceType a, PieceType b) const      { return byType[a] | byType[b]; }
    Bitboard pieces(Color c, PieceType pt) const         { return byColor[c] & byType[pt]; }
    Bitboard pieces(Color c, PieceType a, PieceType b) const { return byColor[c] & (byType[a] | byType[b]); }

    Square   kingSquare(Color c) const { return lsb(pieces(c, KING)); }
    Color    sideToMove() const        { return stm; }
    Key      key() const               { return st[sp].key; }
    Key      pawnKey() const           { return st[sp].pawnKey; }
    Key      nonPawnKey(Color c) const { return st[sp].nonPawnKey[c]; }
    Key      minorKey() const          { return st[sp].minorKey; }
    Key      majorKey() const          { return st[sp].majorKey; }
    int      castlingRights() const    { return st[sp].castling; }
    Square   epSquare() const          { return st[sp].ep; }
    int      halfmoveClock() const     { return st[sp].halfmove; }
    Bitboard checkers() const          { return st[sp].checkers; }
    Bitboard pinned() const            { return st[sp].pinned; }
    const DirtyPiece& lastDirty() const { return st[sp].dirty; }
    bool     inCheck() const           { return st[sp].checkers != 0; }

    // ----- attack queries --------------------------------------------
    // All pieces (both colors) attacking square s, given blocker set occ.
    Bitboard attackersTo(Square s, Bitboard occ) const;
    // Is square s attacked by any piece of color `by` (with current occupancy)?
    bool     attacked(Square s, Color by) const { return (attackersTo(s, occupied) & pieces(by)) != 0; }

    // ----- moves -----------------------------------------------------
    // Given a PSEUDO-legal move for the side to move, is it fully legal?
    bool isLegal(Move m) const;
    // Has the current position occurred before? `ply` = distance from the search root.
    // A repeat inside the search tree counts as a draw immediately (2-fold);
    // a repeat that reaches back into the game history needs 3-fold.
    bool isRepetition(int ply) const;
    void makeMove(Move m);
    void unmakeMove(Move m);
    void makeNullMove();     // "pass" - used later by null-move pruning
    void unmakeNullMove();

private:
    // Raw board edits: they update board[] + bitboards but NOT the hash.
    void putPiece(Piece p, Square s);
    void removePiece(Square s);
    void movePiece(Square from, Square to);

    Bitboard pinnedFor(Color c) const;   // pieces of color c pinned to c's king
    Key      computeKey() const;         // hash from scratch (used by setFen)

    Piece    board[SQUARE_NB];           // mailbox: which piece is on each square
    Bitboard byType[PIECE_TYPE_NB];      // all pieces of a type (both colors)
    Bitboard byColor[COLOR_NB];          // all pieces of a color
    Bitboard occupied;                   // all pieces
    Color    stm;                        // side to move
    int      fullmove;                   // fullmove counter (for FEN output)

    StateInfo st[MAX_STATES];            // state stack; st[sp] is the current state
    int       sp;                        // stack pointer
};
