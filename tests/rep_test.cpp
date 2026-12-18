#include <iostream>
#include "movegen.h"
#include "position.h"
static int fails = 0;
#define CHECK(c) do { if (!(c)) { ++fails; std::cout << "FAIL line " << __LINE__ << ": " #c "\n"; } } while (0)
static void play(Position& p, const char* mv) { Move m = parseMove(p, mv); if (m == MOVE_NONE) { std::cout << "illegal " << mv << "\n"; ++fails; return; } p.makeMove(m); }
int main() {
    initEngine();
    Position p;
    play(p, "g1f3"); play(p, "g8f6"); play(p, "f3g1");
    CHECK(!p.isRepetition(0));                 // 3 moves in: not back yet
    play(p, "f6g8");
    CHECK(p.isRepetition(4));                  // back at the start position: a repeat inside the search tree
    CHECK(p.isRepetition(0) == false);         // ...but if the first occurrence is BEFORE the root, 2-fold isn't enough
    play(p, "g1f3"); play(p, "g8f6"); play(p, "f3g1"); play(p, "f6g8");
    CHECK(p.isRepetition(0));                  // third occurrence: draw even across the root
    // a pawn move resets everything
    play(p, "e2e4");
    CHECK(!p.isRepetition(10));
    // null move must break the chain
    Position q;
    play(q, "g1f3"); play(q, "g8f6"); play(q, "f3g1");
    q.makeNullMove(); q.unmakeNullMove();      // round trip: key and state restored
    play(q, "f6g8");
    CHECK(q.isRepetition(4));
    Position r; Key k0 = r.key();
    Move a = parseMove(r, "g1f3");
    r.makeMove(a);                 // black to move
    r.makeNullMove();              // white to move again
    Move b = parseMove(r, "b1c3");
    r.makeMove(b);
    r.makeNullMove();
    CHECK(!r.isRepetition(8));
    r.unmakeNullMove(); r.unmakeMove(b); r.unmakeNullMove(); r.unmakeMove(a);
    CHECK(r.key() == k0);
    std::cout << (fails ? "SOME FAILED\n" : "repetition tests passed\n");
}
