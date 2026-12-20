#include <iostream>
#include <random>
#include "movegen.h"
#include "position.h"
int main() {
    initEngine();
    std::mt19937 rng(12345);
    long checked = 0, bad = 0;
    for (int game = 0; game < 300; ++game) {
        Position pos;
        std::vector<Move> played; std::vector<Key> keys;
        for (int ply = 0; ply < 200; ++ply) {
            MoveList l; generateLegal(pos, l);
            if (l.size() == 0) break;
            Move m = l.moves[rng() % l.size()];
            keys.push_back(pos.key()); played.push_back(m);
            pos.makeMove(m);
            Position fresh; fresh.setFen(pos.fen());      // key recomputed from scratch
            ++checked;
            if (fresh.pawnKey() != pos.pawnKey()) { ++bad; if (bad < 4) std::cout << "pawn key mismatch: " << pos.fen() << "\n"; }
            if (fresh.nonPawnKey(WHITE) != pos.nonPawnKey(WHITE)) { ++bad; if (bad < 4) std::cout << "white non-pawn key mismatch: " << pos.fen() << "\n"; }
            if (fresh.nonPawnKey(BLACK) != pos.nonPawnKey(BLACK)) { ++bad; if (bad < 4) std::cout << "black non-pawn key mismatch: " << pos.fen() << "\n"; }
            if (fresh.minorKey() != pos.minorKey()) { ++bad; if (bad < 4) std::cout << "minor key mismatch: " << pos.fen() << "\n"; }
            if (fresh.majorKey() != pos.majorKey()) { ++bad; if (bad < 4) std::cout << "major key mismatch: " << pos.fen() << "\n"; }
            if (fresh.key() != pos.key()) { ++bad; if (bad < 4) std::cout << "key mismatch: " << pos.fen() << "\n"; }
        }
        // unwind everything: keys and FEN must come back exactly
        for (int i = (int)played.size() - 1; i >= 0; --i) {
            pos.unmakeMove(played[i]);
            if (pos.key() != keys[i]) { ++bad; std::cout << "unmake key mismatch\n"; }
        }
        if (pos.fen() != START_FEN) { ++bad; std::cout << "unmake fen mismatch: " << pos.fen() << "\n"; }
    }
    // null move round trip
    Position p;
    Key k0 = p.key(), pk0 = p.pawnKey(), nw0 = p.nonPawnKey(WHITE), nb0 = p.nonPawnKey(BLACK), mn0 = p.minorKey(), mj0 = p.majorKey();
    p.makeNullMove();
    if (p.pawnKey() != pk0 || p.nonPawnKey(WHITE) != nw0 || p.nonPawnKey(BLACK) != nb0 || p.minorKey() != mn0 || p.majorKey() != mj0) ++bad;
    p.unmakeNullMove();
    if (p.key() != k0 || p.pawnKey() != pk0 || p.nonPawnKey(WHITE) != nw0 || p.nonPawnKey(BLACK) != nb0 || p.minorKey() != mn0 || p.majorKey() != mj0) ++bad;
    std::cout << checked << " positions checked, " << bad << " problems\n";
}
