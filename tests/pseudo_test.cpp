// isPseudoLegal(pos, m) must equal "m is in generate<ALL>(pos)" for EVERY 16-bit move.
#include <iostream>
#include <random>
#include <set>
#include "movegen.h"
int main() {
    initEngine();
    std::mt19937 rng(777);
    long checks = 0, bad = 0, positions = 0;
    std::vector<Move> carry;                       // moves from earlier positions (killer-like garbage)
    for (int game = 0; game < 120; ++game) {
        Position pos;
        for (int ply = 0; ply < 160; ++ply) {
            MoveList all; generate<ALL>(pos, all);
            std::set<int> truth; for (Move m : all) truth.insert(m);
            std::vector<Move> cand(all.begin(), all.end());
            for (Move m : all) for (int f = 0; f < 16; ++f) cand.push_back(make_move(from_sq(m), to_sq(m), f));  // wrong flags
            for (Move m : carry) cand.push_back(m);
            for (int i = 0; i < 1500; ++i) cand.push_back(Move(rng() & 0xFFFF));                               // random junk
            for (int i = 0; i < 1500; ++i) cand.push_back(make_move(Square(rng()%64), Square(rng()%64), rng()%16));
            for (Move m : cand) {
                ++checks;
                if (isPseudoLegal(pos, m) != (truth.count(m) > 0)) {
                    if (++bad <= 5) std::cout << "MISMATCH " << moveToUci(m) << " flag " << move_flag(m) << " in " << pos.fen()
                                              << " gen=" << truth.count(m) << "\n";
                }
            }
            ++positions;
            carry.assign(all.begin(), all.begin() + std::min(all.size(), 20));
            MoveList legal; generateLegal(pos, legal);
            if (!legal.size()) break;
            pos.makeMove(legal.moves[rng() % legal.size()]);
        }
    }
    std::cout << positions << " positions, " << checks << " candidate moves checked, " << bad << " mismatches\n";
}
