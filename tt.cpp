// =====================================================================
// tt.cpp
// =====================================================================
#include "tt.h"
#include <algorithm>

TranspositionTable TT;

namespace {
// Mate scores are relative to the root ("mate in N plies from the root"). A TT entry can
// be reached at a different ply, so we store them relative to the NODE and convert back.
inline int scoreToTT(int s, int ply)   { return s >= MATE_IN_MAX ? s + ply : s <= -MATE_IN_MAX ? s - ply : s; }
inline int scoreFromTT(int s, int ply) { return s >= MATE_IN_MAX ? s - ply : s <= -MATE_IN_MAX ? s + ply : s; }
}

void TranspositionTable::resize(size_t megabytes) {
    size_t n = std::max<size_t>(1, megabytes * 1024 * 1024 / sizeof(Cluster));
    table.assign(n, Cluster{});   // zero-initialised: every entry has bound NONE = empty
    generation = 0;
}

void TranspositionTable::clear() {
    std::fill(table.begin(), table.end(), Cluster{});
    generation = 0;
}

TTData TranspositionTable::probe(Key key, int ply) const {
    const Cluster& c = table[index(key)];
    const uint16_t k16 = uint16_t(key);
    for (const Entry& e : c.e) {
        if (e.key16 == k16 && (e.genBound & 3) != BOUND_NONE) {
            TTData d;
            d.found = true;
            d.move = Move(e.move);
            d.score = scoreFromTT(e.score, ply);
            d.eval = e.eval;
            d.depth = e.depth8;
            d.bound = Bound(e.genBound & 3);
            d.pv = (e.genBound >> 2) & 1;
            return d;
        }
    }
    return TTData{};
}

void TranspositionTable::store(Key key, Move m, int score, int eval, int depth, Bound b, int ply, bool pv) {
    Cluster& c = table[index(key)];
    const uint16_t k16 = uint16_t(key);

    // 1) Same position already stored? Reuse its slot.
    Entry* target = nullptr;
    for (Entry& e : c.e)
        if (e.key16 == k16 && (e.genBound & 3) != BOUND_NONE) { target = &e; break; }
    const bool sameKey = (target != nullptr);

    // 2) Otherwise evict the least valuable entry: empty slots first, then
    //    shallow and old ones (an entry from an old search is worth little).
    if (!target) {
        auto worth = [&](const Entry& e) {
            return (e.genBound & 3) == BOUND_NONE ? -100000 : int(e.depth8) - 4 * relAge(e);
        };
        target = &c.e[0];
        for (int i = 1; i < 3; ++i)
            if (worth(c.e[i]) < worth(*target)) target = &c.e[i];
    }

    // 3) Overwrite unless we would replace a deeper entry of the same position from this search
    //    with a shallower, non-exact one.
    if (!sameKey || b == BOUND_EXACT || depth + 4 > target->depth8 || relAge(*target) != 0) {
        if (m != MOVE_NONE || !sameKey) target->move = uint16_t(m);   // keep the old move if we have none
        target->key16 = k16;
        target->score = int16_t(scoreToTT(score, ply));
        target->eval = int16_t(eval);
        target->depth8 = uint8_t(depth);
        target->genBound = uint8_t((generation << 3) | (int(pv) << 2) | b);
    }
}

int TranspositionTable::hashfull() const {
    const size_t n = std::min<size_t>(1000, table.size());
    int used = 0;
    for (size_t i = 0; i < n; ++i)
        for (const Entry& e : table[i].e)
            if ((e.genBound & 3) != BOUND_NONE && relAge(e) == 0) ++used;
    return int(used * 1000 / (3 * n));
}
