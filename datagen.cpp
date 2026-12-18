// =====================================================================
// datagen.cpp - Generates NNUE training data by self-play.
//
//   ./chess datagen --positions 30000000 --threads 8 --out datagen.bin
//
// Each thread plays complete games against itself (engine search with a node limit per move).
// For every quiet position of a game we store: the board, the search score, and - once the game is
// over - the game result. The trainer (nnue/train.py) learns to predict a mix of the two.
//
// RECORD FORMAT (32 bytes, little endian) - must match nnue/nnue_format.py
//     u64  occupancy bitboard (bit i = square i, A1 = 0 ... H8 = 63)
//     u8[16]  the pieces on the occupied squares in increasing square order, 4 bits each
//             (even index = low nibble). nibble = colour*8 + (piece type - 1);
//             colours: 0 white, 1 black;  types: 0 P, 1 N, 2 B, 3 R, 4 Q, 5 K
//     i16  search score in centipawns, from WHITE's point of view
//     u8   game result from WHITE's point of view: 0 = black won, 1 = draw, 2 = white won
//     u8   side to move: 0 white, 1 black
//     u8[4] unused
// =====================================================================
#include "datagen.h"
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include "eval.h"
#include "movegen.h"
#include "nnue.h"
#include "position.h"
#include "score.h"
#include "search.h"
#include "tt.h"

namespace {

#pragma pack(push, 1)
struct Record {
    uint64_t occ;
    uint8_t  pcs[16];
    int16_t  score;
    uint8_t  result;
    uint8_t  stm;
    uint8_t  pad[4];
};
#pragma pack(pop)
static_assert(sizeof(Record) == 32, "a record must be exactly 32 bytes");

struct Options {
    std::string out = "datagen.bin";
    std::string evalFile;                 // empty = classical evaluation
    uint64_t positions = 30000000;        // stop after (about) this many new records
    int      threads = 1;
    uint64_t nodes = 5000;                // search nodes per move
    int      hashMB = 16;                  // transposition table per thread
    int      randPlies = 8;                // random moves at the start of each game (+0 or 1)
    int      maxPlies = 400;
    int      openingMaxScore = 400;        // discard random openings that are already lopsided
    int      winScore = 1500, winPlies = 6;       // adjudicate a win
    int      drawScore = 10, drawPlies = 12, drawMinPly = 70;   // adjudicate a draw
    uint64_t seed = 1;
};

std::atomic<bool> g_stop{false};
void onSignal(int) { g_stop = true; }

struct Shared {
    std::mutex mtx;
    FILE* out = nullptr;
    std::atomic<uint64_t> positions{0}, games{0}, whiteWins{0}, draws{0}, blackWins{0};
    uint64_t target = 0;
};

Record pack(const Position& pos, int whiteScore) {
    Record r;
    std::memset(&r, 0, sizeof(r));
    r.occ = pos.pieces();
    int i = 0;
    Bitboard b = r.occ;
    while (b) {
        const Square s = pop_lsb(b);
        const Piece p = pos.pieceOn(s);
        const uint8_t code = uint8_t((color_of(p) << 3) | (type_of(p) - 1));
        r.pcs[i >> 1] |= (i & 1) ? uint8_t(code << 4) : code;
        ++i;
    }
    r.stm = uint8_t(pos.sideToMove());
    r.score = int16_t(whiteScore);
    return r;
}

// Plays one game. Returns the result from White's point of view (0 black won, 1 draw, 2 white won),
// or -1 if the game should be discarded. Appends the game's records to `recs`.
int playGame(const Options& opt, Position& pos, ThreadPool& pool, std::mt19937_64& rng, std::vector<Record>& recs) {
    pos.setFen(START_FEN);

    // 1) A few random moves so that games differ from each other.
    const int nRand = opt.randPlies + int(rng() & 1);
    for (int i = 0; i < nRand; ++i) {
        MoveList l;
        generateLegal(pos, l);
        if (l.size() == 0) return -1;
        pos.makeMove(l.moves[rng() % l.size()]);
    }

    Limits lim;
    lim.nodes = opt.nodes;

    // 2) Reject openings that are already clearly won for one side.
    pool.resetStop();
    pool.go(pos, lim);
    if (pool.lastBest == MOVE_NONE || std::abs(pool.lastScore) > opt.openingMaxScore) return -1;

    int winStreak = 0, loseStreak = 0, drawStreak = 0;
    for (int ply = 0; ply < opt.maxPlies; ++ply) {
        MoveList legal;
        generateLegal(pos, legal);
        if (legal.size() == 0) {                                   // checkmate or stalemate
            if (!pos.inCheck()) return 1;
            return pos.sideToMove() == WHITE ? 0 : 2;
        }
        if (pos.halfmoveClock() >= 100 || pos.isRepetition(0) || insufficientMaterial(pos)) return 1;

        pool.resetStop();
        pool.go(pos, lim);
        const Move best = pool.lastBest;
        const int  score = pool.lastScore;                         // side to move's point of view
        if (best == MOVE_NONE) return -1;
        const int whiteScore = pos.sideToMove() == WHITE ? score : -score;

        // Adjudication: stop early when the outcome is clear.
        if (std::abs(score) >= MATE_IN_MAX) return whiteScore > 0 ? 2 : 0;
        winStreak  = whiteScore >=  opt.winScore ? winStreak + 1 : 0;
        loseStreak = whiteScore <= -opt.winScore ? loseStreak + 1 : 0;
        drawStreak = (std::abs(whiteScore) <= opt.drawScore && ply >= opt.drawMinPly) ? drawStreak + 1 : 0;
        if (winStreak >= opt.winPlies)   return 2;
        if (loseStreak >= opt.winPlies)  return 0;
        if (drawStreak >= opt.drawPlies) return 1;

        // Record only "quiet" positions: not in check, and the best move is not a capture/promotion
        // (the static evaluation is only meaningful when nothing is hanging), no mate scores.
        if (!pos.inCheck() && !is_capture(best) && !is_promotion(best) && std::abs(score) < 3000)
            recs.push_back(pack(pos, whiteScore));

        pos.makeMove(best);
    }
    return 1;   // too long: call it a draw
}

void worker(int id, const Options& opt, Shared& sh) {
    std::mt19937_64 rng(opt.seed * 0x9E3779B97F4A7C15ULL + uint64_t(id) * 0xBF58476D1CE4E5B9ULL + 12345);
    TranspositionTable tt;
    tt.resize(size_t(opt.hashMB));
    ThreadPool pool;               // one search thread; every worker thread owns its own pool + TT
    pool.silent = true;
    pool.tt = &tt;
    Position pos;
    std::vector<Record> recs;
    recs.reserve(1024);

    while (!g_stop && sh.positions < sh.target) {
        tt.clear();
        pool.clear();
        recs.clear();
        const int result = playGame(opt, pos, pool, rng, recs);
        if (result < 0 || recs.empty()) continue;
        for (Record& r : recs) r.result = uint8_t(result);
        {
            std::lock_guard<std::mutex> lock(sh.mtx);
            std::fwrite(recs.data(), sizeof(Record), recs.size(), sh.out);
        }
        sh.positions += recs.size();
        ++sh.games;
        (result == 2 ? sh.whiteWins : result == 1 ? sh.draws : sh.blackWins)++;
    }
}

void usage() {
    std::cout <<
        "usage: chess datagen [options]\n"
        "  --out FILE          output file, records are APPENDED (default datagen.bin)\n"
        "  --positions N       stop after N new positions (default 30000000)\n"
        "  --threads T         parallel games (default: all CPU cores)\n"
        "  --nodes N           search nodes per move (default 5000; more = better labels, slower)\n"
        "  --eval FILE         use this NNUE network (default: classical evaluation)\n"
        "  --hash MB           transposition table per thread (default 16)\n"
        "  --randplies N       random opening moves per game (default 8, plus 0 or 1)\n"
        "  --seed S            random seed; use a different one for every run / machine\n"
        "Stop at any time with Ctrl-C: everything written so far stays valid.\n";
}

}  // namespace

int runDatagen(int argc, char** argv) {
    Options opt;
    opt.threads = std::max(1u, std::thread::hardware_concurrency());
    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(1); }
            return argv[++i];
        };
        if      (a == "--out")       opt.out = next();
        else if (a == "--eval")      opt.evalFile = next();
        else if (a == "--positions") opt.positions = std::strtoull(next(), nullptr, 10);
        else if (a == "--threads")   opt.threads = std::max(1, std::atoi(next()));
        else if (a == "--nodes")     opt.nodes = std::strtoull(next(), nullptr, 10);
        else if (a == "--hash")      opt.hashMB = std::max(1, std::atoi(next()));
        else if (a == "--randplies") opt.randPlies = std::max(0, std::atoi(next()));
        else if (a == "--seed")      opt.seed = std::strtoull(next(), nullptr, 10);
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::cerr << "unknown option " << a << "\n"; usage(); return 1; }
    }

    if (!opt.evalFile.empty()) {
        std::string msg;
        if (!NNUE::loadNetwork(opt.evalFile, msg)) { std::cerr << "network error: " << msg << "\n"; return 1; }
        std::cout << msg << "\n";
    } else {
        std::cout << "no network given: using the classical evaluation\n";
    }

    uint64_t existing = 0;
    { std::ifstream f(opt.out, std::ios::binary | std::ios::ate); if (f) existing = uint64_t(f.tellg()) / sizeof(Record); }

    Shared sh;
    sh.out = std::fopen(opt.out.c_str(), "ab");
    if (!sh.out) { std::cerr << "cannot open " << opt.out << " for writing\n"; return 1; }
    sh.target = opt.positions;

    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);
    std::cout << "writing to " << opt.out << " (" << existing << " positions already in the file)\n"
              << "threads " << opt.threads << ", nodes/move " << opt.nodes << ", target " << opt.positions << " new positions\n";

    std::vector<std::thread> threads;
    for (int t = 0; t < opt.threads; ++t) threads.emplace_back(worker, t, std::cref(opt), std::ref(sh));

    const auto t0 = std::chrono::steady_clock::now();
    uint64_t lastPrinted = 0;
    auto lastTime = t0;
    while (!g_stop && sh.positions < sh.target) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - lastTime).count() >= 10.0) {
            const uint64_t p = sh.positions;
            const double rate = double(p - lastPrinted) / std::chrono::duration<double>(now - lastTime).count();
            const double eta = rate > 0 ? double(sh.target - std::min(p, sh.target)) / rate / 3600.0 : 0;
            std::cout << p << " / " << sh.target << " positions, " << sh.games << " games (W " << sh.whiteWins
                      << " D " << sh.draws << " B " << sh.blackWins << "), " << int(rate) << " pos/s, ETA "
                      << eta << " h" << std::endl;
            std::fflush(sh.out);
            lastPrinted = p;
            lastTime = now;
        }
    }
    g_stop = true;
    for (auto& t : threads) t.join();
    std::fclose(sh.out);
    std::cout << "done: " << sh.positions << " new positions from " << sh.games << " games written to " << opt.out << "\n";
    return 0;
}
