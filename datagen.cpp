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
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif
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
    std::string statusFile;               // optional live JSON status path
    std::string logFile;                  // optional live text progress log path
    std::string stopFile;                 // optional graceful stop trigger file
    double   intervalSec = 2.0;           // progress reporting interval (seconds)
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
    uint64_t bytesWritten = 0;            // guarded by mtx
    uint64_t flushedBytes = 0;            // guarded by mtx
    std::atomic<bool> writeError{false};
    std::atomic<uint64_t> positions{0}, games{0}, discarded{0}, whiteWins{0}, draws{0}, blackWins{0};
    uint64_t target = 0;
};

int currentPid() {
#ifdef _WIN32
    return _getpid();
#else
    return int(getpid());
#endif
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += char(c);
                }
        }
    }
    return out;
}

std::string formatIsoNow(std::time_t t) {
    std::tm tmBuf{};
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &tmBuf);
    return buf;
}

std::string formatClockNow(std::time_t t) {
    std::tm tmBuf{};
#ifdef _WIN32
    localtime_s(&tmBuf, &t);
#else
    localtime_r(&t, &tmBuf);
#endif
    char buf[16];
    std::strftime(buf, sizeof(buf), "%H:%M:%S", &tmBuf);
    return buf;
}

std::string formatDuration(double sec) {
    if (!(sec >= 0.0) || sec > 1e8) return "--:--:--";
    const uint64_t total = uint64_t(std::llround(sec));
    const uint64_t h = total / 3600;
    const uint64_t m = (total % 3600) / 60;
    const uint64_t s = total % 60;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02llu:%02llu:%02llu",
                  (unsigned long long)h, (unsigned long long)m, (unsigned long long)s);
    return buf;
}

std::string formatCommas(uint64_t v) {
    std::string raw = std::to_string(v);
    std::string out;
    out.reserve(raw.size() + raw.size() / 3);
    const size_t n = raw.size();
    for (size_t i = 0; i < n; ++i) {
        if (i > 0 && (n - i) % 3 == 0) out += ',';
        out += raw[i];
    }
    return out;
}

std::string formatBar(double pct, int width = 20) {
    const double clamped = std::max(0.0, std::min(100.0, pct));
    const int filled = int(std::llround(clamped / 100.0 * width));
    std::string bar;
    bar.reserve(size_t(width));
    for (int i = 0; i < width; ++i) bar += (i < filled ? '#' : '.');
    return bar;
}

bool writeFileAtomic(const std::string& path, const std::string& content) {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(content.data(), 1, content.size(), f) == content.size()
                    && std::fflush(f) == 0;
    const bool closed = std::fclose(f) == 0;
    if (!ok || !closed) {
        std::remove(tmp.c_str());
        return false;
    }
#ifdef _WIN32
    return MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
    return std::rename(tmp.c_str(), path.c_str()) == 0;
#endif
}

bool fileExists(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream f(path, std::ios::binary);
    return bool(f);
}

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
        if (result < 0 || recs.empty()) {
            ++sh.discarded;
            continue;
        }
        for (Record& r : recs) r.result = uint8_t(result);
        const size_t nbytes = recs.size() * sizeof(Record);
        {
            std::lock_guard<std::mutex> lock(sh.mtx);
            if (std::fwrite(recs.data(), sizeof(Record), recs.size(), sh.out) != recs.size()) {
                sh.writeError = true;
                g_stop = true;
                break;
            }
            sh.bytesWritten += nbytes;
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
        "  --interval SEC      progress update interval in seconds (default 2.0)\n"
        "  --status FILE       atomically write live JSON status to FILE\n"
        "  --log FILE          append timestamped progress lines to FILE\n"
        "  --stop-file FILE    stop gracefully when FILE exists (finishes active games)\n"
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
        else if (a == "--status")    opt.statusFile = next();
        else if (a == "--log")       opt.logFile = next();
        else if (a == "--stop-file") opt.stopFile = next();
        else if (a == "--interval")  opt.intervalSec = std::max(0.5, std::strtod(next(), nullptr));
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
    std::setvbuf(sh.out, nullptr, _IOFBF, 262144);
    sh.target = opt.positions;

    FILE* logFp = nullptr;
    if (!opt.logFile.empty()) {
        logFp = std::fopen(opt.logFile.c_str(), "ab");
        if (!logFp) { std::cerr << "cannot open log file " << opt.logFile << " for writing\n"; std::fclose(sh.out); return 1; }
    }

    const int pid = currentPid();
    const std::time_t startWall = std::time(nullptr);
    const std::string startedAt = formatIsoNow(startWall);

    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);

    auto emitHeader = [&](std::ostream& os) {
        os << "writing to " << opt.out << " (" << formatCommas(existing) << " positions already in the file)\n"
           << "pid " << pid << ", threads " << opt.threads << ", nodes/move " << opt.nodes
           << ", hash " << opt.hashMB << " MB/thread, randplies " << opt.randPlies
           << ", seed " << opt.seed << ", target " << formatCommas(opt.positions)
           << " new positions, interval " << std::fixed << std::setprecision(1) << opt.intervalSec << " s\n";
    };
    emitHeader(std::cout);
    std::cout << std::flush;
    if (logFp) {
        std::ostringstream hdr;
        emitHeader(hdr);
        const std::string s = hdr.str();
        std::fwrite(s.data(), 1, s.size(), logFp);
        std::fflush(logFp);
    }

    double emaRate = 0.0;
    auto report = [&](const char* state, double elapsed, double dtSinceLast, uint64_t deltaPos, bool flushOut) {
        uint64_t bw = 0, fb = 0;
        {
            std::lock_guard<std::mutex> lock(sh.mtx);
            if (flushOut) {
                if (std::fflush(sh.out) != 0) { sh.writeError = true; g_stop = true; }
                else sh.flushedBytes = sh.bytesWritten;
            }
            bw = sh.bytesWritten;
            fb = sh.flushedBytes;
        }
        const uint64_t p = sh.positions.load();
        const uint64_t g = sh.games.load();
        const uint64_t disc = sh.discarded.load();
        const uint64_t w = sh.whiteWins.load();
        const uint64_t d = sh.draws.load();
        const uint64_t b = sh.blackWins.load();

        const double rateRecent = dtSinceLast > 0.05 ? double(deltaPos) / dtSinceLast : 0.0;
        const double rateAvg = elapsed > 0.05 ? double(p) / elapsed : 0.0;
        if (rateRecent > 0.0) emaRate = (emaRate <= 0.0) ? rateRecent : (0.25 * rateRecent + 0.75 * emaRate);
        const double etaRate = emaRate > 0.0 ? emaRate : rateAvg;
        const double etaSec = (std::strcmp(state, "running") == 0 && etaRate > 0.0)
            ? double(sh.target - std::min(p, sh.target)) / etaRate
            : (std::strcmp(state, "done") == 0 ? 0.0 : -1.0);
        const double pct = sh.target > 0 ? 100.0 * double(p) / double(sh.target) : 100.0;
        const double ppg = g > 0 ? double(p) / double(g) : 0.0;
        const double gpsAvg = elapsed > 0.05 ? double(g) / elapsed : 0.0;
        const double wPct = g > 0 ? 100.0 * double(w) / double(g) : 0.0;
        const double dPct = g > 0 ? 100.0 * double(d) / double(g) : 0.0;
        const double bPct = g > 0 ? 100.0 * double(b) / double(g) : 0.0;
        const uint64_t fileBytes = existing * sizeof(Record) + bw;
        const double fileGB = double(fileBytes) / 1e9;

        const std::time_t nowWall = std::time(nullptr);
        const std::string nowIso = formatIsoNow(nowWall);
        const std::string nowClock = formatClockNow(nowWall);

        std::ostringstream line;
        line << "[" << nowClock << "] [" << formatBar(pct, 20) << "] "
             << std::fixed << std::setprecision(2) << std::setw(6) << pct << "% | "
             << formatCommas(p) << " / " << formatCommas(sh.target) << " | "
             << int(std::llround(rateRecent)) << " pos/s (avg " << int(std::llround(rateAvg)) << ") | "
             << formatCommas(g) << "g (" << std::setprecision(1) << ppg << " p/g, disc " << formatCommas(disc) << ") | "
             << "W " << wPct << "% D " << dPct << "% B " << bPct << "% | "
             << std::setprecision(3) << fileGB << " GB | "
             << "el " << formatDuration(elapsed) << " | ETA " << formatDuration(etaSec);
        const std::string lineStr = line.str();
        std::cout << lineStr << std::endl;
        if (logFp) {
            std::fwrite(lineStr.data(), 1, lineStr.size(), logFp);
            std::fputc('\n', logFp);
            std::fflush(logFp);
        }
        if (!opt.statusFile.empty()) {
            std::ostringstream js;
            js << std::fixed << std::setprecision(3)
               << "{\n"
               << "  \"state\": \"" << state << "\",\n"
               << "  \"pid\": " << pid << ",\n"
               << "  \"started_at\": \"" << startedAt << "\",\n"
               << "  \"updated_at\": \"" << nowIso << "\",\n"
               << "  \"updated_epoch\": " << (long long)nowWall << ",\n"
               << "  \"out\": \"" << jsonEscape(opt.out) << "\",\n"
               << "  \"eval_file\": \"" << jsonEscape(opt.evalFile) << "\",\n"
               << "  \"positions\": " << p << ",\n"
               << "  \"target\": " << sh.target << ",\n"
               << "  \"existing_positions\": " << existing << ",\n"
               << "  \"total_positions\": " << (existing + p) << ",\n"
               << "  \"progress_pct\": " << pct << ",\n"
               << "  \"games\": " << g << ",\n"
               << "  \"discarded_games\": " << disc << ",\n"
               << "  \"white_wins\": " << w << ",\n"
               << "  \"draws\": " << d << ",\n"
               << "  \"black_wins\": " << b << ",\n"
               << "  \"draw_pct\": " << dPct << ",\n"
               << "  \"pos_per_game\": " << ppg << ",\n"
               << "  \"pos_per_s_recent\": " << rateRecent << ",\n"
               << "  \"pos_per_s_ema\": " << emaRate << ",\n"
               << "  \"pos_per_s_avg\": " << rateAvg << ",\n"
               << "  \"games_per_s_avg\": " << gpsAvg << ",\n"
               << "  \"elapsed_s\": " << elapsed << ",\n"
               << "  \"eta_s\": " << etaSec << ",\n"
               << "  \"bytes_written\": " << bw << ",\n"
               << "  \"flushed_bytes\": " << fb << ",\n"
               << "  \"file_bytes\": " << fileBytes << ",\n"
               << "  \"nodes_per_move\": " << opt.nodes << ",\n"
               << "  \"threads\": " << opt.threads << ",\n"
               << "  \"hash_mb\": " << opt.hashMB << ",\n"
               << "  \"rand_plies\": " << opt.randPlies << ",\n"
               << "  \"seed\": " << opt.seed << "\n"
               << "}\n";
            writeFileAtomic(opt.statusFile, js.str());
        }
    };

    const auto t0 = std::chrono::steady_clock::now();
    report("running", 0.0, 0.0, 0, false);

    std::vector<std::thread> threads;
    for (int t = 0; t < opt.threads; ++t) threads.emplace_back(worker, t, std::cref(opt), std::ref(sh));

    uint64_t lastPrinted = 0;
    auto lastTime = t0;
    bool stoppedByFile = false;
    while (!g_stop && sh.positions < sh.target) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        if (!opt.stopFile.empty() && fileExists(opt.stopFile)) {
            stoppedByFile = true;
            g_stop = true;
            std::cout << "stop file detected (" << opt.stopFile << "), finishing active games...\n" << std::flush;
            break;
        }
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::chrono::duration<double>(now - lastTime).count();
        if (dt >= opt.intervalSec) {
            const uint64_t p = sh.positions.load();
            const double elapsed = std::chrono::duration<double>(now - t0).count();
            report("running", elapsed, dt, p - lastPrinted, true);
            lastPrinted = p;
            lastTime = now;
        }
    }
    g_stop = true;
    for (auto& t : threads) t.join();

    const auto tEnd = std::chrono::steady_clock::now();
    const double totalElapsed = std::chrono::duration<double>(tEnd - t0).count();
    const double lastDt = std::chrono::duration<double>(tEnd - lastTime).count();
    const uint64_t finalPos = sh.positions.load();
    const char* finalState = sh.writeError.load() ? "error"
        : (finalPos >= sh.target && !stoppedByFile ? "done" : "stopped");
    report(finalState, totalElapsed, lastDt, finalPos - lastPrinted, true);

    std::fclose(sh.out);
    if (logFp) std::fclose(logFp);

    const std::string doneMsg = std::string(finalState) + ": " + formatCommas(finalPos)
        + " new positions from " + formatCommas(sh.games.load()) + " games written to "
        + opt.out + " in " + formatDuration(totalElapsed) + "\n";
    std::cout << doneMsg << std::flush;
    if (sh.writeError.load()) {
        std::cerr << "ERROR: write failure while writing " << opt.out << "\n";
        return 1;
    }
    return 0;
}
