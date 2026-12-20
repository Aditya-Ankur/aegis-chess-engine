// Offline only. Compute the hybrid's static evaluation before halfmove damping.
// All records store scores from White's perspective. See nnue_format.py.
#include "../../sf19/bridge.h"
#include <array>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>
#include <cmath>

using Row = std::array<unsigned char, 32>;
static bool unpack(const Row& row, Position& p) {
    const char* letters = "PNBRQK??pnbrqk??";
    char board[64]{};
    int count = 0, wk = 0, bk = 0;
    if (row[27] > 1 || row[26] > 2) return false;
    for (int s=0; s<64; ++s) {
        if (!(row[s/8] & (1 << (s%8)))) continue;
        if (count == 32) return false;
        int code = (row[8 + count/2] >> (4*(count%2))) & 15;
        if ((code & 7) >= 6) return false;
        wk += code == 5;
        bk += code == 13;
        board[s] = letters[code];
        ++count;
    }
    if (wk != 1 || bk != 1) return false;
    std::string fen;
    fen.reserve(100);
    for (int rank=7; rank>=0; --rank) {
        int empty = 0;
        for (int f=0; f<8; ++f) {
            char c = board[rank*8+f];
            if (!c) { ++empty; continue; }
            if (empty) fen += char('0'+empty);
            empty = 0;
            fen += c;
        }
        if (empty) fen += char('0'+empty);
        if (rank) fen += '/';
    }
    fen += row[27] ? " b - - 0 1" : " w - - 0 1";
    p.setFen(fen);
    return true;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: label teacher|student network input.bin output.bin threads\n";
        return 1;
    }
    initEngine();
    bool teacher = std::string(argv[1]) == "teacher";
    std::string msg;
    if (teacher ? !SFBridge::load(argv[2]) :
        (std::string(argv[1]) != "student" || !NNUE::loadNetwork(argv[2], msg))) return 2;
    std::ifstream in(argv[3], std::ios::binary | std::ios::ate);
    auto bytes = std::streamoff(in.tellg());
    if (!in || bytes <= 0 || bytes % 32 || std::filesystem::exists(argv[4])) return 3;
    in.seekg(0);
    std::vector<Row> rows(bytes/32);
    if (!in.read(reinterpret_cast<char*>(rows.data()), bytes)) return 4;
    const int threads = std::stoi(argv[5]);
    if (threads < 1 || threads > 64) return 5;
    auto start = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0}, done{0};
    std::atomic<bool> bad{false};
    auto worker = [&] {
        Position p;
        SFBridge::Stack stack;
        while (!bad) {
            size_t first = next.fetch_add(1024);
            if (first >= rows.size()) return;
            size_t end = std::min(first+1024,rows.size());
            for (size_t i=first; i<end; ++i) {
                Row& row = rows[i];
                if (!unpack(row,p)) { bad = true; return; }
                stack.reset(p);
                int score = stack.evaluate(p) * (row[27] ? -1 : 1);
                if (score < -32768 || score > 32767) { bad = true; return; }
                row[24] = uint16_t(score) & 255;
                row[25] = uint16_t(score) >> 8;
            }
            size_t n = done.fetch_add(end-first) + end-first;
            if (n % 262144 == 0 || n == rows.size()) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
                std::cout << n << "/" << rows.size() << " positions, " << int(n/elapsed) << " pos/s" << std::endl;
            }
        }
    };
    std::vector<std::thread> workers;
    for (int i=0; i<threads; ++i) workers.emplace_back(worker);
    for (auto& t : workers) t.join();
    if (bad || done != rows.size()) return 6;
    std::ofstream out(argv[4], std::ios::binary);
    out.write(reinterpret_cast<const char*>(rows.data()), bytes);
    out.close();
    return out ? 0 : 7;
}
