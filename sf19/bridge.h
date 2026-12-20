#pragma once
#include "../nnue.h"
#include <filesystem>
#include <memory>

namespace SFBridge {
inline constexpr char fileName[] = "nn-1a298aa575a0.nnue";
inline bool enabled = false;
bool load(const std::filesystem::path& path);

class Stack {
    struct State;
    std::unique_ptr<State> state;
    NNUE::AccumulatorStack fallback;
public:
    Stack();
    ~Stack();
    void reset(const Position&);
    void push(const DirtyPiece&);
    void pop();
    int evaluate(const Position&, int* raw = nullptr);
};
int scratch(const Position&, int* raw = nullptr);
}
