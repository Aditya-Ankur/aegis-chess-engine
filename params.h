// =====================================================================
// params.h - Every tunable number of the search, as UCI options.
//
// Why: the margins in search.cpp (how far above beta counts as "obviously winning", how many
// moves to try before pruning quiets, ...) were chosen for a classical evaluation. With NNUE the
// best values differ, and the only reliable way to find them is to PLAY GAMES. Making them
// run-time options means the tuner (tests/spsa.py) can change them without recompiling.
//
//   ./chess params          prints every parameter: name, current value, min, max
//   setoption name RfpMargin value 80
//
// The toggles switch whole techniques on/off so each can be tested on its own with tests/sprt.py.
// =====================================================================
#pragma once
#include <string>
#include <vector>

// struct SearchParams {
//     // ---- pruning ----
//     int rfpMargin = 90;            // reverse futility: eval - margin*depth >= beta  -> cut
//     int rfpImproving = 60;         // ... margin is smaller by this much when the position is improving
//     int nmpBase = 3;               // null move reduction R = base + depth/div + min((eval-beta)/evalDiv, 3)
//     int nmpDepthDiv = 3;
//     int nmpEvalDiv = 200;
//     int futBase = 100;             // quiet-move futility: eval + base + mult*lmrDepth <= alpha -> skip
//     int futMult = 90;
//     int lmpBase = 3;               // late move pruning: after base + depth^2 moves skip quiets
//     int seeNoisyMult = 100;        // captures losing more than mult*depth are skipped (low depth)
//     int seeQuietMult = 60;         // quiets losing more than mult*lmrDepth are skipped
//     int histPruneMult = 3000;      // quiets with history below -mult*depth are skipped (low depth)
//     int probcutMargin = 200;       // probcut: captures that beat beta + margin at reduced depth -> cut
//     // ---- reductions / extensions ----
//     int lmrQuietBase = 75;         // table: base/100 + ln(depth)*ln(moves)/(div/100)
//     int lmrQuietDiv = 225;
//     int lmrNoisyDiv = 325;
//     int lmrHistDiv = 8192;         // history score that changes the reduction by one ply
//     int singularMult = 2;          // singular beta = ttScore - mult*depth
//     // ---- history / aspiration ----
//     int histBonusMult = 300;       // bonus = min(mult*depth - base, max)
//     int histBonusBase = 250;
//     int histBonusMax = 2000;
//     int aspDelta = 20;             // initial aspiration window half-width
//     // ---- techniques that can be switched off for testing ----
//     bool useProbCut = false;
//     bool useTtPv = true;           // nodes that were on the principal variation get pruned/reduced less
//     bool useCorrHist = true;       // learned correction of the static evaluation (by pawn structure)
//     bool useHistPrune = false;
//     bool useNodeTM = false;         // time management looks at how many nodes the best move needed
// };

struct SearchParams {
    // ---- pruning ----
    int rfpMargin = 87;
    int rfpImproving = 64;
    int nmpBase = 2;
    int nmpDepthDiv = 3;
    int nmpEvalDiv = 197;
    int futBase = 102;
    int futMult = 92;
    int lmpBase = 5;
    int seeNoisyMult = 99;
    int seeQuietMult = 58;
    int histPruneMult = 2935;
    int probcutMargin = 203;
    // ---- reductions / extensions ----
    int lmrQuietBase = 73;
    int lmrQuietDiv = 227;
    int lmrNoisyDiv = 324;
    int lmrHistDiv = 8223;
    int singularMult = 2;
    // ---- history / aspiration ----
    int histBonusMult = 297;
    int histBonusBase = 251;
    int histBonusMax = 2023;
    int aspDelta = 19;
    // ---- techniques that can be switched off for testing ----
    bool useProbCut = false;
    bool useTtPv = true;
    bool useCorrHist = true;
    bool useHistPrune = true;
    bool useNodeTM = false;
};

extern SearchParams SP;

struct ParamInfo  { const char* name; int* ptr; int lo, hi; };
struct ToggleInfo { const char* name; bool* ptr; };
const std::vector<ParamInfo>&  tunables();
const std::vector<ToggleInfo>& toggles();

// Reads lines "Name value" (as written by tests/spsa.py) and applies them. Returns false if the file is missing.
bool loadParamFile(const std::string& path);

void initSearchTables();   // rebuild tables derived from the parameters (defined in search.cpp)
