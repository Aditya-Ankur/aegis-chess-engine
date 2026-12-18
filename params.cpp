// params.cpp
#include "params.h"
#include <algorithm>
#include <fstream>

SearchParams SP;

const std::vector<ParamInfo>& tunables() {
    static const std::vector<ParamInfo> t = {
        {"RfpMargin",     &SP.rfpMargin,     40, 200},
        {"RfpImproving",  &SP.rfpImproving,   0, 150},
        {"NmpBase",       &SP.nmpBase,        2,   5},
        {"NmpDepthDiv",   &SP.nmpDepthDiv,    2,   6},
        {"NmpEvalDiv",    &SP.nmpEvalDiv,   100, 400},
        {"FutBase",       &SP.futBase,        0, 300},
        {"FutMult",       &SP.futMult,       30, 200},
        {"LmpBase",       &SP.lmpBase,        1,   8},
        {"SeeNoisyMult",  &SP.seeNoisyMult,  40, 200},
        {"SeeQuietMult",  &SP.seeQuietMult,  20, 150},
        {"HistPruneMult", &SP.histPruneMult, 500, 8000},
        {"ProbcutMargin", &SP.probcutMargin, 80, 400},
        {"LmrQuietBase",  &SP.lmrQuietBase,   0, 150},
        {"LmrQuietDiv",   &SP.lmrQuietDiv,  150, 350},
        {"LmrNoisyDiv",   &SP.lmrNoisyDiv,  200, 450},
        {"LmrHistDiv",    &SP.lmrHistDiv,  2000, 16000},
        {"SingularMult",  &SP.singularMult,   1,   4},
        {"HistBonusMult", &SP.histBonusMult, 100, 600},
        {"HistBonusBase", &SP.histBonusBase,   0, 500},
        {"HistBonusMax",  &SP.histBonusMax,  800, 4000},
        {"AspDelta",      &SP.aspDelta,       8,  50},
    };
    return t;
}

const std::vector<ToggleInfo>& toggles() {
    static const std::vector<ToggleInfo> t = {
        {"UseProbCut",  &SP.useProbCut},
        {"UseTtPv",     &SP.useTtPv},
        {"UseCorrHist", &SP.useCorrHist},
        {"UseHistPrune",&SP.useHistPrune},
        {"UseNodeTM",   &SP.useNodeTM},
    };
    return t;
}

bool loadParamFile(const std::string& path) {
    std::ifstream in(path);
    if (!in) return false;
    std::string name;
    int value;
    while (in >> name >> value)
        for (const ParamInfo& p : tunables())
            if (name == p.name) *p.ptr = std::clamp(value, p.lo, p.hi);
    initSearchTables();
    return true;
}
