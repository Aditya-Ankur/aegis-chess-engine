// =====================================================================
// movepick.h - Staged move picker (see Part 2) + Part 3 additions:
//   * quiet moves are ordered by butterfly + continuation history
//   * captures are ordered by MVV plus capture history
//   * skipQuiets(): the search can say "no quiet move is worth trying any more"
//     (late move pruning / futility), so they are never even generated.
//
//   Normal node:  TT move -> good captures (SEE >= 0) -> killer 1 -> killer 2
//                 -> quiet moves (by history) -> bad captures (SEE < 0)
//   In check:     TT move -> all evasions
//   Quiescence:   TT move -> good captures only
//
// Returns PSEUDO-legal moves; the caller must still call isLegal().
// =====================================================================
#pragma once
#include <cstdint>
#include "history.h"
#include "movegen.h"
#include "position.h"

class MovePicker {
public:
    // Main search node. cont[0] / cont[1] / cont[2] = continuation-history slices of ply-1 / ply-2 / ply-4.
    MovePicker(const Position& pos, Move ttMove, const Move* killers, const History& hist,
               const PieceToHistory* const* cont);
    // Quiescence node.
    MovePicker(const Position& pos, Move ttMove, const History& hist);

    Move next();                                  // next move to try, or MOVE_NONE when finished
    void skipQuiets() { quietsSkipped = true; }   // stop handing out quiet moves
    // Quiescence only: true if the move just returned is a LOSING capture (SEE < 0). The caller
    // should search it only if it gives check - a checking capture can still be mate.
    bool lastWasBadCapture() const { return lastBad; }

private:
    // The order matters: *_TT is always followed by *_INIT.
    enum Stage {
        MAIN_TT, CAPTURE_INIT, GOOD_CAPTURE, KILLER_1, KILLER_2, QUIET_INIT, QUIET, BAD_CAPTURE,
        EVASION_TT, EVASION_INIT, EVASION,
        QS_TT, QS_INIT, QS_CAPTURE, QS_BAD,
        DONE
    };
    struct ScoredMove { Move move; int score; };

    Move pickBest();
    bool validKiller(Move k) const;
    void scoreCaptures(const MoveList& list);
    void scoreQuiets(const MoveList& list);
    void scoreEvasions(const MoveList& list);

    const Position& pos;
    const History&  hist;
    const PieceToHistory* cont[3] = {nullptr, nullptr, nullptr};
    Move  ttMove = MOVE_NONE;
    Move  killer[2] = {MOVE_NONE, MOVE_NONE};
    Stage stage;
    bool  quietsSkipped = false;
    bool  lastBad = false;

    ScoredMove moves[MAX_MOVES];
    int        cur = 0, end = 0;
    Move       bad[MAX_MOVES];
    int        badCur = 0, badEnd = 0;
};
