/* phases.h: the phases of a game, by its length.
 *
 *   opening       moves 1-60
 *   middle game   moves 61-150
 *   endgame       moves 151 on, when the game has 170 moves or more: 20 endgame moves, 10 a player
 *
 * A game that ends before move 170 has no endgame: its moves past 150 are middle game, and the opening is longer by
 * half their number. A game of 164 moves: opening 1-67, middle game 68-164.
 *
 * A side's phase is graded when it has enough of the side's moves: 20 in the opening and in the middle game, 10 in the
 * endgame. A game's length is its last move in the per-move table. */
#ifndef PHASES_H
#define PHASES_H

enum { PHASE_OPENING = 0, PHASE_MIDDLE = 1, PHASE_END = 2, PHASE_COUNT = 3 };
enum { OPENING_MOVES = 60, MIDDLE_END = 150, ENDGAME_FROM_LENGTH = 170 };
static const int PHASE_MIN_MOVES[PHASE_COUNT] = {20, 20, 10};

/* the last move of the opening in a game of game_moves moves */
static inline int opening_end(int game_moves) {
    if (game_moves >= ENDGAME_FROM_LENGTH || game_moves <= MIDDLE_END) return OPENING_MOVES;
    return OPENING_MOVES + (game_moves - MIDDLE_END) / 2;
}
/* the phase of move (from 1) in a game of game_moves moves */
static inline int phase_of_move(int move, int game_moves) {
    if (move <= opening_end(game_moves)) return PHASE_OPENING;
    if (move <= MIDDLE_END || game_moves < ENDGAME_FROM_LENGTH) return PHASE_MIDDLE;
    return PHASE_END;
}
#endif
