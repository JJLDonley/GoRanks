/* phase_rule.h: which phase marks a program uses.
 *
 * GORANK_PHASES=length   the marks of phases.h: by the game's length (no endgame under 170 moves)
 * GORANK_LENGTHS=FILE    with it: the length of each game (file,length; rank_phases --lengths writes it). A game's
 *                        length is its last move in the per-move table, so that the tables made from the analysis
 *                        and the per-move table mark the same moves. A game not listed: its number of moves
 * not set                fixed marks: opening 1-60, middle game 61-150, endgame 151 on
 *
 * The models built before the length rule (MS7-S-0QP, CB1-J-000) are graded with fixed marks; their graders do not
 * set the variable. A grader of a model built under the length rule sets it for the programs it runs. */
#ifndef PHASE_RULE_H
#define PHASE_RULE_H
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "phases.h"

static inline bool phases_by_length(void) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("GORANK_PHASES"); on = e && strcmp(e, "length") == 0; }
    return on == 1;
}
/* GORANK_LENGTHS: the length of the game `file` (n bytes); `counted`, its number of moves, when it is not listed */
typedef struct { char *file; long moves; } PhaseLength;
static int phase_length_cmp(const void *a, const void *b) { return strcmp(((const PhaseLength *)a)->file, ((const PhaseLength *)b)->file); }
static inline long phase_game_moves(const char *file, size_t n, long counted) {
    static PhaseLength *list; static long count = -1;
    if (!phases_by_length()) return counted;
    if (count < 0) {
        count = 0;
        const char *path = getenv("GORANK_LENGTHS");
        FILE *f = path && *path ? fopen(path, "rb") : NULL;
        if (path && *path && !f) { fprintf(stderr, "cannot read GORANK_LENGTHS %s\n", path); exit(1); }
        long room = 0; char line[8192];
        while (f && fgets(line, sizeof line, f)) {
            char *comma = strrchr(line, ',');
            long moves = comma ? strtol(comma + 1, NULL, 10) : 0;
            if (!comma || moves <= 0) continue;   /* the header */
            *comma = 0;
            if (count == room) { room = room ? room * 2 : 1024; list = realloc(list, (size_t)room * sizeof *list); if (!list) { fputs("out of memory\n", stderr); exit(1); } }
            list[count].file = malloc(strlen(line) + 1); if (!list[count].file) { fputs("out of memory\n", stderr); exit(1); }
            strcpy(list[count].file, line); list[count++].moves = moves;
        }
        if (f) fclose(f);
        if (count) qsort(list, (size_t)count, sizeof *list, phase_length_cmp);
    }
    long lo = 0, hi = count - 1;
    while (lo <= hi) {
        long mid = (lo + hi) / 2;
        int c = strncmp(list[mid].file, file, n);
        if (c == 0 && list[mid].file[n]) c = 1;
        if (c == 0) return list[mid].moves;
        if (c < 0) lo = mid + 1; else hi = mid - 1;
    }
    return counted;
}
/* the phase (0 opening, 1 middle game, 2 endgame) of move (from 1) in a game of game_moves moves */
static inline int phase_rule(long move, long game_moves) {
    if (phases_by_length()) return phase_of_move((int)move, (int)game_moves);
    return move <= OPENING_MOVES ? PHASE_OPENING : move <= MIDDLE_END ? PHASE_MIDDLE : PHASE_END;
}
#endif
