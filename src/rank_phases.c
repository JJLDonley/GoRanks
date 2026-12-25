/* rank_phases: the per-move table with every move's phase marked by the length of its game (src/phases.h).
 *
 *   rank_phases OUT.f32 MOVES.f32 STRIDE [--lengths OUT.csv]
 *
 * MOVES.f32 is rank_moves' dump (docs/FORMATS.md, "Per-move dump"; MOVES.f32.players.csv beside it), which marks the
 * phases by the move number alone: 1-60, 61-150, 151 on. OUT.f32 is the same table with the second value of each row,
 * the phase, set again: a game that ends before move 170 has no endgame, its moves past 150 are middle game and its
 * opening is longer by half their number. OUT.f32.players.csv is a copy of the players file.
 * A game's length is its last move in the table, by either side. --lengths writes every game's (file,length): what the
 * programs that read the analysis take the length from under GORANK_PHASES=length (src/phase_rule.h).
 * Build: make */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "phases.h"

static void die(const char *what, const char *which) { fprintf(stderr, "rank_phases: %s %s\n", what, which); exit(1); }

static char **FILE_OF;   /* side index -> its game's file name */
static int *LENGTH, N_SIDES;

static int by_file(const void *a, const void *b) { return strcmp(FILE_OF[*(const int *)a], FILE_OF[*(const int *)b]); }
static int move_of(const float *row) { return (int)floor((double)row[12] * 300 + 0.5) + 1; }

int main(int argc, char **argv) {
    const char *lengths_path = NULL;
    if (argc == 6 && !strcmp(argv[4], "--lengths")) { lengths_path = argv[5]; argc = 4; }
    if (argc != 4) { fputs("usage: rank_phases OUT.f32 MOVES.f32 STRIDE [--lengths OUT.csv]\n", stderr); return 2; }
    const char *out_path = argv[1], *moves = argv[2];
    int stride = atoi(argv[3]);
    if (stride < 13) die("the per-move table has too few values a move:", argv[3]);

    /* the sides: index,file,color */
    char path[4096], line[8192];
    snprintf(path, sizeof path, "%s.players.csv", moves);
    FILE *pf = fopen(path, "rb");
    if (!pf) die("cannot read", path);
    int room = 0;
    if (!fgets(line, sizeof line, pf)) die("empty:", path);
    while (fgets(line, sizeof line, pf)) {
        char *file = strchr(line, ','), *color = file ? strchr(file + 1, ',') : NULL;
        long at = strtol(line, NULL, 10);
        if (!color || at < 0) continue;
        if (at >= room) {
            int old = room;
            room = room ? room : 1024;
            while (room <= at) room *= 2;
            FILE_OF = realloc(FILE_OF, (size_t)room * sizeof *FILE_OF);
            if (!FILE_OF) die("out of memory", "");
            memset(FILE_OF + old, 0, (size_t)(room - old) * sizeof *FILE_OF);
        }
        *color = 0;
        FILE_OF[at] = strdup(file + 1);
        if (at >= N_SIDES) N_SIDES = (int)at + 1;
    }
    fclose(pf);
    LENGTH = calloc((size_t)N_SIDES + 1, sizeof *LENGTH);
    if (!LENGTH) die("out of memory", "");

    /* each side's last move, then each game's */
    FILE *in = fopen(moves, "rb");
    if (!in) die("cannot read", moves);
    enum { ROWS = 8192 };
    float *rows = malloc((size_t)stride * ROWS * sizeof *rows);
    if (!rows) die("out of memory", "");
    size_t n;
    while ((n = fread(rows, (size_t)stride * sizeof *rows, ROWS, in)) > 0)
        for (size_t r = 0; r < n; r++) {
            const float *row = rows + r * (size_t)stride;
            int side = (int)row[0];
            if (side < 0 || side >= N_SIDES || !FILE_OF[side]) die("a move of a side that is not in the players file:", moves);
            if (move_of(row) > LENGTH[side]) LENGTH[side] = move_of(row);
        }
    int *order = malloc((size_t)(N_SIDES + 1) * sizeof *order), sides = 0;
    if (!order) die("out of memory", "");
    for (int i = 0; i < N_SIDES; i++) if (FILE_OF[i]) order[sides++] = i;
    qsort(order, (size_t)sides, sizeof *order, by_file);
    long games = 0, without_end = 0;
    FILE *lf = lengths_path ? fopen(lengths_path, "wb") : NULL;
    if (lengths_path && !lf) die("cannot write", lengths_path);
    if (lf) fputs("file,length\n", lf);
    for (int a = 0; a < sides;) {
        int b = a, length = 0;
        while (b < sides && !strcmp(FILE_OF[order[b]], FILE_OF[order[a]])) { if (LENGTH[order[b]] > length) length = LENGTH[order[b]]; b++; }
        if (lf) fprintf(lf, "%s,%d\n", FILE_OF[order[a]], length);
        games++;
        if (length > MIDDLE_END && length < ENDGAME_FROM_LENGTH) without_end++;
        for (; a < b; a++) LENGTH[order[a]] = length;
    }

    if (lf && fclose(lf)) die("cannot write", lengths_path);

    /* the table again, the phase set */
    snprintf(path, sizeof path, "%s.part", out_path);
    FILE *out = fopen(path, "wb");
    if (!out) die("cannot write", path);
    rewind(in);
    long total = 0, changed = 0;
    while ((n = fread(rows, (size_t)stride * sizeof *rows, ROWS, in)) > 0) {
        for (size_t r = 0; r < n; r++) {
            float *row = rows + r * (size_t)stride;
            int phase = phase_of_move(move_of(row), LENGTH[(int)row[0]]);
            if ((int)row[1] != phase) changed++;
            row[1] = (float)phase;
        }
        if (fwrite(rows, (size_t)stride * sizeof *rows, n, out) != n) die("cannot write", path);
        total += (long)n;
    }
    fclose(in);
    if (fclose(out)) die("cannot write", path);
    remove(out_path);
    if (rename(path, out_path)) die("cannot write", out_path);

    /* the players file goes with the table */
    snprintf(path, sizeof path, "%s.players.csv", moves);
    pf = fopen(path, "rb");
    snprintf(path, sizeof path, "%s.players.csv", out_path);
    FILE *po = fopen(path, "wb");
    if (!pf || !po) die("cannot write", path);
    for (size_t k; (k = fread(line, 1, sizeof line, pf)) > 0;) if (fwrite(line, 1, k, po) != k) die("cannot write", path);
    fclose(pf);
    if (fclose(po)) die("cannot write", path);
    printf("%ld games, %ld of them end between move %d and %d: no endgame. %ld moves, %ld with another phase\n", games, without_end,
           MIDDLE_END + 1, ENDGAME_FROM_LENGTH - 1, total, changed);
    return 0;
}
