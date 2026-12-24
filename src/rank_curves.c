/* rank_curves: the grader of the quality-curve models (RC4-S-0QW, models/RC4-S-0QW/README.md).
 *
 *   rank_curves grade MODEL.json MOVES.f32 STRIDE OUT.csv
 *
 * MOVES.f32 is the per-move table (docs/FORMATS.md, "Per-move dump"; MOVES.f32.players.csv beside it), after the
 * repeated-mistake rule for RC4-S-0QW. OUT.csv: file,color,overall,opening,middle,end: each side's place on the model's
 * own scale, 4 decimals, an empty field where a phase has under 20 of the side's moves. No rank, result, name or server
 * is read.
 *
 * The same numbers, digit for digit, as the program the model was built with (models/RC4-S-0QW/rc4_winrate_first.js,
 * its averages() and grade()): checked on every side of the training pool. Only the grading is here; the build of a
 * model is that program's.
 *
 * How a side's phase is graded:
 *   1. Every move gives nine measures (measure()), and the cell of its situation: phase, the mover's win rate (7
 *      bands), how obvious the position is (4 bands), the gap between KataGo's first and second choice (3 bands).
 *   2. Each measure less the usual value in that cell (the model's "cells"), averaged over the side's moves of the phase.
 *   3. The nine averages, each times its weight (the model's "w"), are a point; the model's curve is a line of 50 points
 *      in the same nine dimensions, each with a place on the scale. The grade is the place of the nearest point of the
 *      curve (place()).
 *   4. The overall: the phases by the length of the game (weights()).
 * Build: make */
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <yyjson.h>

enum { K = 9, PHASES = 3, PROFILES = 17, MIN_MOVES = 20, CELLS = 3 * 7 * 4 * 3, MAX_NODES = 256 };

static void die(const char *what, const char *which) { fprintf(stderr, "error: %s %s\n", what, which); exit(1); }

/* ---- the model ---- */
typedef struct { double w[K], f[MAX_NODES][K], t[MAX_NODES]; int nodes; } Curve;
static double CELL[CELLS * K];   /* the usual value of each measure in each situation */
static Curve CURVES[PHASES];

static void load_model(const char *path) {
    yyjson_doc *doc = yyjson_read_file(path, 0, NULL, NULL);
    if (!doc) die("cannot read the model", path);
    yyjson_val *root = yyjson_doc_get_root(doc), *cells = yyjson_obj_get(root, "cells"), *phase = yyjson_obj_get(root, "phase");
    if (yyjson_arr_size(cells) != CELLS * K || yyjson_arr_size(phase) != PHASES) die("not a quality-curve model:", path);
    for (size_t i = 0; i < CELLS * K; i++) CELL[i] = yyjson_get_num(yyjson_arr_get(cells, i));
    for (int p = 0; p < PHASES; p++) {
        Curve *c = &CURVES[p];
        yyjson_val *ph = yyjson_arr_get(phase, p), *w = yyjson_obj_get(ph, "w"), *C = yyjson_obj_get(ph, "C");
        yyjson_val *f = yyjson_obj_get(C, "f"), *t = yyjson_obj_get(C, "t");
        size_t n = yyjson_arr_size(f);
        if (yyjson_arr_size(w) != K || n < 2 || n > MAX_NODES || yyjson_arr_size(t) != n) die("not a quality-curve model:", path);
        c->nodes = (int)n;
        for (int k = 0; k < K; k++) c->w[k] = yyjson_get_num(yyjson_arr_get(w, k));
        for (size_t i = 0; i < n; i++) {
            yyjson_val *node = yyjson_arr_get(f, i);
            if (yyjson_arr_size(node) != K) die("not a quality-curve model:", path);
            for (int k = 0; k < K; k++) c->f[i][k] = yyjson_get_num(yyjson_arr_get(node, k));
            c->t[i] = yyjson_get_num(yyjson_arr_get(t, i));
        }
    }
    yyjson_doc_free(doc);
}

/* ---- one move ---- */
static const double MISTAKE_POINTS = 0.5;                                  /* a mistake needs this many points lost ... */
static const double MISTAKE_WINRATE[5] = {0.01, 0.03, 0.06, 0.12, 0.24};   /* ... and its size is the win rate lost */
static const double WINRATE_BANDS[6] = {0.05, 0.2, 0.4, 0.6, 0.8, 0.95};
static const double OBVIOUS_BANDS[3] = {0.4, 0.6, 0.8};
static const double GAP_BANDS[2] = {0.5, 2};
static double PROFILE_WEIGHT[PROFILES];   /* the 17 human profiles as one number: a slope over their ranks */

static void profile_weights(void) {
    static const double level[PROFILES] = {-19, -16, -13, -10, -7, -4, -2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    double mean = level[0], spread = 0;
    for (int j = 1; j < PROFILES; j++) mean += level[j];
    mean /= PROFILES;
    for (int j = 0; j < PROFILES; j++) spread += (level[j] - mean) * (level[j] - mean);
    for (int j = 0; j < PROFILES; j++) PROFILE_WEIGHT[j] = (level[j] - mean) / spread * 28;
}
static int band(double v, const double *limits, int n) { int k = 0; while (k < n && v >= limits[k]) k++; return k; }
static double at_least_0(double x) { return x != x ? x : x > 0 ? x : 0; }

/* the nine measures of the move in row (higher = better), and its situation's cell. f[8] is NaN without human profiles:
   such a move is not counted */
static int measure(const float *row, double *f) {
    const float *s = row + 2;   /* the signals */
    double points = at_least_0(expm1((double)s[0])), winrate = at_least_0((double)s[1]);
    int size = points >= MISTAKE_POINTS ? band(winrate, MISTAKE_WINRATE, 5) : 0;
    f[0] = -(points != points ? points : points < 8 ? points : 8);
    f[1] = -winrate;
    for (int k = 1; k <= 5; k++) f[1 + k] = size >= k ? -1.0 : -0.0;
    f[7] = (double)s[2];
    double profiles = 0;
    for (int j = 0; j < PROFILES; j++) profiles += PROFILE_WEIGHT[j] * 4 * (double)s[11 + j];
    f[8] = s[29] != 0 && s[29] == s[29] ? profiles : NAN;
    return (int)row[1] * 84 + band((double)s[9], WINRATE_BANDS, 6) * 12 + band((double)s[28], OBVIOUS_BANDS, 3) * 3
           + band(expm1((double)s[7]), GAP_BANDS, 2);
}

/* ---- the sides ---- */
typedef struct {
    char *file, color;
    double sum[PHASES][K][2];   /* the measures less the usual, summed, over the side's odd and even moves apart */
    int count[PHASES][2], length;   /* length: the game's last move number */
} Side;
static Side *SIDES;
static int N_SIDES;

static void load_sides(const char *moves) {
    char path[4096], line[4096];
    snprintf(path, sizeof path, "%s.players.csv", moves);
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read", path);
    int room = 0;
    if (!fgets(line, sizeof line, f)) die("empty:", path);   /* index,file,color,test */
    while (fgets(line, sizeof line, f)) {
        char *file = strchr(line, ','), *color = file ? strchr(file + 1, ',') : NULL;
        if (!color) continue;
        long at = strtol(line, NULL, 10);
        if (at < 0) continue;
        if (at >= room) {
            int old = room;
            room = room ? room : 1024;
            while (room <= at) room *= 2;
            SIDES = realloc(SIDES, (size_t)room * sizeof *SIDES);
            if (!SIDES) die("out of memory", "");
            memset(SIDES + old, 0, (size_t)(room - old) * sizeof *SIDES);
        }
        *color = 0;
        SIDES[at].file = strdup(file + 1);
        SIDES[at].color = color[1];
        if (at >= N_SIDES) N_SIDES = (int)at + 1;
    }
    fclose(f);
}

static void read_moves(const char *path, int stride) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read", path);
    enum { ROWS = 8192 };
    float *rows = malloc((size_t)stride * ROWS * sizeof *rows);
    if (!rows) die("out of memory", "");
    double m[K];
    size_t n;
    while ((n = fread(rows, (size_t)stride * sizeof *rows, ROWS, f)) > 0)
        for (size_t r = 0; r < n; r++) {
            const float *row = rows + r * (size_t)stride;
            int side = (int)row[0], phase = (int)row[1];
            if (side < 0 || side >= N_SIDES || !SIDES[side].file || phase < 0 || phase >= PHASES) die("a move of a side that is not in the players file:", path);
            int cell = measure(row, m);
            long turn = (long)floor((double)row[12] * 300 + 0.5);
            Side *s = &SIDES[side];
            if (turn + 1 > s->length) s->length = (int)turn + 1;
            if (m[8] != m[8]) continue;
            int half = (int)(turn >> 1 & 1);
            s->count[phase][half]++;
            for (int k = 0; k < K; k++) s->sum[phase][k][half] += m[k] - CELL[cell * K + k];
        }
    free(rows);
    fclose(f);
}

/* a game's length is its last move by either side */
static int by_file(const void *a, const void *b) { return strcmp(SIDES[*(const int *)a].file, SIDES[*(const int *)b].file); }
static void game_lengths(void) {
    int *order = malloc((size_t)(N_SIDES + 1) * sizeof *order), n = 0;
    if (!order) die("out of memory", "");
    for (int i = 0; i < N_SIDES; i++) if (SIDES[i].file) order[n++] = i;
    qsort(order, (size_t)n, sizeof *order, by_file);
    for (int a = 0; a < n;) {
        int b = a, length = 0;
        while (b < n && !strcmp(SIDES[order[b]].file, SIDES[order[a]].file)) { if (SIDES[order[b]].length > length) length = SIDES[order[b]].length; b++; }
        for (; a < b; a++) SIDES[order[a]].length = length;
    }
    free(order);
}

/* ---- the grade ---- */
/* the place on the curve nearest to x; beyond its ends the first and the last piece go on in a straight line */
static double place(const Curve *c, const double *x) {
    double best = INFINITY, at = 0;
    for (int i = 0; i < c->nodes - 1; i++) {
        const double *a = c->f[i], *b = c->f[i + 1];
        double along = 0, length = 0;
        for (int k = 0; k < K; k++) { double d = b[k] - a[k]; length += d * d; along += (x[k] - a[k]) * d; }
        if (length < 1e-12) continue;
        double u = along / length;
        if (u < 0 && i > 0) u = 0;
        if (u > 1 && i < c->nodes - 2) u = 1;
        double away = 0;
        for (int k = 0; k < K; k++) { double d = x[k] - a[k] - u * (b[k] - a[k]); away += d * d; }
        if (away < best) { best = away; at = c->t[i] + u * (c->t[i + 1] - c->t[i]); }
    }
    return at;
}

/* the phases' weights by the length of the game: moves, opening, middle, endgame; straight lines between the rows.
   Without an endgame grade: the first three rows (docs/RULES.md, "The overall") */
static const double LENGTH_CURVE[7][4] = {{102, .48, .52, 0}, {137, .30, .70, 0}, {189, .30, .70, 0}, {190, 60 / 190.0, 90 / 190.0, 40 / 190.0},
                                          {215, 60 / 215.0, 90 / 215.0, 65 / 215.0}, {245, .23, .44, .33}, {295, .18, .55, .27}};
static void weights(int moves, bool has_end, double *out) {
    const double (*c)[4] = has_end ? LENGTH_CURVE + 3 : LENGTH_CURVE;
    int rows = has_end ? 4 : 3;
    const double *row = c[rows - 1];
    if (moves <= c[0][0]) row = c[0];
    else for (int i = 1; i < rows; i++) if (moves <= c[i][0]) {
        double u = (moves - c[i - 1][0]) / (c[i][0] - c[i - 1][0]);
        for (int k = 0; k < 3; k++) out[k] = c[i - 1][1 + k] + u * (c[i][1 + k] - c[i - 1][1 + k]);
        return;
    }
    for (int k = 0; k < 3; k++) out[k] = row[1 + k];
}

static void print_place(FILE *out, double v) { fputc(',', out); if (v == v) fprintf(out, "%.4f", v); }

int main(int argc, char **argv) {
    if (argc != 6 || strcmp(argv[1], "grade")) { fputs("usage: rank_curves grade MODEL.json MOVES.f32 STRIDE OUT.csv\n", stderr); return 2; }
    int stride = atoi(argv[4]);
    if (stride < 2 + 30) die("the per-move table has too few values a move:", argv[4]);
    profile_weights();
    load_model(argv[2]);
    load_sides(argv[3]);
    read_moves(argv[3], stride);
    game_lengths();
    FILE *out = fopen(argv[5], "wb");
    if (!out) die("cannot write", argv[5]);
    fputs("file,color,overall,opening,middle,end\n", out);
    for (int i = 0; i < N_SIDES; i++) {
        const Side *s = &SIDES[i];
        if (!s->file) continue;
        double grade[1 + PHASES] = {NAN, NAN, NAN, NAN}, share[PHASES], total = 0, sum = 0;
        weights(s->length, s->count[2][0] + s->count[2][1] >= MIN_MOVES, share);
        for (int p = 0; p < PHASES; p++) {
            int moves = s->count[p][0] + s->count[p][1];
            if (moves < MIN_MOVES) continue;
            double x[K];
            for (int k = 0; k < K; k++) x[k] = CURVES[p].w[k] * (s->sum[p][k][0] + s->sum[p][k][1]) / moves;
            grade[1 + p] = place(&CURVES[p], x);
            sum += share[p] * grade[1 + p];
            total += share[p];
        }
        if (grade[1] == grade[1] && grade[2] == grade[2]) grade[0] = sum / total;
        fprintf(out, "%s,%c", s->file, s->color);
        for (int q = 0; q <= PHASES; q++) print_place(out, grade[q]);
        fputc('\n', out);
    }
    fclose(out);
    return 0;
}
