/* rank_curves: the quality-curve models (RC5-S-0QW, RC4-S-0QW): the build of a model and its grader.
 *
 *   rank_curves build NAME MOVES.f32 STRIDE GAMES.csv OUT_DIR     OUT_DIR/model.json and OUT_DIR/grades.csv
 *   rank_curves grade MODEL.json MOVES.f32 STRIDE OUT.csv
 *
 * MOVES.f32 is the per-move table (docs/FORMATS.md, "Per-move dump"; MOVES.f32.players.csv beside it), after the
 * same-mistake rule of the model. GAMES.csv names the sides a model is built from: its first two columns, file and
 * color; nothing else of it is read. The grades (OUT.csv, grades.csv): file,color,overall,opening,middle,end: each
 * side's place on the model's own scale, 4 decimals, an empty field where a phase has under 20 of the side's moves.
 * No rank, result, name or server is read, in the build or in the grading.
 *
 * How a side's phase is graded:
 *   1. Every move gives nine measures (measure()), and the cell of its situation: phase, the mover's win rate (7
 *      bands), how obvious the position is (4 bands), the gap between KataGo's first and second choice (3 bands).
 *   2. Each measure less the usual value in that cell (the model's "cells"), averaged over the side's moves of the phase.
 *   3. The nine averages, each times its weight (the model's "w"), are a point; the model's curve is a line of 50 points
 *      in the same nine dimensions, each with a place on the scale. The grade is the place of the nearest point of the
 *      curve (place()).
 *   4. The overall: the phases by the length of the game (weights()).
 * A model carries its own rules for the phases: how many of a side's moves a phase needs to be graded ("min_moves") and
 * the phases' weights by the length of the game ("length_curve"). A model built here has those of src/phases.h: 20, 20
 * and 10 moves, and an endgame from 170 moves on. A model without them (RC4-S-0QW) is read by the rules it was built
 * with: 20 moves in every phase.
 *
 * How a model is built (build_phase()):
 *   1. The usual value of each measure in each situation: the average over the moves of the games (usual()).
 *   2. A measure's weight: how little it wobbles between the odd and the even moves of one game; measures that wobble
 *      together share one weight.
 *   3. Each game starts at the sum of its weighted measures. The games are put in order, cut into 50 groups, and each
 *      group's average is a point of the curve, smoothed and made to rise. Each game then moves to the place on the
 *      curve nearest to it, and the curve is drawn again, until nothing moves.
 *   4. The average points lost may have half the share of the scale that the average win rate lost has: its weight is
 *      set again and step 3 repeated until that holds.
 *
 * The same numbers as the program the first models were built with (rc4_winrate_first.js): the grading digit for digit
 * on every side of RC4-S-0QW's games, the build to the 9th digit on the same model.
 * Build: make */
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <yyjson.h>
#include "phases.h"

enum { K = 9, PHASES = 3, PROFILES = 17, CELLS = 3 * 7 * 4 * 3, MAX_NODES = 256, MAX_ROWS = 16 };

static void die(const char *what, const char *which) { fprintf(stderr, "error: %s %s\n", what, which); exit(1); }

/* ---- the model ---- */
typedef struct { double w[K], f[MAX_NODES][K], t[MAX_NODES]; int nodes; } Curve;
static double CELL[CELLS * K];   /* the usual value of each measure in each situation */
static Curve CURVES[PHASES];
static int MIN_MOVES[PHASES] = {20, 20, 20};   /* a phase is graded from this many of the side's moves */
/* the phases' weights by the length of the game: moves, opening, middle, endgame; straight lines between the rows.
   WITHOUT_END for a side with no endgame grade (docs/RULES.md, "The overall") */
static double WITHOUT_END[MAX_ROWS][4] = {{102, .48, .52, 0}, {137, .30, .70, 0}, {189, .30, .70, 0}};
static double WITH_END[MAX_ROWS][4] = {{190, 60 / 190.0, 90 / 190.0, 40 / 190.0}, {215, 60 / 215.0, 90 / 215.0, 65 / 215.0}, {245, .23, .44, .33}, {295, .18, .55, .27}};
static int WITHOUT_END_ROWS = 3, WITH_END_ROWS = 4;

static int read_rows(yyjson_val *rows, double (*to)[4], const char *path) {
    size_t n = yyjson_arr_size(rows);
    if (n < 1 || n > MAX_ROWS) die("not a quality-curve model:", path);
    for (size_t i = 0; i < n; i++) {
        yyjson_val *row = yyjson_arr_get(rows, i);
        if (yyjson_arr_size(row) != 4) die("not a quality-curve model:", path);
        for (int k = 0; k < 4; k++) to[i][k] = yyjson_get_num(yyjson_arr_get(row, k));
    }
    return (int)n;
}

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
    yyjson_val *min = yyjson_obj_get(root, "min_moves"), *curve = yyjson_obj_get(root, "length_curve");
    if (min) {
        if (yyjson_arr_size(min) != PHASES) die("not a quality-curve model:", path);
        for (int p = 0; p < PHASES; p++) MIN_MOVES[p] = (int)yyjson_get_int(yyjson_arr_get(min, p));
    }
    if (curve) {
        WITHOUT_END_ROWS = read_rows(yyjson_obj_get(curve, "no_endgame"), WITHOUT_END, path);
        WITH_END_ROWS = read_rows(yyjson_obj_get(curve, "endgame"), WITH_END, path);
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
    double plain[PHASES][K];        /* the measures as they are, summed (for the curves in plain units) */
    bool used;                      /* a side the model is built from */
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
            for (int k = 0; k < K; k++) { s->sum[phase][k][half] += m[k] - CELL[cell * K + k]; s->plain[phase][k] += m[k]; }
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

static void weights(int moves, bool has_end, double *out) {
    const double (*c)[4] = has_end ? WITH_END : WITHOUT_END;
    int rows = has_end ? WITH_END_ROWS : WITHOUT_END_ROWS;
    const double *row = c[rows - 1];
    if (moves <= c[0][0]) row = c[0];
    else for (int i = 1; i < rows; i++) if (moves <= c[i][0]) {
        double u = (moves - c[i - 1][0]) / (c[i][0] - c[i - 1][0]);
        for (int k = 0; k < 3; k++) out[k] = c[i - 1][1 + k] + u * (c[i][1 + k] - c[i - 1][1 + k]);
        return;
    }
    for (int k = 0; k < 3; k++) out[k] = row[1 + k];
}

/* a side's places: overall, opening, middle, endgame (NAN where there are too few moves) */
static void grade_side(const Side *s, double *grade) {
    double share[PHASES], total = 0, sum = 0;
    for (int q = 0; q <= PHASES; q++) grade[q] = NAN;
    weights(s->length, s->count[2][0] + s->count[2][1] >= MIN_MOVES[2], share);
    for (int p = 0; p < PHASES; p++) {
        int moves = s->count[p][0] + s->count[p][1];
        if (moves < MIN_MOVES[p]) continue;
        double x[K];
        for (int k = 0; k < K; k++) x[k] = CURVES[p].w[k] * (s->sum[p][k][0] + s->sum[p][k][1]) / moves;
        grade[1 + p] = place(&CURVES[p], x);
        sum += share[p] * grade[1 + p];
        total += share[p];
    }
    if (grade[1] == grade[1] && grade[2] == grade[2]) grade[0] = sum / total;
}
static void write_grades(const char *path, bool used_only) {
    FILE *out = fopen(path, "wb");
    if (!out) die("cannot write", path);
    fputs("file,color,overall,opening,middle,end\n", out);
    for (int i = 0; i < N_SIDES; i++) {
        const Side *s = &SIDES[i];
        if (!s->file || (used_only && !s->used)) continue;
        double grade[1 + PHASES];
        grade_side(s, grade);
        fprintf(out, "%s,%c", s->file, s->color);
        for (int q = 0; q <= PHASES; q++) { fputc(',', out); if (grade[q] == grade[q]) fprintf(out, "%.4f", grade[q]); }
        fputc('\n', out);
    }
    if (fclose(out)) die("cannot write", path);
}

/* ---- the build ---- */
static const char *const KEYS[K] = {"points", "winrate", "size2", "size3", "size4", "size5", "size6", "first", "profiles"};
static const char *const PHASE_NAMES[PHASES] = {"opening", "middle", "end"};
static const double SPAN = 0.15;    /* how far the smoothing of the curve reaches, as a share of its points */
static const double SHARE = 0.5;    /* the share of the scale the points lost may have, against the win rate lost */
/* the phases' weights of a model built here. Without an endgame (a game under 170 moves): 48/52 at 102 moves, 30/70
   from 137. With one: each phase's share of the moves from 170 to 215 moves, then as the longer games' totals show */
static const double BUILT_WITHOUT_END[3][4] = {{102, .48, .52, 0}, {137, .30, .70, 0}, {ENDGAME_FROM_LENGTH - 1, .30, .70, 0}};
static const double BUILT_WITH_END[5][4] = {{ENDGAME_FROM_LENGTH, 60.0 / ENDGAME_FROM_LENGTH, 90.0 / ENDGAME_FROM_LENGTH, 20.0 / ENDGAME_FROM_LENGTH},
                                            {190, 60 / 190.0, 90 / 190.0, 40 / 190.0}, {215, 60 / 215.0, 90 / 215.0, 65 / 215.0},
                                            {245, .23, .44, .33}, {295, .18, .55, .27}};
enum { NODES = 50, ROUNDS = 300, TURNS = 60, GRAPH_POINTS = 40 };

/* the sides the model is built from: those of GAMES.csv (file,color,...) */
static int by_text(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static void mark_used(const char *games) {
    FILE *f = fopen(games, "rb");
    if (!f) die("cannot read", games);
    char line[8192], **keys = NULL;
    size_t n = 0, room = 0;
    if (!fgets(line, sizeof line, f)) die("empty:", games);
    while (fgets(line, sizeof line, f)) {
        char *color = strchr(line, ',');
        if (!color || !color[1]) continue;
        char *end = color + 1 + strcspn(color + 1, ",\r\n");
        *end = 0;
        if (n == room) { room = room ? room * 2 : 4096; keys = realloc(keys, room * sizeof *keys); if (!keys) die("out of memory", ""); }
        keys[n++] = strdup(line);   /* "file,color" */
    }
    fclose(f);
    qsort(keys, n, sizeof *keys, by_text);
    for (int i = 0; i < N_SIDES; i++) {
        Side *s = &SIDES[i];
        if (!s->file) continue;
        snprintf(line, sizeof line, "%s,%c", s->file, s->color);
        char *key = line;
        s->used = bsearch(&key, keys, n, sizeof *keys, by_text) != NULL;
    }
    for (size_t i = 0; i < n; i++) free(keys[i]);
    free(keys);
}

/* the usual value of each measure in each situation: the average over the used sides' moves, drawn towards the
   phase's own average by 50 moves' worth of it */
static void usual(const char *path, int stride) {
    static double sum[CELLS * K], count[CELLS * K], phase_sum[PHASES * K], phase_count[PHASES];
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
            if (!SIDES[side].used) continue;
            int cell = measure(row, m);
            if (m[8] != m[8]) continue;
            phase_count[phase]++;
            for (int k = 0; k < K; k++) { count[cell * K + k]++; sum[cell * K + k] += m[k]; phase_sum[phase * K + k] += m[k]; }
        }
    free(rows);
    fclose(f);
    for (int c = 0; c < CELLS; c++) {
        int p = c / 84;
        for (int k = 0; k < K; k++) CELL[c * K + k] = (sum[c * K + k] + 50 * phase_sum[p * K + k] / phase_count[p]) / (count[c * K + k] + 50);
    }
}

/* a column made to rise: neighbours out of order are set to their average */
static void rising(double *v, int n) {
    double value[MAX_NODES];
    int size[MAX_NODES], blocks = 0;
    for (int i = 0; i < n; i++) {
        value[blocks] = v[i];
        size[blocks++] = 1;
        while (blocks > 1 && value[blocks - 2] > value[blocks - 1]) {
            double y = value[blocks - 1];
            int m = size[blocks - 1];
            blocks--;
            value[blocks - 1] = (value[blocks - 1] * size[blocks - 1] + y * m) / (size[blocks - 1] + m);
            size[blocks - 1] += m;
        }
    }
    for (int b = 0, i = 0; b < blocks; b++) for (int j = 0; j < size[b]; j++) v[i++] = value[b];
}

static const double *ORDER_BY;   /* the order of the games along the scale; equal ones stay in their order */
static int by_place(const void *a, const void *b) {
    int i = *(const int *)a, j = *(const int *)b;
    return ORDER_BY[i] < ORDER_BY[j] ? -1 : ORDER_BY[i] > ORDER_BY[j] ? 1 : i < j ? -1 : i > j;
}
static double mean_of(const double *v, int n) { double s = 0; for (int i = 0; i < n; i++) s += v[i]; return s / n; }
static double spread_of(const double *v, int n, double mean) { double s = 0; for (int i = 0; i < n; i++) s += (v[i] - mean) * (v[i] - mean); return sqrt(s / n); }

typedef struct { int sides, rounds, turns; double moved, points_to_winrate, share[K]; } Built;

static void build_phase(int p, Built *out) {
    Curve *C = &CURVES[p];
    int *side = malloc((size_t)(N_SIDES + 1) * sizeof *side), n = 0;
    if (!side) die("out of memory", "");
    for (int i = 0; i < N_SIDES; i++) if (SIDES[i].file && SIDES[i].used && SIDES[i].count[p][0] + SIDES[i].count[p][1] >= MIN_MOVES[p]) side[n++] = i;
    int nodes = n / 80 < NODES ? n / 80 : NODES;
    if (nodes < 3) die("too few games to build a curve for the phase:", PHASE_NAMES[p]);

    /* the wobble of one move, from the odd and the even halves of each game, and how far the measures wobble together */
    double V[K][K] = {{0}}, d[K];
    long halves = 0;
    for (int r = 0; r < n; r++) {
        const Side *s = &SIDES[side[r]];
        int a = s->count[p][0], b = s->count[p][1];
        if (a < 6 || b < 6) continue;
        halves++;
        double g = 1 / (1.0 / a + 1.0 / b);
        for (int k = 0; k < K; k++) d[k] = s->sum[p][k][0] / a - s->sum[p][k][1] / b;
        for (int i = 0; i < K; i++) for (int j = 0; j < K; j++) V[i][j] += g * d[i] * d[j];
    }
    for (int i = 0; i < K; i++) {
        double together = 0;
        for (int j = 0; j < K; j++) together += V[i][j] * V[i][j] / (V[i][i] * V[j][j]);
        C->w[i] = 1 / sqrt(V[i][i] / (double)halves * together);
    }

    double *X = malloc((size_t)n * K * sizeof *X), *z = malloc((size_t)n * sizeof *z), *y = malloc((size_t)n * sizeof *y);
    int *order = malloc((size_t)n * sizeof *order);
    if (!X || !z || !y || !order) die("out of memory", "");
    static double node[MAX_NODES][K], smooth[MAX_NODES][K], node_place[MAX_NODES], g[MAX_NODES], column[MAX_NODES];
    for (int turn = 1;; turn++) {
        for (int r = 0; r < n; r++) {
            const Side *s = &SIDES[side[r]];
            int moves = s->count[p][0] + s->count[p][1];
            z[r] = 0;
            for (int k = 0; k < K; k++) { X[r * K + k] = C->w[k] * (s->sum[p][k][0] + s->sum[p][k][1]) / moves; z[r] += X[r * K + k]; }
        }
        int rounds = 0;
        double moved = 1;
        for (; rounds < ROUNDS && moved > .001; rounds++) {
            for (int r = 0; r < n; r++) order[r] = r;
            ORDER_BY = z;
            qsort(order, (size_t)n, sizeof *order, by_place);
            for (int b = 0; b < nodes; b++) {   /* the groups' averages */
                long from = (long)b * n / nodes, to = (long)(b + 1) * n / nodes;
                double at = 0;
                for (int k = 0; k < K; k++) node[b][k] = 0;
                for (long i = from; i < to; i++) { for (int k = 0; k < K; k++) node[b][k] += X[order[i] * K + k]; at += z[order[i]]; }
                for (int k = 0; k < K; k++) node[b][k] /= (double)(to - from);
                node_place[b] = at / (double)(to - from);
            }
            double reach = SPAN * nodes;
            for (int i = 0; i < nodes; i++) {   /* smoothed: a straight line through the neighbours, the near ones counting most */
                double c = 0, m = 0, vv = 0;
                for (int j = 0; j < nodes; j++) { double u = (i - j) / reach; g[j] = exp(-(u * u) / 2); c += g[j]; m += g[j] * node_place[j]; }
                m /= c;
                for (int j = 0; j < nodes; j++) vv += g[j] * ((node_place[j] - m) * (node_place[j] - m));
                for (int k = 0; k < K; k++) {
                    double level = 0, slope = 0;
                    for (int j = 0; j < nodes; j++) { level += g[j] * node[j][k]; slope += g[j] * (node_place[j] - m) * node[j][k]; }
                    smooth[i][k] = level / c + slope / vv * (node_place[i] - m);
                }
            }
            for (int k = 0; k < K; k++) {   /* curves only rise */
                for (int i = 0; i < nodes; i++) column[i] = smooth[i][k];
                rising(column, nodes);
                for (int i = 0; i < nodes; i++) C->f[i][k] = column[i];
            }
            C->nodes = nodes;
            C->t[0] = 0;
            for (int i = 1; i < nodes; i++) {
                double step = 0;
                for (int k = 0; k < K; k++) step += (C->f[i][k] - C->f[i - 1][k]) * (C->f[i][k] - C->f[i - 1][k]);
                C->t[i] = C->t[i - 1] + sqrt(step);
            }
            for (int r = 0; r < n; r++) y[r] = place(C, X + r * K);   /* every game to the nearest place on the curve */
            double m = mean_of(y, n), sd = spread_of(y, n, m), zm = mean_of(z, n), zsd = spread_of(z, n, zm);
            for (int i = 0; i < nodes; i++) C->t[i] = (C->t[i] - m) / sd;
            moved = 0;
            for (int r = 0; r < n; r++) { y[r] = (y[r] - m) / sd; moved += fabs(y[r] - (z[r] - zm) / zsd); }
            moved /= n;
            memcpy(z, y, (size_t)n * sizeof *z);
        }
        const double *last = C->f[nodes - 1], *first = C->f[0];
        double ratio = (last[0] - first[0]) * (last[0] - first[0]) / ((last[1] - first[1]) * (last[1] - first[1]));
        if (fabs(ratio / SHARE - 1) < .02) {
            double total = 0;
            for (int k = 0; k < K; k++) total += (last[k] - first[k]) * (last[k] - first[k]);
            for (int k = 0; k < K; k++) out->share[k] = (last[k] - first[k]) * (last[k] - first[k]) / total;
            out->sides = n; out->rounds = rounds; out->turns = turn; out->moved = moved; out->points_to_winrate = ratio;
            break;
        }
        if (turn == TURNS || !(ratio > 0)) die("the share of the points does not settle in the phase:", PHASE_NAMES[p]);
        C->w[0] *= sqrt(SHARE / ratio);
    }
    free(side); free(X); free(z); free(y); free(order);
}

static void number(FILE *f, double v) { if (v != v || isinf(v)) fputs("null", f); else fprintf(f, "%.17g", v); }
static void numbers(FILE *f, const double *v, int n) { fputc('[', f); for (int i = 0; i < n; i++) { if (i) fputc(',', f); number(f, v[i]); } fputc(']', f); }

/* model.json: the usual values at 6 decimals (the grader reads them so), everything else whole */
static void write_model(const char *path, const char *name, const Built *built) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    fprintf(f, "{\"name\":\"%s\",\"keys\":[", name);
    for (int k = 0; k < K; k++) fprintf(f, "%s\"%s\"", k ? "," : "", KEYS[k]);
    fputs("],\"cells\":[", f);
    for (int i = 0; i < CELLS * K; i++) { if (i) fputc(',', f); if (CELL[i] != CELL[i]) fputs("null", f); else fprintf(f, "%.6f", CELL[i]); }
    fprintf(f, "],\"min_moves\":[%d,%d,%d],\"length_curve\":{\"no_endgame\":[", MIN_MOVES[0], MIN_MOVES[1], MIN_MOVES[2]);
    for (int i = 0; i < WITHOUT_END_ROWS; i++) { if (i) fputc(',', f); numbers(f, WITHOUT_END[i], 4); }
    fputs("],\"endgame\":[", f);
    for (int i = 0; i < WITH_END_ROWS; i++) { if (i) fputc(',', f); numbers(f, WITH_END[i], 4); }
    fputs("]},\"phase\":[", f);
    for (int p = 0; p < PHASES; p++) {
        const Curve *c = &CURVES[p];
        fprintf(f, "%s{\"w\":", p ? "," : "");
        numbers(f, c->w, K);
        fputs(",\"C\":{\"f\":[", f);
        for (int i = 0; i < c->nodes; i++) { if (i) fputc(',', f); numbers(f, c->f[i], K); }
        fputs("],\"t\":", f);
        numbers(f, c->t, c->nodes);
        fprintf(f, "},\"n\":%d,\"steps\":%d,\"move\":", built[p].sides, built[p].rounds);
        number(f, built[p].moved);
        fprintf(f, ",\"turns\":%d,\"points_to_winrate\":", built[p].turns);
        number(f, built[p].points_to_winrate);
        fputs(",\"share\":[", f);
        for (int k = 0; k < K; k++) fprintf(f, "%s%.4f", k ? "," : "", built[p].share[k]);
        fputs("]}", f);
    }
    /* the curves in plain units, for the graphs: what the sides at each place of the scale really show */
    fputs("],\"curves\":[", f);
    double *at = malloc((size_t)(N_SIDES + 1) * sizeof *at);
    int *order = malloc((size_t)(N_SIDES + 1) * sizeof *order);
    if (!at || !order) die("out of memory", "");
    for (int p = 0; p < PHASES; p++) {
        int n = 0;
        for (int i = 0; i < N_SIDES; i++) {
            if (!SIDES[i].file || !SIDES[i].used) continue;
            double grade[1 + PHASES];
            grade_side(&SIDES[i], grade);
            at[i] = grade[1 + p];
            if (at[i] == at[i]) order[n++] = i;
        }
        ORDER_BY = at;
        qsort(order, (size_t)n, sizeof *order, by_place);
        fprintf(f, "%s[", p ? "," : "");
        for (int b = 0; b < GRAPH_POINTS; b++) {
            long from = (long)b * n / GRAPH_POINTS, to = (long)(b + 1) * n / GRAPH_POINTS;
            double z = 0, v[K] = {0};
            for (long i = from; i < to; i++) {
                const Side *s = &SIDES[order[i]];
                z += at[order[i]];
                for (int k = 0; k < K; k++) v[k] += s->plain[p][k] / (s->count[p][0] + s->count[p][1]);
            }
            for (int k = 0; k < K; k++) v[k] /= (double)(to - from);
            fprintf(f, "%s{\"z\":", b ? "," : "");
            number(f, z / (double)(to - from));
            fputs(",\"v\":", f);
            numbers(f, v, K);
            fputc('}', f);
        }
        fputc(']', f);
    }
    fputs("]}", f);
    free(at); free(order);
    if (fclose(f)) die("cannot write", path);
}

static void forget_moves(void) {
    for (int i = 0; i < N_SIDES; i++) { memset(SIDES[i].sum, 0, sizeof SIDES[i].sum); memset(SIDES[i].count, 0, sizeof SIDES[i].count); memset(SIDES[i].plain, 0, sizeof SIDES[i].plain); SIDES[i].length = 0; }
}

static int build(const char *name, const char *moves, int stride, const char *games, const char *dir) {
    char model[4096], grades[4096];
    const char *slash = *dir && strchr("/\\", dir[strlen(dir) - 1]) ? "" : "/";
    snprintf(model, sizeof model, "%s%smodel.json", dir, slash);
    snprintf(grades, sizeof grades, "%s%sgrades.csv", dir, slash);
    for (int p = 0; p < PHASES; p++) MIN_MOVES[p] = PHASE_MIN_MOVES[p];   /* the rules of src/phases.h */
    memcpy(WITHOUT_END, BUILT_WITHOUT_END, sizeof BUILT_WITHOUT_END);
    memcpy(WITH_END, BUILT_WITH_END, sizeof BUILT_WITH_END);
    WITHOUT_END_ROWS = 3;
    WITH_END_ROWS = 5;
    load_sides(moves);
    mark_used(games);
    usual(moves, stride);
    read_moves(moves, stride);
    game_lengths();
    Built built[PHASES];
    for (int p = 0; p < PHASES; p++) build_phase(p, &built[p]);
    printf("%s", name);
    for (int p = 0; p < PHASES; p++) printf("%s %s %d sides, %d turns, %d rounds, last move %.4f", p ? " |" : "", PHASE_NAMES[p], built[p].sides, built[p].turns, built[p].rounds, built[p].moved);
    putchar('\n');
    for (int p = 0; p < PHASES; p++) {
        printf("    %s share of the scale:", PHASE_NAMES[p]);
        for (int k = 0; k < K; k++) printf(" %s %.1f%%", KEYS[k], 100 * built[p].share[k]);
        putchar('\n');
    }
    write_model(model, name, built);
    /* the grades are the saved model's: read back, as the grader will read it */
    forget_moves();
    load_model(model);
    read_moves(moves, stride);
    game_lengths();
    write_grades(grades, true);
    return 0;
}

int main(int argc, char **argv) {
    bool building = argc == 7 && !strcmp(argv[1], "build"), grading = argc == 6 && !strcmp(argv[1], "grade");
    if (!building && !grading) {
        fputs("usage: rank_curves build NAME MOVES.f32 STRIDE GAMES.csv OUT_DIR\n       rank_curves grade MODEL.json MOVES.f32 STRIDE OUT.csv\n", stderr);
        return 2;
    }
    int stride = atoi(argv[4]);
    if (stride < 2 + 30) die("the per-move table has too few values a move:", argv[4]);
    profile_weights();
    if (building) return build(argv[2], argv[3], stride, argv[5], argv[6]);
    load_model(argv[2]);
    load_sides(argv[3]);
    read_moves(argv[3], stride);
    game_lengths();
    write_grades(argv[5], false);
    return 0;
}
