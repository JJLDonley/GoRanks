/* volatility: score volatility per player, in C. Same output, byte for byte, as the earlier Python
 * version (archived).
 *
 *   volatility OUT.csv RAW.jsonl.gz [RAW.jsonl.gz ...] [--workers N]
 *
 * From KataGo's score lead before every move (Black's side), over the positions not yet decided (lead within
 * DECIDED_LEAD): the game's mean absolute change of the lead per move (score_swing), how often the leader flips
 * beyond +-FLIP points (lead_changes), the spread of the player's own point losses (steadiness), the largest
 * single loss (max_loss), and the counts of the player's moves per point-loss class (pl_0..4) and win-rate-loss
 * class (wl_0..4).
 *
 * OUT.csv: file, color, phase (overall / opening / middle / end), positions, score_swing, lead_changes,
 * steadiness, max_loss, pl_0..4, wl_0..4.
 * --workers is accepted and ignored: one thread, one game in memory at a time (the input is streamed through zlib).
 * A game Python skipped (a missing key, a turn key that is not a number, an empty move) is skipped here, silently.
 *
 * Build: make (or gcc -O2 -std=c17 -I<yyjson src> -o volatility src/volatility.c <yyjson src>/yyjson.c -lz -lm)
 */
#include "platform.h"   /* the OS-specific calls (first: it sets the feature macros) */
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#include "yyjson.h"
#include "rawin.h"
#include "phase_rule.h"

typedef int32_t i32;
typedef int64_t i64;
typedef double f64;

#define CLASSES 5
static const f64 SCORE_LIMITS[CLASSES - 1] = {0.5, 2.0, 5.0, 10.0};       /* Gifu's report.score_limits (points) */
static const f64 WINRATE_LIMITS[CLASSES - 1] = {0.02, 0.05, 0.10, 0.20};  /* Gifu's report.winrate_limits */
#define FLIP 1.0            /* a lead change: the lead crosses from beyond +FLIP to beyond -FLIP points (or back) */
#define CAP 30.0
#define DECIDED_LEAD 30.0   /* ai_scores.DECIDED_LEAD */
#define PHASES 4
static const char *PHASE_NAMES[PHASES] = {"overall", "opening", "middle", "end"};
static i64 PHASE_FROM[PHASES] = {1, 1, 61, 151}, PHASE_TO[PHASES] = {1000000, 60, 150, 1000000};   /* fixed marks; by the game's length: phase_marks() */
/* GORANK_PHASES=length (phase_rule.h): the marks of a game of game_moves moves */
static void phase_marks(i64 game_moves) {
    if (!phases_by_length()) return;
    i64 open = opening_end((int)game_moves);
    bool end = game_moves >= ENDGAME_FROM_LENGTH;
    PHASE_TO[1] = open; PHASE_FROM[2] = open + 1;
    PHASE_TO[2] = end ? MIDDLE_END : 1000000; PHASE_FROM[3] = end ? MIDDLE_END + 1 : 1000001;
}

typedef struct { const char *s; size_t n; } Str;   /* borrowed text (from the game's JSON document) */
typedef struct { char *s; size_t n, cap; } Text;   /* a growing output buffer */
typedef struct { i64 turn; i32 order; f64 value; } Reading;   /* one root value (score lead or win rate) */
typedef struct { Reading *r; i32 n, cap; } Readings;
typedef struct {
    i64 move;        /* 1-based move number */
    Str color;
    f64 swing, loss, wloss;
    bool has_wloss;
    i32 flip;
} Step;

static void die(const char *what, const char *detail) {
    fprintf(stderr, "volatility: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    exit(1);
}

static void *xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}

/* ---- text ---- */

static void text_room(Text *t, size_t more) {
    if (t->n + more + 1 <= t->cap) return;
    while (t->n + more + 1 > t->cap) t->cap = t->cap ? t->cap * 2 : 4096;
    t->s = xrealloc(t->s, t->cap);
}

static void text_add(Text *t, const char *s, size_t n) {
    text_room(t, n);
    memcpy(t->s + t->n, s, n);
    t->n += n;
}

static void text_fmt(Text *t, const char *fmt, ...) {
    va_list ap, again;
    va_start(ap, fmt);
    va_copy(again, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) die("cannot format a number", NULL);
    text_room(t, (size_t)n);
    vsnprintf(t->s + t->n, (size_t)n + 1, fmt, again);
    va_end(again);
    t->n += (size_t)n;
}

static void text_csv(Text *t, Str s) {   /* Python's csv writer: quotes only when the field needs them */
    bool quote = false;
    for (size_t k = 0; k < s.n; k++)
        if (s.s[k] == ',' || s.s[k] == '"' || s.s[k] == '\r' || s.s[k] == '\n') quote = true;
    if (!quote) { text_add(t, s.s, s.n); return; }
    text_add(t, "\"", 1);
    for (size_t k = 0; k < s.n; k++) {
        if (s.s[k] == '"') text_add(t, "\"", 1);
        text_add(t, s.s + k, 1);
    }
    text_add(t, "\"", 1);
}

static bool is_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

/* ---- JSON as Python sees it ---- */

static yyjson_val *dict_get(yyjson_val *obj, const char *key) {   /* a dict keeps a repeated key's last value */
    yyjson_val *found = NULL, *k, *v;
    size_t idx, max, n = strlen(key);
    if (!yyjson_is_obj(obj)) return NULL;
    yyjson_obj_foreach(obj, idx, max, k, v)
        if (yyjson_get_len(k) == n && memcmp(yyjson_get_str(k), key, n) == 0) found = v;
    return found;
}

static Str str_of(yyjson_val *v) {
    Str s = {"", 0};
    if (yyjson_is_str(v)) { s.s = yyjson_get_str(v); s.n = yyjson_get_len(v); }
    return s;
}

static bool py_int(Str s, i64 *out) {   /* int(text): ASCII digits, a sign and spaces around; false: ValueError */
    size_t a = 0, b = s.n;
    while (a < b && is_space(s.s[a])) a++;
    while (b > a && is_space(s.s[b - 1])) b--;
    bool minus = false;
    if (a < b && (s.s[a] == '+' || s.s[a] == '-')) minus = s.s[a++] == '-';
    if (a == b || b - a > 18) return false;
    i64 v = 0;
    for (; a < b; a++) {
        if (s.s[a] < '0' || s.s[a] > '9') return false;
        v = v * 10 + (s.s[a] - '0');
    }
    *out = minus ? -v : v;
    return true;
}

/* ---- Python's arithmetic ---- */

static f64 py_max(f64 a, f64 b) { return b > a ? b : a; }   /* max(a, b): the first of equals */
static f64 py_min(f64 a, f64 b) { return b < a ? b : a; }

/* sum() of Python 3.12 over floats: Neumaier compensation. */
typedef struct { f64 sum, comp; } PySum;

static void sum_add(PySum *s, f64 x) {
    f64 t = s->sum + x;
    if (fabs(s->sum) >= fabs(x)) s->comp += (s->sum - t) + x;
    else s->comp += (x - t) + s->sum;
    s->sum = t;
}

static f64 sum_end(const PySum *s) { return s->comp != 0 && isfinite(s->comp) ? s->sum + s->comp : s->sum; }

/* statistics.pstdev: Python works with exact fractions and rounds the square root once. Here: extended precision
   (64-bit mantissa) around the mean, with the correction for the mean's own rounding, so the error stays far
   below the three decimals printed (equal values give exactly 0, as there). */
static f64 pstdev(const f64 *x, i32 n) {
    long double total = 0, squares = 0, rest = 0;
    bool same = true;
    for (i32 k = 0; k < n; k++) {
        total += x[k];
        if (x[k] != x[0]) same = false;
    }
    if (same) return 0.0;
    long double mean = total / n;
    for (i32 k = 0; k < n; k++) {
        long double d = x[k] - mean;
        squares += d * d;
        rest += d;
    }
    long double variance = (squares - rest * rest / n) / n;
    return variance > 0 ? (f64)sqrtl(variance) : 0.0;
}

static i32 class_of(f64 x, const f64 *limits) {
    i32 c = 0;
    for (i32 k = 0; k < CLASSES - 1; k++) c += x >= limits[k];
    return c;
}

/* ---- volatility ---- */

static Readings leads, winrates;
static Step *steps;
static i32 n_steps, cap_steps;
static f64 *own;          /* one player's losses in a stretch */
static i32 cap_own;
static Text game_text;    /* the game's rows, written only when the whole game went through */
static i64 game_count;

static void readings_add(Readings *r, i64 turn, f64 value) {
    if (r->n == r->cap) {
        r->cap = r->cap ? r->cap * 2 : 512;
        r->r = xrealloc(r->r, (size_t)r->cap * sizeof *r->r);
    }
    r->r[r->n] = (Reading){turn, r->n, value};
    r->n++;
}

static int compare_readings(const void *pa, const void *pb) {
    const Reading *a = pa, *b = pb;
    if (a->turn != b->turn) return a->turn < b->turn ? -1 : 1;
    return a->order - b->order;
}

static void readings_sort(Readings *r) {   /* by turn; of two keys for the same turn ("7", "07") the last one stays */
    i32 n = 0;
    qsort(r->r, (size_t)r->n, sizeof *r->r, compare_readings);
    for (i32 k = 0; k < r->n; k++) {
        if (n && r->r[n - 1].turn == r->r[k].turn) r->r[n - 1] = r->r[k];
        else r->r[n++] = r->r[k];
    }
    r->n = n;
}

static bool readings_get(const Readings *r, i64 turn, f64 *value) {
    i32 lo = 0, hi = r->n - 1;
    while (lo <= hi) {
        i32 mid = (lo + hi) / 2;
        if (r->r[mid].turn == turn) { *value = r->r[mid].value; return true; }
        if (r->r[mid].turn < turn) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

/* One stretch of the game (steps a .. b-1): a row per player with at least 5 moves in it; swing and lead changes
   are the stretch's (both players). */
static void measures(Str file, i32 phase, i32 a, i32 b) {
    if (a == b) return;
    PySum total = {0};
    i64 flips = 0;
    for (i32 k = a; k < b; k++) {
        sum_add(&total, steps[k].swing);
        flips += steps[k].flip;
    }
    f64 swing = sum_end(&total) / (f64)(b - a);
    if (cap_own < b - a) {
        cap_own = (b - a) * 2;
        own = xrealloc(own, (size_t)cap_own * sizeof *own);
    }
    for (i32 side = 0; side < 2; side++) {
        char color = "BW"[side];
        i32 n = 0, n_w = 0, pl[CLASSES] = {0}, wl[CLASSES] = {0};
        for (i32 k = a; k < b; k++) {
            if (steps[k].color.n != 1 || steps[k].color.s[0] != color) continue;
            own[n++] = steps[k].loss;
            pl[class_of(steps[k].loss, SCORE_LIMITS)]++;
            if (steps[k].has_wloss) { wl[class_of(steps[k].wloss, WINRATE_LIMITS)]++; n_w++; }
        }
        if (n < 5 || (phase == 0 && n < 10)) continue;
        f64 most = own[0];
        for (i32 k = 1; k < n; k++) most = py_max(most, own[k]);
        text_csv(&game_text, file);
        text_fmt(&game_text, ",%c,%s,%d,%.3f,%lld,%.3f,%.2f", color, PHASE_NAMES[phase], n, swing, (long long)flips,
                 pstdev(own, n), most);
        for (i32 k = 0; k < CLASSES; k++) text_fmt(&game_text, ",%d", pl[k]);
        for (i32 k = 0; k < CLASSES; k++) {
            if (n_w) text_fmt(&game_text, ",%d", wl[k]);
            else text_add(&game_text, ",", 1);
        }
        text_add(&game_text, "\r\n", 2);
        game_count++;
    }
}

/* One row per player for the whole game and one per phase. False: Python raised an error it skips the game for. */
static bool game_rows(yyjson_val *g) {
    yyjson_val *engine = dict_get(g, "engine"), *key, *e;
    size_t idx, max;
    game_text.n = 0;
    game_count = 0;
    leads.n = winrates.n = n_steps = 0;
    if (!engine) return false;   /* KeyError */
    yyjson_obj_foreach(engine, idx, max, key, e) {
        yyjson_val *root = dict_get(e, "root");
        yyjson_val *lead = dict_get(root, "scoreLead"), *winrate = dict_get(root, "winrate");
        i64 turn;
        if (lead && !yyjson_is_null(lead)) {
            if (!py_int(str_of(key), &turn) || !yyjson_is_num(lead)) return false;   /* ValueError */
            readings_add(&leads, turn, yyjson_get_num(lead));
        }
        if (winrate && !yyjson_is_null(winrate)) {
            if (!py_int(str_of(key), &turn) || !yyjson_is_num(winrate)) return false;
            readings_add(&winrates, turn, yyjson_get_num(winrate));
        }
    }
    readings_sort(&leads);
    readings_sort(&winrates);
    i32 side = 0;
    for (i32 k = 0; k + 1 < leads.n; k++) {
        i64 t = leads.r[k].turn;
        f64 here = leads.r[k].value, next = leads.r[k + 1].value, w0, w1;
        if (leads.r[k + 1].turn != t + 1 || fabs(here) > DECIDED_LEAD) continue;
        yyjson_val *moves = dict_get(g, "moves");
        if (!moves) return false;   /* KeyError */
        i64 n_moves = (i64)yyjson_arr_size(moves);
        if (t >= n_moves) continue;
        if (t < -n_moves) return false;   /* IndexError (a negative turn counts from the end, as in Python) */
        yyjson_val *move = yyjson_arr_get(moves, (size_t)(t < 0 ? t + n_moves : t));
        if (!yyjson_arr_size(move)) return false;   /* IndexError: a move without a colour */
        f64 d = next - here;
        Str color = str_of(yyjson_arr_get_first(move));
        f64 sign = color.n == 1 && color.s[0] == 'B' ? 1.0 : -1.0;
        bool has_w = readings_get(&winrates, t, &w0) && readings_get(&winrates, t + 1, &w1);
        i32 now = next > FLIP ? 1 : next < -FLIP ? -1 : 0;
        i32 flip = now && side && now != side;
        if (now) side = now;
        if (n_steps == cap_steps) {
            cap_steps = cap_steps ? cap_steps * 2 : 512;
            steps = xrealloc(steps, (size_t)cap_steps * sizeof *steps);
        }
        steps[n_steps++] = (Step){t + 1, color, fabs(d), py_min(py_max(-sign * d, 0.0), CAP),
                                  has_w ? py_max(-sign * (w1 - w0), 0.0) : 0.0, has_w, flip};
    }
    { Str name = dict_get(g, "file") ? str_of(dict_get(g, "file")) : (Str){"", 0}; phase_marks(phase_game_moves(name.s ? name.s : "", name.s ? name.n : 0, (long)yyjson_arr_size(dict_get(g, "moves")))); }
    for (i32 phase = 0; phase < PHASES; phase++) {   /* the steps are in move order: a phase is one stretch */
        i32 a = 0, b;
        while (a < n_steps && steps[a].move < PHASE_FROM[phase]) a++;
        for (b = a; b < n_steps && steps[b].move <= PHASE_TO[phase]; b++) {}
        if (a == b) continue;
        yyjson_val *file = dict_get(g, "file");
        size_t before = game_text.n;
        measures(str_of(file), phase, a, b);
        if (game_text.n != before && !file) return false;   /* KeyError, only when there is a row to write */
    }
    return true;
}

/* ---- input ---- */

static char *line;   /* the current record's JSON text (rawin's buffer, zero-padded) */

static bool read_line(RawIn *z, size_t *length) {   /* one record (.jsonl.gz line or .grpk record); false at the end */
    if (rawin_next(z, &line, length)) return true;
    if (rawin_damaged(z)) die("cannot read the raw file (cut short or damaged)", NULL);
    return false;
}

int main(int argc, char **argv) {
    i32 n_args = argc - 1, n_files = 0;
    char **args = argv + 1;
    char **files = xrealloc(NULL, (size_t)(n_args + 1) * sizeof *files);
    for (i32 k = 1; k < n_args; k++) {
        size_t n = strlen(args[k]);
        bool raw = (n >= 3 && strcmp(args[k] + n - 3, ".gz") == 0) || (n >= 5 && strcmp(args[k] + n - 5, ".grpk") == 0);
        if (raw && strcmp(args[k - 1], "--workers") != 0) files[n_files++] = args[k];
    }
    if (!n_files) {
        printf("volatility OUT.csv RAW.jsonl.gz [RAW.jsonl.gz ...] [--workers N]\n");
        return 2;
    }
    FILE *out = fopen(args[0], "wb");
    if (!out) die("cannot write", args[0]);
    fputs("file,color,phase,positions,score_swing,lead_changes,steadiness,max_loss,pl_0,pl_1,pl_2,pl_3,pl_4,"
          "wl_0,wl_1,wl_2,wl_3,wl_4\r\n", out);
    i64 n_rows = 0;
    for (i32 f = 0; f < n_files; f++) {
        size_t length;
        RawIn *z = rawin_open(files[f]);
        if (!z) die("cannot open", files[f]);
        while (read_line(z, &length)) {
            yyjson_doc *doc = yyjson_read_opts(line, length, YYJSON_READ_INSITU | YYJSON_READ_ALLOW_INF_AND_NAN, NULL, NULL);
            if (doc && game_rows(yyjson_doc_get_root(doc))) {   /* an unreadable line is skipped, like a failed game */
                fwrite(game_text.s, 1, game_text.n, out);
                n_rows += game_count;
            }
            yyjson_doc_free(doc);
        }
        rawin_close(z);
    }
    if (fclose(out) != 0) die("cannot write", args[0]);
    printf("volatility: %lld players from %d raw files -> %s\n", (long long)n_rows, n_files, args[0]);
    return 0;
}
