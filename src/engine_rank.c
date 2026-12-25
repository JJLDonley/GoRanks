/* engine_rank: the engine rank per player-game, in C. Same output, byte for byte, as the earlier Python version
 * (archived).
 *
 *   engine_rank OUT.csv RAW.jsonl.gz [RAW.jsonl.gz ...] [--moves OUT_MOVES.csv.gz] [--levels OUT_LEVELS.csv]
 *               [--workers N]
 *
 * Per position of the player (not decided: the score lead within DECIDED_LEAD), the played move's loss falls in a
 * class (LOSS_BINS). For each KataGo-Human rank profile, the probability of a move of that class here = the
 * profile's probability on moves of that class; a move KataGo did not search counts as losing UNSEARCHED_LOSS or
 * the worst searched candidate's loss, whichever is more. The player-game's log-likelihood per profile is the sum
 * over its positions.
 *
 * OUT.csv: file, color, positions, ll_<profile>..., xl_rank, mean_loss, errors, xe_<profile>..., informative,
 * qualities. --levels: the move quality of every informative move (file, color, move, level). --moves: everything
 * per move (gzip; the CSV inside equals Python's, the gzip container's bytes need not).
 * --workers is accepted and ignored: one thread, one game in memory at a time (the input is streamed through zlib).
 *
 * A game that raises one of the errors Python caught (a missing key, a bad move text, the log of a probability
 * <= 0: "math domain error") is skipped and counted, as there: its per-move rows written before the error stay.
 *
 * Build: make (or gcc -O2 -std=c17 -I<yyjson src> -o engine_rank src/engine_rank.c <yyjson src>/yyjson.c -lz -lm)
 */
#include "platform.h"   /* the OS-specific calls (first: it sets the feature macros) */
#include <math.h>
#include <setjmp.h>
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
typedef uint32_t u32;
typedef uint64_t u64;
typedef double f64;

#define LOSS_CLASSES 4
static const f64 LOSS_BINS[LOSS_CLASSES - 1] = {0.5, 2.0, 5.0};   /* class edges in points */
#define SMOOTH 0.02            /* added to every class's probability (a profile is never certain) */
#define UNSEARCHED_LOSS 2.0    /* the least loss assumed for a move KataGo did not search */
#define CAP 30.0               /* one move counts at most this many points */
#define P_MIN 1e-6             /* the least probability a policy gives any move */
#define FLOOR_FRAC 0.5         /* a move missing from a network's listed moves gets half its smallest probability */
#define ERROR_LOSS 2.0         /* an error: a move losing this much */
#define AI_LEVEL 12.0          /* KataGo itself on the move-quality scale */
#define DECIDED_LEAD 30.0      /* ai_scores.DECIDED_LEAD */
#define MIN_LOSS_VISITS 4      /* ai_scores.MIN_LOSS_VISITS: a candidate's loss counts only with this many visits */
#define MAX_RANKS 64
#define MAX_COLORS 8
#define MAP_DIRECT 1024        /* board points below this are looked up directly */
static const char COLS[] = "ABCDEFGHJKLMNOPQRSTUVWXYZ";   /* ai_scores.COLS (its second definition is the live one) */

typedef struct { const char *s; size_t n; } Str;   /* borrowed text (from the game's JSON document) */
typedef struct { char *s; size_t n, cap; } Text;   /* a growing output buffer */

static void die(const char *what, const char *detail) {
    fprintf(stderr, "engine_rank: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    exit(1);
}

static void *xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}

/* ---- Python's exceptions: a game that raises is skipped, with the message ---- */

static jmp_buf game_fail;
static char fail_msg[512];

static void raise_error(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(fail_msg, sizeof fail_msg, fmt, ap);
    va_end(ap);
    longjmp(game_fail, 1);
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

static bool str_eq(Str a, Str b) { return a.n == b.n && memcmp(a.s, b.s, a.n) == 0; }

static char lower(char c) { return c >= 'A' && c <= 'Z' ? (char)(c + 32) : c; }

static bool is_pass(Str s) {
    return s.n == 4 && lower(s.s[0]) == 'p' && lower(s.s[1]) == 'a' && lower(s.s[2]) == 's' && lower(s.s[3]) == 's';
}

static bool starts(Str s, const char *prefix) {
    size_t n = strlen(prefix);
    return s.n >= n && memcmp(s.s, prefix, n) == 0;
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

static yyjson_val *dict_need(yyjson_val *obj, const char *key) {   /* obj[key]: KeyError when missing */
    yyjson_val *v = dict_get(obj, key);
    if (!v) raise_error("'%s'", key);
    return v;
}

static yyjson_val *turn_get(yyjson_val *obj, i64 t) {   /* obj.get(str(t)) */
    char key[32];
    snprintf(key, sizeof key, "%lld", (long long)t);
    return dict_get(obj, key);
}

static bool truthy(yyjson_val *v) {
    if (!v || yyjson_is_null(v)) return false;
    if (yyjson_is_bool(v)) return yyjson_get_bool(v);
    if (yyjson_is_num(v)) return yyjson_get_num(v) != 0;
    if (yyjson_is_str(v)) return yyjson_get_len(v) > 0;
    return yyjson_get_len(v) > 0;
}

static f64 num_or_zero(yyjson_val *v) { return truthy(v) ? yyjson_get_num(v) : 0.0; }   /* (x or 0.0) */

static Str str_of(yyjson_val *v) {
    Str s = {"", 0};
    if (yyjson_is_str(v)) { s.s = yyjson_get_str(v); s.n = yyjson_get_len(v); }
    return s;
}

static yyjson_val *list_at(yyjson_val *list, i64 at) {   /* list[at]; Python stops with an IndexError here */
    i64 n = (i64)yyjson_arr_size(list);
    if (at < 0) at += n;
    if (!yyjson_is_arr(list) || at < 0 || at >= n) die("a list index out of range in the input", NULL);
    return yyjson_arr_get(list, (size_t)at);
}

/* ---- Python's arithmetic ---- */

static f64 py_max(f64 a, f64 b) { return b > a ? b : a; }   /* max(a, b): the first of equals */
static f64 py_min(f64 a, f64 b) { return b < a ? b : a; }

static f64 py_log(f64 x) {
    if (x <= 0) raise_error("math domain error");
    return log(x);
}

/* sum() of Python 3.12: integers exactly while there are only integers, then floats with Neumaier compensation. */
typedef struct { bool real; i64 whole; f64 sum, comp; } PySum;

static void sum_add(PySum *s, f64 x) {
    if (!s->real) { s->real = true; s->sum = (f64)s->whole; s->comp = 0.0; }
    f64 t = s->sum + x;
    if (fabs(s->sum) >= fabs(x)) s->comp += (s->sum - t) + x;
    else s->comp += (x - t) + s->sum;
    s->sum = t;
}

static void sum_add_json(PySum *s, yyjson_val *v) {
    if (yyjson_is_int(v)) {
        if (s->real) s->sum += (f64)yyjson_get_sint(v);   /* an integer among floats: added plainly */
        else s->whole += yyjson_get_sint(v);
    } else sum_add(s, yyjson_get_num(v));
}

static f64 sum_end(const PySum *s) {
    if (!s->real) return (f64)s->whole;
    return s->comp != 0 && isfinite(s->comp) ? s->sum + s->comp : s->sum;
}

static i32 loss_class(f64 loss) {
    i32 c = 0;
    for (i32 k = 0; k < LOSS_CLASSES - 1; k++) c += loss >= LOSS_BINS[k];
    return c;
}

static f64 capped(f64 loss) { return py_min(py_max(loss, 0.0), CAP); }

/* ---- a dict keyed by board point, in insertion order ---- */

typedef struct {
    i64 *key;
    f64 *value;
    i32 n, cap;
    i32 slot[MAP_DIRECT];
    u32 stamp[MAP_DIRECT], round;
} Map;

static void map_clear(Map *m) {
    m->n = 0;
    if (++m->round == 0) { memset(m->stamp, 0, sizeof m->stamp); m->round = 1; }
}

static i32 map_find(const Map *m, i64 key) {
    if (key >= 0 && key < MAP_DIRECT) return m->stamp[key] == m->round ? m->slot[key] : -1;
    for (i32 k = 0; k < m->n; k++)
        if (m->key[k] == key) return k;
    return -1;
}

static void map_set(Map *m, i64 key, f64 value) {
    i32 at = map_find(m, key);
    if (at >= 0) { m->value[at] = value; return; }
    if (m->n == m->cap) {
        m->cap = m->cap ? m->cap * 2 : 64;
        m->key = xrealloc(m->key, (size_t)m->cap * sizeof *m->key);
        m->value = xrealloc(m->value, (size_t)m->cap * sizeof *m->value);
    }
    m->key[m->n] = key;
    m->value[m->n] = value;
    if (key >= 0 && key < MAP_DIRECT) { m->slot[key] = m->n; m->stamp[key] = m->round; }
    m->n++;
}

static bool json_point(yyjson_val *v, i64 *out) {   /* a JSON number as a dict key: 72 and 72.0 are the same key */
    if (yyjson_is_int(v)) { *out = yyjson_get_sint(v); return true; }
    f64 x = yyjson_get_num(v);
    if (!yyjson_is_real(v) || x != floor(x) || fabs(x) > 1e15) return false;
    *out = (i64)x;
    return true;
}

/* ---- rank_value, gtp_index, move_losses ---- */

static i64 py_int(Str s) {   /* int(text): ASCII digits, a sign and spaces around; ValueError otherwise */
    size_t a = 0, b = s.n;
    while (a < b && is_space(s.s[a])) a++;
    while (b > a && is_space(s.s[b - 1])) b--;
    size_t at = a;
    bool minus = false;
    if (at < b && (s.s[at] == '+' || s.s[at] == '-')) minus = s.s[at++] == '-';
    i64 v = 0;
    bool ok = at < b && b - at <= 18;
    for (; ok && at < b; at++) {
        if (s.s[at] < '0' || s.s[at] > '9') ok = false;
        else v = v * 10 + (s.s[at] - '0');
    }
    if (!ok) raise_error("invalid literal for int() with base 10: '%.*s'", (int)(s.n > 200 ? 200 : s.n), s.s);
    return minus ? -v : v;
}

static size_t first_char(Str s) {   /* bytes of the first UTF-8 character */
    size_t n = 1;
    while (n < s.n && ((unsigned char)s.s[n] & 0xC0) == 0x80) n++;
    return n;
}

static i64 gtp_index(Str move, i64 size) {
    if (!move.n || is_pass(move)) return size * size;
    size_t head = first_char(move);
    Str rest = {move.s + head, move.n - head};
    i64 row = py_int(rest);
    char c = head == 1 ? move.s[0] : 0;
    if (c >= 'a' && c <= 'z') c = (char)(c - 32);
    const char *col = c ? strchr(COLS, c) : NULL;
    if (!col) raise_error("substring not found");
    return (size - row) * size + (i64)(col - COLS);
}

/* The rank value of "9d", "20k", "3p": false for what Python reads as None. */
static bool rank_value(Str text, i64 *value) {
    char t[64];
    size_t n = 0;
    for (size_t k = 0; k < text.n; k++) {
        if (n + 1 >= sizeof t) return false;
        if (k + 2 < text.n && memcmp(text.s + k, "\xE7\xBA\xA7", 3) == 0) { t[n++] = 'k'; k += 2; }        /* 级 */
        else if (k + 2 < text.n && memcmp(text.s + k, "\xE6\xAE\xB5", 3) == 0) { t[n++] = 'd'; k += 2; }   /* 段 */
        else t[n++] = lower(text.s[k]);
    }
    size_t a = 0;
    while (a < n && is_space(t[a])) a++;
    while (n > a && is_space(t[n - 1])) n--;
    i64 num = 0;
    size_t digits = 0;
    bool question = false;
    for (size_t k = a; k < n; k++) {
        if (t[k] >= '0' && t[k] <= '9') { num = num * 10 + (t[k] - '0'); digits++; }
        if (t[k] == '?') question = true;
    }
    if (!digits || digits > 18 || question) return false;
    size_t at = a;   /* the unit: the first character after as many characters as there are digits */
    for (size_t k = 0; k < digits && at < n; k++) at += first_char((Str){t + at, n - at});
    while (at < n && is_space(t[at])) at++;
    char unit = at < n ? t[at] : 0;
    if (unit && unit != 'k' && unit != 'd' && unit != 'p') return false;
    *value = unit == 'k' ? 1 - num : unit == 'd' ? num : 9;
    return true;
}

typedef struct { Str *key; f64 *value; i32 n, cap; } Losses;   /* a dict keyed by move text, in insertion order */

static i32 losses_find(const Losses *l, Str key) {
    for (i32 k = 0; k < l->n; k++)
        if (str_eq(l->key[k], key)) return k;
    return -1;
}

static void losses_set(Losses *l, Str key, f64 value, bool keep) {
    i32 at = losses_find(l, key);
    if (at >= 0) { if (!keep) l->value[at] = value; return; }
    if (l->n == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 64;
        l->key = xrealloc(l->key, (size_t)l->cap * sizeof *l->key);
        l->value = xrealloc(l->value, (size_t)l->cap * sizeof *l->value);
    }
    l->key[l->n] = key;
    l->value[l->n++] = value;
}

static Losses leads, losses;

/* {move: loss in points for the mover} at turn t: the engine's candidates with enough visits, the candidate
   searches, and the played move (score before minus score after). */
static void move_losses(yyjson_val *g, yyjson_val *engine, i64 t, f64 sign, Str played) {
    yyjson_val *eng = turn_get(engine, t), *moves, *m;
    size_t idx, max;
    losses.n = leads.n = 0;
    if (!truthy(eng) || !truthy(moves = dict_need(eng, "moves"))) return;
    yyjson_arr_foreach(moves, idx, max, m)
        losses_set(&leads, str_of(dict_need(m, "move")), sign * num_or_zero(dict_get(m, "scoreLead")), false);
    f64 best = leads.value[0];
    for (i32 k = 1; k < leads.n; k++) best = py_max(best, leads.value[k]);
    yyjson_arr_foreach(moves, idx, max, m) {
        if (num_or_zero(dict_get(m, "visits")) < MIN_LOSS_VISITS) continue;
        Str key = str_of(dict_need(m, "move"));
        losses_set(&losses, key, best - leads.value[losses_find(&leads, key)], false);
    }
    yyjson_val *all = dict_get(g, "candidates"), *c;
    yyjson_val *cands = all ? turn_get(all, t) : NULL;
    yyjson_arr_foreach(cands, idx, max, c) {
        yyjson_val *lead = dict_get(c, "scoreLead"), *mv = dict_get(c, "move");
        if (truthy(mv) && lead && !yyjson_is_null(lead) && num_or_zero(dict_get(c, "visits")) >= MIN_LOSS_VISITS)
            losses_set(&losses, str_of(mv), best - sign * yyjson_get_num(lead), true);
    }
    yyjson_val *nxt = turn_get(engine, t + 1);
    if (truthy(nxt) && losses_find(&losses, played) < 0) {
        f64 before = num_or_zero(dict_get(dict_need(eng, "root"), "scoreLead"));
        f64 after = num_or_zero(dict_get(dict_need(nxt, "root"), "scoreLead"));
        losses_set(&losses, played, sign * (before - after), false);
    }
}

/* ---- the engine rank ---- */

static Map by_index, quality_map;

/* The move's quality: its margin under each policy network (the rank profiles, and KataGo's visits at AI_LEVEL)
   is log P(the network's top move) - log P(the played move); the quality is the network with the smallest margin
   (ties: the strongest). False when every network plays the move or a network is missing. */
static bool move_quality(yyjson_val *g, yyjson_val *hum, yyjson_val *eng_moves, i64 size, i64 played_idx, f64 *out) {
    static f64 level[MAX_RANKS + 1], margin[MAX_RANKS + 1];
    i32 n = 0;
    yyjson_val *profiles = dict_need(g, "profiles"), *prof, *item, *m;
    size_t k, max, idx, imax;
    Map *map = &quality_map;
    yyjson_arr_foreach(profiles, k, max, prof) {
        Str name = str_of(prof);
        if (!starts(name, "rank_")) continue;
        yyjson_val *listed = list_at(hum, (i64)k);
        if (!truthy(listed)) return false;
        map_clear(map);
        yyjson_arr_foreach(listed, idx, imax, item) {
            i64 point;
            if (!json_point(yyjson_arr_get(item, 0), &point)) die("a board point that is not a whole number", NULL);
            if (yyjson_get_num(yyjson_arr_get(item, 1)) < 0) continue;   /* an illegal point filling up the list */
            map_set(map, point, py_max(yyjson_get_num(yyjson_arr_get(item, 1)), P_MIN));   /* a listed 0 has no log */
        }
        if (!map->n) return false;   /* no legal move listed */
        f64 top = map->value[0], low = map->value[0];
        for (i32 j = 1; j < map->n; j++) { top = py_max(top, map->value[j]); low = py_min(low, map->value[j]); }
        i32 at = map_find(map, played_idx);
        f64 pp = at >= 0 ? map->value[at] : py_max(low * FLOOR_FRAC, P_MIN);
        i64 v;
        if (!rank_value((Str){name.s + 5, name.n - 5}, &v)) die("a rank profile without a rank", name.s);
        if (n == MAX_RANKS) die("too many rank profiles", NULL);
        level[n] = (f64)v;
        margin[n] = py_log(top) - py_log(pp);
        n++;
    }
    map_clear(map);
    yyjson_arr_foreach(eng_moves, idx, imax, m)
        map_set(map, gtp_index(str_of(dict_need(m, "move")), size), num_or_zero(dict_get(m, "visits")));
    bool any = false;
    f64 most = 0, least = 0;
    for (i32 j = 0; j < map->n; j++) {
        f64 v = map->value[j];
        if (!(v > 0)) continue;
        most = any ? py_max(most, v) : v;
        least = any ? py_min(least, v) : v;
        any = true;
    }
    if (!any) return false;
    i32 at = map_find(map, played_idx);
    f64 pv = at >= 0 && map->value[at] != 0 ? map->value[at] : least * FLOOR_FRAC;
    level[n] = AI_LEVEL;
    margin[n] = py_log(most) - py_log(pv);
    n++;
    f64 widest = margin[0], low = margin[0];
    for (i32 j = 1; j < n; j++) { widest = py_max(widest, margin[j]); low = py_min(low, margin[j]); }
    if (widest < 1e-9) return false;
    bool have = false;
    for (i32 j = 0; j < n; j++) {
        if (!(margin[j] <= low + 1e-9)) continue;
        *out = have ? py_max(*out, level[j]) : level[j];
        have = true;
    }
    if (!have) die("no network with the smallest margin", NULL);   /* Python: max() of nothing, not caught */
    return true;
}

typedef struct {
    Str color;
    i64 n, errors;
    f64 loss, ll[MAX_RANKS], xl[MAX_RANKS], xe[MAX_RANKS];
    f64 *q;
    i32 n_q, cap_q;
} Acc;

static Acc acc[MAX_COLORS];
static Text row;          /* one per-move row */
static Text game_text;    /* the game's rows of OUT.csv, written only when the whole game went through */
static i64 game_count;    /* rows in game_text */
static FILE *levels_file;
static gzFile moves_file;

static void game_rows(yyjson_val *g) {
    static i64 rank_at[MAX_RANKS], rank_v[MAX_RANKS];
    static yyjson_val *listed[MAX_RANKS];
    static f64 probs[MAX_RANKS], logs[MAX_RANKS], xl[MAX_RANKS], xe[MAX_RANKS];
    bool per_move = levels_file || moves_file;
    i32 n_ranks = 0, n_acc = 0;
    size_t k, max, idx, imax;
    yyjson_val *prof, *turn, *item;

    game_text.n = 0;
    game_count = 0;
    if (!yyjson_is_obj(g)) raise_error("not a JSON object");
    i64 size = yyjson_get_sint(dict_need(g, "size"));
    yyjson_val *profiles = dict_need(g, "profiles");
    yyjson_arr_foreach(profiles, k, max, prof) {
        Str name = str_of(prof);
        if (!starts(name, "rank_")) continue;
        if (n_ranks == MAX_RANKS) die("too many rank profiles", NULL);
        if (!rank_value((Str){name.s + 5, name.n - 5}, &rank_v[n_ranks])) die("a rank profile without a rank", name.s);
        rank_at[n_ranks++] = (i64)k;
    }
    yyjson_val *turns = dict_need(g, "turns");
    yyjson_arr_foreach(turns, k, max, turn) {
        i64 t = yyjson_get_sint(turn);
        yyjson_val *pair = list_at(dict_need(g, "moves"), t);
        if (yyjson_arr_size(pair) < 2) raise_error("not enough values to unpack (expected 2, got %d)", (int)yyjson_arr_size(pair));
        if (yyjson_arr_size(pair) > 2) raise_error("too many values to unpack (expected 2)");
        Str color = str_of(yyjson_arr_get(pair, 0)), played = str_of(yyjson_arr_get(pair, 1));
        if (!played.n || is_pass(played)) continue;
        yyjson_val *engine = dict_need(g, "engine");
        yyjson_val *eng = turn_get(engine, t), *hum = turn_get(dict_need(g, "human"), t), *eng_moves;
        if (!truthy(eng) || !truthy(eng_moves = dict_need(eng, "moves")) || !truthy(hum)) continue;
        bool missing = false;
        for (i32 j = 0; j < n_ranks && !missing; j++) {
            listed[j] = list_at(hum, rank_at[j]);
            missing = yyjson_is_null(listed[j]);
        }
        if (missing) continue;
        if (fabs(num_or_zero(dict_get(dict_need(eng, "root"), "scoreLead"))) > DECIDED_LEAD) continue;
        f64 sign = color.n == 1 && color.s[0] == 'B' ? 1 : -1;
        move_losses(g, engine, t, sign, played);
        i32 at = losses_find(&losses, played);
        if (at < 0) continue;
        map_clear(&by_index);
        for (i32 j = 0; j < losses.n; j++) map_set(&by_index, gtp_index(losses.key[j], size), capped(losses.value[j]));
        f64 actual = capped(losses.value[at]);
        i32 cls = loss_class(actual);
        f64 worst = by_index.value[0];
        for (i32 j = 1; j < by_index.n; j++) worst = py_max(worst, by_index.value[j]);
        f64 unsearched = py_max(UNSEARCHED_LOSS, worst);
        for (i32 j = 0; j < n_ranks; j++) {   /* the profile's most likely moves (their total is near 1) */
            PySum sum = {0};
            /* With fewer than 24 legal moves (the end of a long game) the list is filled up with illegal points of
               probability -1: they are not moves and are left out. Counting them made totals of 0 or below: six games were skipped for it and others kept
               wrong numbers. */
            yyjson_arr_foreach(listed[j], idx, imax, item)
                if (!(yyjson_get_num(yyjson_arr_get(item, 1)) < 0)) sum_add_json(&sum, yyjson_arr_get(item, 1));
            f64 total = sum_end(&sum);
            if (total == 0) total = 1.0;
            f64 dist[LOSS_CLASSES] = {SMOOTH, SMOOTH, SMOOTH, SMOOTH}, expected = 0.0, err = 0.0;
            yyjson_arr_foreach(listed[j], idx, imax, item) {
                i64 point;
                f64 p = yyjson_get_num(yyjson_arr_get(item, 1));
                if (p < 0) continue;
                i32 found = json_point(yyjson_arr_get(item, 0), &point) ? map_find(&by_index, point) : -1;
                f64 l = found >= 0 ? by_index.value[found] : unsearched;
                dist[loss_class(l)] += p / total;
                expected += p / total * l;
                err += l >= ERROR_LOSS ? p / total : 0.0;
            }
            PySum all = {0};
            for (i32 c = 0; c < LOSS_CLASSES; c++) sum_add(&all, dist[c]);
            probs[j] = dist[cls] / sum_end(&all);
            xl[j] = expected;
            xe[j] = err;
        }
        i32 is_error = actual >= ERROR_LOSS;
        f64 q = 0;
        bool has_q = move_quality(g, hum, eng_moves, size, gtp_index(played, size), &q);
        Str file = per_move ? str_of(dict_need(g, "file")) : (Str){"", 0};
        /* (A share of 0 or below has no log and skips the game, before this move's rows are written. That came
           from the illegal filler points, which are now left out above.) */
        for (i32 j = 0; j < n_ranks; j++) logs[j] = py_log(probs[j]);
        if (per_move) {
            row.n = 0;
            text_csv(&row, file);
            text_add(&row, ",", 1);
            text_csv(&row, color);
            text_fmt(&row, ",%lld", (long long)(t + 1));
            if (levels_file && has_q) {
                size_t head = row.n;
                /* GORANK_PHASES=length: the game's length as a fifth value, for the phase of the move (phase_rule.h) */
                if (phases_by_length()) text_fmt(&row, ",%g,%ld\r\n", q, phase_game_moves(file.s, file.n, (long)yyjson_arr_size(dict_need(g, "moves"))));
                else text_fmt(&row, ",%g\r\n", q);
                fwrite(row.s, 1, row.n, levels_file);
                row.n = head;
            }
            if (moves_file) {
                for (i32 j = 0; j < n_ranks; j++) text_fmt(&row, ",%.4f", logs[j]);
                text_fmt(&row, ",%d", is_error);
                for (i32 j = 0; j < n_ranks; j++) text_fmt(&row, ",%.4f", xe[j]);
                if (has_q) text_fmt(&row, ",%g\r\n", q);
                else text_add(&row, ",\r\n", 3);
                if (gzwrite(moves_file, row.s, (unsigned)row.n) != (int)row.n) die("cannot write the moves", NULL);
            }
        }
        Acc *a = NULL;
        for (i32 j = 0; j < n_acc && !a; j++)
            if (str_eq(acc[j].color, color)) a = &acc[j];
        if (!a) {
            if (n_acc == MAX_COLORS) die("too many colours in one game", NULL);
            a = &acc[n_acc++];
            f64 *keep = a->q;
            i32 cap = a->cap_q;
            memset(a, 0, sizeof *a);
            a->q = keep;
            a->cap_q = cap;
            a->color = color;
        }
        if (has_q) {
            if (a->n_q == a->cap_q) {
                a->cap_q = a->cap_q ? a->cap_q * 2 : 256;
                a->q = xrealloc(a->q, (size_t)a->cap_q * sizeof *a->q);
            }
            a->q[a->n_q++] = q;
        }
        a->errors += is_error;
        for (i32 j = 0; j < n_ranks; j++) a->xe[j] += xe[j];
        a->n++;
        a->loss += actual;
        for (i32 j = 0; j < n_ranks; j++) {
            a->ll[j] += logs[j];
            a->xl[j] += xl[j];
        }
    }
    for (i32 c = 0; c < n_acc; c++) {
        Acc *a = &acc[c];
        f64 mean_loss = a->loss / (f64)a->n;
        i32 order[MAX_RANKS] = {0};   /* weakest rank first: the expected mean loss falls as the rank rises */
        for (i32 j = 0; j < n_ranks; j++) {
            xl[j] = a->xl[j] / (f64)a->n;
            i32 at = j;
            for (; at > 0 && (rank_v[order[at - 1]] > rank_v[j]
                              || (rank_v[order[at - 1]] == rank_v[j] && xl[order[at - 1]] > xl[j])); at--)
                order[at] = order[at - 1];
            order[at] = j;
        }
        if (!n_ranks) die("no rank profiles", NULL);
        f64 xl_rank = (f64)(mean_loss >= xl[order[0]] ? rank_v[order[0]] : rank_v[order[n_ranks - 1]]);
        for (i32 j = 0; j + 1 < n_ranks; j++) {
            f64 v0 = (f64)rank_v[order[j]], e0 = xl[order[j]], v1 = (f64)rank_v[order[j + 1]], e1 = xl[order[j + 1]];
            if (e0 >= mean_loss && mean_loss >= e1 && e0 != e1) {
                xl_rank = v0 + (e0 - mean_loss) / (e0 - e1) * (v1 - v0);
                break;
            }
        }
        text_csv(&game_text, str_of(dict_need(g, "file")));
        text_add(&game_text, ",", 1);
        text_csv(&game_text, a->color);
        text_fmt(&game_text, ",%lld", (long long)a->n);
        for (i32 j = 0; j < n_ranks; j++) text_fmt(&game_text, ",%.4f", a->ll[j]);
        text_fmt(&game_text, ",%.2f", xl_rank);
        text_fmt(&game_text, ",%.3f", mean_loss);
        text_fmt(&game_text, ",%lld", (long long)a->errors);
        for (i32 j = 0; j < n_ranks; j++) text_fmt(&game_text, ",%.3f", a->xe[j]);
        text_fmt(&game_text, ",%d,", a->n_q);
        for (i32 j = 0; j < a->n_q; j++) text_fmt(&game_text, j ? ";%g" : "%g", a->q[j]);
        text_add(&game_text, "\r\n", 2);
        game_count++;
    }
}

static bool try_game(yyjson_val *g) {   /* false: the game raised (fail_msg says what) */
    if (setjmp(game_fail)) return false;
    game_rows(g);
    return true;
}

/* ---- input ---- */

static char *line;   /* the current record's JSON text (rawin's buffer, zero-padded) */

static bool read_line(RawIn *z, size_t *length) {   /* one record (.jsonl.gz line or .grpk record); false at the end */
    if (rawin_next(z, &line, length)) return true;
    if (rawin_damaged(z)) die("cannot read the raw file (cut short or damaged)", NULL);
    return false;
}

static RawIn *open_raw(const char *path) {
    RawIn *z = rawin_open(path);
    if (!z) die("cannot open", path);
    return z;
}

static const char *base_name(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static i32 option_at(i32 n, char **args, const char *name) {   /* args.index(name), -1 when absent */
    for (i32 k = 0; k < n; k++)
        if (strcmp(args[k], name) == 0) return k;
    return -1;
}

static bool is_option(const char *a) {
    return strcmp(a, "--workers") == 0 || strcmp(a, "--moves") == 0 || strcmp(a, "--levels") == 0;
}

static void put_header(Text *t, yyjson_val *profiles, const char *prefix) {
    size_t k, max;
    yyjson_val *prof;
    yyjson_arr_foreach(profiles, k, max, prof) {
        Str name = str_of(prof);
        if (!starts(name, "rank_")) continue;
        static Text field;
        field.n = 0;
        text_add(&field, prefix, strlen(prefix));
        text_add(&field, name.s + 5, name.n - 5);
        text_add(t, ",", 1);
        text_csv(t, (Str){field.s, field.n});
    }
}

int main(int argc, char **argv) {
    i32 n_args = argc - 1, n_files = 0;
    char **args = argv + 1;
    i32 moves_at = option_at(n_args, args, "--moves"), levels_at = option_at(n_args, args, "--levels");
    const char *moves_out = moves_at >= 0 && moves_at + 1 < n_args ? args[moves_at + 1] : "";
    const char *levels_out = levels_at >= 0 && levels_at + 1 < n_args ? args[levels_at + 1] : "";
    char **files = xrealloc(NULL, (size_t)(n_args + 1) * sizeof *files);
    for (i32 k = 1; k < n_args; k++) {
        size_t n = strlen(args[k]);
        bool raw = (n >= 3 && strcmp(args[k] + n - 3, ".gz") == 0) || (n >= 5 && strcmp(args[k] + n - 5, ".grpk") == 0);
        if (raw && !is_option(args[k - 1])) files[n_files++] = args[k];
    }
    if (!n_files) {
        printf("engine_rank OUT.csv RAW.jsonl.gz [RAW.jsonl.gz ...] [--moves OUT_MOVES.csv.gz] [--levels OUT_LEVELS.csv]"
               " [--workers N]\n");
        return 2;
    }

    /* the columns: the rank profiles of the first game of the first file */
    size_t length;
    Text head = {0};
    RawIn *z = rawin_open_peek(files[0]);   /* a look only: the game is still read (and counted) below */
    if (!z) die("cannot open", files[0]);
    read_line(z, &length);
    /* the parse below works in place on rawin's buffer: parse before closing, as the text is freed with it */
    yyjson_doc *doc = yyjson_read_opts(line, length, YYJSON_READ_INSITU | YYJSON_READ_ALLOW_INF_AND_NAN, NULL, NULL);
    yyjson_val *profiles = doc ? dict_get(yyjson_doc_get_root(doc), "profiles") : NULL;
    if (!profiles) die("no profiles in the first game of", files[0]);

    FILE *out = fopen(args[0], "wb");
    if (!out) die("cannot write", args[0]);
    text_add(&head, "file,color,positions", 20);
    put_header(&head, profiles, "ll_");
    text_add(&head, ",xl_rank,mean_loss,errors", 25);
    put_header(&head, profiles, "xe_");
    text_add(&head, ",informative,qualities\r\n", 24);
    fwrite(head.s, 1, head.n, out);
    if (*levels_out) {
        levels_file = fopen(levels_out, "wb");
        if (!levels_file) die("cannot write", levels_out);
        fputs(phases_by_length() ? "file,color,move,level,game_moves\r\n" : "file,color,move,level\r\n", levels_file);
    }
    if (*moves_out) {
        moves_file = gzopen(moves_out, "wb9");
        if (!moves_file) die("cannot write", moves_out);
        head.n = 0;
        text_add(&head, "file,color,move", 15);
        put_header(&head, profiles, "ll_");
        text_add(&head, ",error", 6);
        put_header(&head, profiles, "xe_");
        text_add(&head, ",quality\r\n", 10);
        gzwrite(moves_file, head.s, (unsigned)head.n);
    }
    yyjson_doc_free(doc);
    rawin_close(z);   /* only now: the document was parsed in place in its buffer */

    i64 n_rows = 0, n_skipped = 0;
    Text skipped = {0};   /* the first five, as Python prints them */
    for (i32 f = 0; f < n_files; f++) {
        z = open_raw(files[f]);
        while (read_line(z, &length)) {
            yyjson_read_err err;
            doc = yyjson_read_opts(line, length, YYJSON_READ_INSITU | YYJSON_READ_ALLOW_INF_AND_NAN, NULL, &err);
            bool ok = doc != NULL;
            if (!ok) snprintf(fail_msg, sizeof fail_msg, "invalid JSON (%s)", err.msg);
            else ok = try_game(yyjson_doc_get_root(doc));
            if (ok) {
                fwrite(game_text.s, 1, game_text.n, out);
                n_rows += game_count;
            } else {
                if (n_skipped < 5) {
                    const char *name = base_name(files[f]);
                    text_add(&skipped, n_skipped ? "; " : ": ", 2);
                    text_add(&skipped, name, strlen(name));
                    text_add(&skipped, ": ", 2);
                    text_add(&skipped, fail_msg, strlen(fail_msg));
                }
                n_skipped++;
            }
            yyjson_doc_free(doc);
        }
        rawin_close(z);
    }
    if (fclose(out) != 0) die("cannot write", args[0]);
    if (levels_file && fclose(levels_file) != 0) die("cannot write", levels_out);
    if (moves_file && gzclose(moves_file) != Z_OK) die("cannot write", moves_out);
    printf("engine rank: %lld player results from %d raw files -> %s; %lld games skipped%.*s%s\n", (long long)n_rows,
           n_files, args[0], (long long)n_skipped, (int)skipped.n, skipped.s ? skipped.s : "", n_skipped > 5 ? " ..." : "");
    return 0;
}
