/* ai_scores: engine-likeness scores per player-game from saved raw analysis, in C. The same two tables as
 * the earlier Python implementation (archived), byte for byte, and the same summary line.
 *
 *   ai_scores OUT.csv RAW.jsonl.gz [RAW.jsonl.gz ...] [--moves MOVES.csv] [--temperature 1.0] [--floor 0.05]
 *
 * OUT.csv: one row per player-game. --moves: one row per analysed move with everything behind it. Thresholds:
 * GORANK_ERROR (an error: the move lost that many points, default 2) and GORANK_DIFFICULTY (a 9d errs at that loss,
 * default GORANK_ERROR).
 *
 * The raw files are read as a stream, one game (one line) in memory at a time. Numbers are written the way Python
 * writes them (round() then repr()); sums follow Python 3.12's sum() (compensated, Neumaier).
 * Build: make (or gcc -O2 -std=c17 -I<yyjson src> -o ai_scores src/ai_scores.c <yyjson src>/yyjson.c -lz -lm)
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

#define MAXN 25                 /* the largest board (columns A..Z without I) */
#define POINTS (MAXN * MAXN)
#define DECIDED_LEAD 30.0       /* points: beyond this lead the position counts as decided (evidence only) */
#define MIN_LOSS_VISITS 4       /* a candidate's loss counts only with at least this many visits */
#define MIN_COVERAGE 0.8        /* P(error) needs reliable losses for >= 80 % of the 9d profile's probability */
#define MATCH_MOVES 361
#define MATCH_PERCENT 20.0
#define LIKED_PERCENT 10.0
#define AREA_LINE 4
#define SETTLED 85
#define LOW_VALUE_LOSS 1.0
#define FORCE_DIST 2
#define FORCE_TENUKI_LOSS 3.0
#define FORCE_ERROR 2.0
#define DIFF_REFS 4
#define MIN_MOVES 10            /* a player-game needs this many counted moves */
#define FIRST_COUNTED 40        /* AI-use evidence leaves out moves 1-40 */

enum { EMPTY, BLACK, WHITE, EDGE };

static const char COLS19[] = "ABCDEFGHJKLMNOPQRST";
static const char COLS25[] = "ABCDEFGHJKLMNOPQRSTUVWXYZ";
static const i64 DIFF_REF_RANKS[DIFF_REFS] = {1, 5, 7, 9};   /* 1d, 5d, 7d, 9d */

static f64 error_points = 2.0, diff_tau = 2.0, temperature = 1.0, prob_floor = 0.05;
static bool diff_winrate;   /* GORANK_DIFFICULTY_UNIT=winrate: difficulty from win-rate loss (GORANK_DIFFICULTY_WR, default 0.025) */

static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("ai_scores: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

static void *xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) die("out of memory");
    return p;
}

/* ---- a game that cannot be read is skipped, as the Python skips on ValueError / KeyError ---- */

static jmp_buf game_jump;
static char game_error[256];

static void fail_game(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(game_error, sizeof game_error, fmt, ap);
    va_end(ap);
    longjmp(game_jump, 1);
}

/* ---- memory of one game: freed as a whole ---- */

typedef struct { char **blocks; size_t *sizes; i32 n, cap; size_t used; } Arena;
static Arena arena;

static void *arena_alloc(size_t size) {   /* zeroed */
    size = (size + 15) & ~(size_t)15;
    if (arena.n == 0 || arena.used + size > arena.sizes[arena.n - 1]) {
        size_t block = size > ((size_t)1 << 20) ? size : (size_t)1 << 20;
        if (arena.n == arena.cap) {
            arena.cap = arena.cap ? arena.cap * 2 : 16;
            arena.blocks = xrealloc(arena.blocks, (size_t)arena.cap * sizeof *arena.blocks);
            arena.sizes = xrealloc(arena.sizes, (size_t)arena.cap * sizeof *arena.sizes);
        }
        arena.blocks[arena.n] = xrealloc(NULL, block);
        arena.sizes[arena.n++] = block;
        arena.used = 0;
    }
    void *p = arena.blocks[arena.n - 1] + arena.used;
    arena.used += size;
    memset(p, 0, size);
    return p;
}

static void arena_reset(void) {
    for (i32 k = 0; k < arena.n; k++) free(arena.blocks[k]);
    arena.n = 0;
    arena.used = 0;
}

/* ---- text buffers ---- */

typedef struct { char *data; size_t n, cap; } Buf;

static void buf_room(Buf *b, size_t more) {
    if (b->n + more + 1 <= b->cap) return;
    while (b->n + more + 1 > b->cap) b->cap = b->cap ? b->cap * 2 : 4096;
    b->data = xrealloc(b->data, b->cap);
}

static void buf_add(Buf *b, const char *s, size_t n) {
    buf_room(b, n);
    memcpy(b->data + b->n, s, n);
    b->n += n;
}

static void buf_puts(Buf *b, const char *s) { buf_add(b, s, strlen(s)); }
static void buf_char(Buf *b, char c) { buf_add(b, &c, 1); }

static void buf_int(Buf *b, i64 x) {
    char text[32];
    snprintf(text, sizeof text, "%lld", (long long)x);
    buf_puts(b, text);
}

/* A CSV field as Python's csv writer quotes it: only when it holds a comma, a quote or a line break. */
static void buf_csv_n(Buf *b, const char *s, size_t n) {
    bool quote = false;
    for (size_t k = 0; k < n; k++)
        if (s[k] == ',' || s[k] == '"' || s[k] == '\r' || s[k] == '\n') quote = true;
    if (!quote) { buf_add(b, s, n); return; }
    buf_char(b, '"');
    for (size_t k = 0; k < n; k++) {
        if (s[k] == '"') buf_char(b, '"');
        buf_char(b, s[k]);
    }
    buf_char(b, '"');
}

static void buf_csv(Buf *b, const char *s) {
    if (s) buf_csv_n(b, s, strlen(s));
}

/* ---- numbers as Python writes them ---- */

/* round(x, digits): the double nearest to x written with that many decimals (both are correctly rounded). */
static f64 py_round(f64 x, i32 digits) {
    char text[400];
    if (!isfinite(x)) return x;
    snprintf(text, sizeof text, "%.*f", digits, x);
    return strtod(text, NULL);
}

/* repr(x): the shortest digits that read back as x; exponent form below 1e-4 and from 1e16. */
static void buf_float(Buf *b, f64 x) {
    char text[400];
    if (isnan(x)) { buf_puts(b, "nan"); return; }
    if (isinf(x)) { buf_puts(b, x < 0 ? "-inf" : "inf"); return; }
    if (x == 0) { buf_puts(b, signbit(x) ? "-0.0" : "0.0"); return; }
    i32 digits = 0;
    for (;; digits++) {
        snprintf(text, sizeof text, "%.*e", digits, x);
        if (digits == 16 || strtod(text, NULL) == x) break;
    }
    i32 exponent = atoi(strchr(text, 'e') + 1);
    if (exponent < -4 || exponent >= 16) { buf_puts(b, text); return; }
    i32 decimals = digits - exponent;
    snprintf(text, sizeof text, "%.*f", decimals < 1 ? 1 : decimals, x);
    buf_puts(b, text);
}

static void buf_round(Buf *b, f64 x, i32 digits) { buf_float(b, py_round(x, digits)); }

/* A JSON number: Python keeps integers as int, and round(int, n) prints without a decimal point. */
typedef struct { f64 v; bool is_int; } Num;

static void buf_round_num(Buf *b, Num x, i32 digits) {
    if (x.is_int) buf_int(b, (i64)x.v);
    else buf_round(b, x.v, digits);
}

/* Python 3.12's sum(): integers add exactly until the first float, floats add compensated (Neumaier), an integer
 * among floats adds plainly. */
typedef struct { bool is_float; i64 i; f64 f, c; } PySum;

static void sum_add(PySum *s, Num x) {
    if (x.is_int) {
        if (s->is_float) s->f += x.v;
        else s->i += (i64)x.v;
        return;
    }
    if (!s->is_float) { s->is_float = true; s->f = (f64)s->i + x.v; return; }
    f64 t = s->f + x.v;
    if (fabs(s->f) >= fabs(x.v)) s->c += (s->f - t) + x.v;
    else s->c += (x.v - t) + s->f;
    s->f = t;
}

static void sum_float(PySum *s, f64 x) { sum_add(s, (Num){x, false}); }

static f64 sum_value(const PySum *s) {
    if (!s->is_float) return (f64)s->i;
    return s->c != 0 && isfinite(s->c) ? s->f + s->c : s->f;
}

/* The compiler must not fold libm calls on constants: its results are correctly rounded, glibc's need not be. */
static f64 runtime(f64 x) {
    volatile f64 v = x;
    return v;
}

/* ---- JSON helpers ---- */

static bool num_of(yyjson_val *v, Num *out) {   /* false: missing or null */
    if (!v || yyjson_is_null(v)) return false;
    if (yyjson_is_real(v)) { *out = (Num){yyjson_get_real(v), false}; return true; }
    if (yyjson_is_uint(v)) { *out = (Num){(f64)yyjson_get_uint(v), true}; return true; }
    if (yyjson_is_sint(v)) { *out = (Num){(f64)yyjson_get_sint(v), true}; return true; }
    if (yyjson_is_bool(v)) { *out = (Num){yyjson_get_bool(v) ? 1.0 : 0.0, true}; return true; }
    die("a number was expected in the raw analysis");
    return false;
}

static f64 num_or_zero(yyjson_val *v) {   /* Python's `x or 0.0` */
    Num n;
    return num_of(v, &n) ? n.v : 0.0;
}

static i64 index_of(yyjson_val *v) {   /* a board index; -1 when it is not a whole number */
    if (yyjson_is_int(v)) return yyjson_get_sint(v);
    if (yyjson_is_real(v) && yyjson_get_real(v) == floor(yyjson_get_real(v)) && fabs(yyjson_get_real(v)) < 1e9)
        return (i64)yyjson_get_real(v);
    return -1;
}

static const char *str_or_null(yyjson_val *v) { return yyjson_is_str(v) ? yyjson_get_str(v) : NULL; }

/* ---- text helpers ---- */

static bool truthy(const char *s) { return s && *s; }

static bool is_pass(const char *s) {   /* s.lower() == "pass" */
    return s && (s[0] | 32) == 'p' && (s[1] | 32) == 'a' && (s[2] | 32) == 's' && (s[3] | 32) == 's' && !s[4];
}

static bool same(const char *a, const char *b) { return a && b ? strcmp(a, b) == 0 : a == b; }

static bool py_space(u32 c) {
    return (c >= 9 && c <= 13) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680
        || (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

static i32 utf8_decode(const char *s, u32 *out) {   /* code points; out has room for strlen(s) */
    i32 n = 0;
    for (const unsigned char *c = (const unsigned char *)s; *c;) {
        if (*c < 0x80) out[n++] = *c++;
        else if (*c >= 0xF0 && c[1] && c[2] && c[3]) {
            out[n++] = ((u32)(*c & 0x07) << 18) | ((u32)(c[1] & 0x3F) << 12) | ((u32)(c[2] & 0x3F) << 6) | (c[3] & 0x3F);
            c += 4;
        } else if (*c >= 0xE0 && c[1] && c[2]) {
            out[n++] = ((u32)(*c & 0x0F) << 12) | ((u32)(c[1] & 0x3F) << 6) | (c[2] & 0x3F);
            c += 3;
        } else if (*c >= 0xC0 && c[1]) {
            out[n++] = ((u32)(*c & 0x1F) << 6) | (c[1] & 0x3F);
            c += 2;
        } else out[n++] = *c++;
    }
    return n;
}

static size_t utf8_prefix(const char *s, i32 chars) {   /* bytes of the first `chars` code points */
    size_t n = 0;
    while (s[n] && chars > 0) {
        n++;
        while (((unsigned char)s[n] & 0xC0) == 0x80) n++;
        chars--;
    }
    return n;
}

/* A rank as a number: 1 - n for kyu, n for dan, 9 for a professional (or no unit); false when it is not a rank.
 * Fox writes 10级 = 10k, 9段 = 9d. Follows the Python to the letter (digits anywhere, the unit read at the
 * position after as many characters as there are digits). */
static bool rank_value(const char *text, i64 *out) {
    if (!text) text = "";
    u32 *t = arena_alloc((strlen(text) + 1) * sizeof *t);
    i32 n = utf8_decode(text, t), from = 0, digits = 0;
    bool question = false;
    i64 value = 0;
    while (from < n && py_space(t[from])) from++;
    while (n > from && py_space(t[n - 1])) n--;
    t += from;
    n -= from;
    for (i32 k = 0; k < n; k++) {
        if (t[k] == 0x7EA7) t[k] = 'k';                  /* 级 */
        else if (t[k] == 0x6BB5) t[k] = 'd';             /* 段 */
        else if (t[k] >= 'A' && t[k] <= 'Z') t[k] += 32;
        else if (t[k] == 0x212A) t[k] = 'k';             /* the Kelvin sign lowers to k */
        if (t[k] >= 0xFF10 && t[k] <= 0xFF19) t[k] = '0' + (t[k] - 0xFF10);   /* full-width digits */
        if (t[k] == '?') question = true;
        if (t[k] >= '0' && t[k] <= '9') {
            digits++;
            if (value < 100000000000000LL) value = value * 10 + (i64)(t[k] - '0');
        }
    }
    i32 at = digits;
    while (at < n && py_space(t[at])) at++;
    u32 unit = at < n ? t[at] : 0;
    if (!digits || question || (unit && unit != 'k' && unit != 'd' && unit != 'p')) return false;
    *out = unit == 'k' ? 1 - value : unit == 'd' ? value : 9;
    return true;
}

static bool parse_int(const char *s, i64 *out) {   /* int(s); false where Python raises ValueError */
    const char *c = s;
    bool negative = false;
    i64 value = 0;
    i32 digits = 0;
    while (*c == ' ' || (*c >= 9 && *c <= 13)) c++;
    if (*c == '+' || *c == '-') negative = *c++ == '-';
    for (; (*c >= '0' && *c <= '9') || (*c == '_' && digits && c[1] >= '0' && c[1] <= '9'); c++) {
        if (*c == '_') continue;
        if (value < 100000000000000LL) value = value * 10 + (*c - '0');
        digits++;
    }
    while (*c == ' ' || (*c >= 9 && *c <= 13)) c++;
    if (!digits || *c) return false;
    *out = negative ? -value : value;
    return true;
}

static i64 py_int(const char *s) {   /* int(s), or the game is skipped */
    i64 value = 0;
    if (!parse_int(s, &value)) fail_game("invalid literal for int() with base 10: '%s'", s);
    return value;
}

static i32 column(const char *move, const char *cols) {   /* cols.index(move[0].upper()) */
    char c = move[0];
    if (c >= 'a' && c <= 'z') c = (char)(c - 32);
    const char *at = c ? strchr(cols, c) : NULL;
    if (!at) fail_game("substring not found");
    return (i32)(at - cols);
}

static void xy(const char *move, i32 size, i64 *x, i64 *y) {   /* ai_scores._xy: 25 columns, any row */
    *x = column(move, COLS25);
    *y = size - py_int(move + 1);
}

static i64 gtp_index(const char *move, i32 size) {
    if (!truthy(move) || is_pass(move)) return (i64)size * size;
    i64 x, y;
    xy(move, size, &x, &y);
    return y * size + x;
}

/* ---- a small Go board: replay with captures, groups and their liberties ---- */

typedef struct { i32 size; unsigned char at[POINTS]; } Board;

static i32 neighbours(const Board *b, i32 p, i32 out[4]) {
    i32 n = 0, x = p % b->size, y = p / b->size;
    if (x > 0) out[n++] = p - 1;
    if (x + 1 < b->size) out[n++] = p + 1;
    if (y > 0) out[n++] = p - b->size;
    if (y + 1 < b->size) out[n++] = p + b->size;
    return n;
}

/* The group at p: mark[] gets 1 on its stones and 2 on its liberties. Returns the number of liberties. */
static i32 board_group(const Board *b, i32 p, unsigned char *mark) {
    i32 todo[POINTS], n_todo = 0, libs = 0, color = b->at[p];
    memset(mark, 0, (size_t)(b->size * b->size));
    if (color == EMPTY) return 0;
    mark[p] = 1;
    todo[n_todo++] = p;
    while (n_todo) {
        i32 near[4], n = neighbours(b, todo[--n_todo], near);
        for (i32 k = 0; k < n; k++) {
            i32 q = near[k];
            if (b->at[q] == EMPTY) {
                if (!mark[q]) { mark[q] = 2; libs++; }
            } else if (b->at[q] == color && !mark[q]) {
                mark[q] = 1;
                todo[n_todo++] = q;
            }
        }
    }
    return libs;
}

/* Plays a stone; returns the number of captured stones. Suicide removes the own group. */
static i32 board_play(Board *b, i32 color, i32 p) {
    unsigned char mark[POINTS], captured[POINTS];
    i32 near[4], n, count = 0, points = b->size * b->size, other = color == BLACK ? WHITE : BLACK;
    memset(captured, 0, (size_t)points);
    b->at[p] = (unsigned char)color;
    n = neighbours(b, p, near);
    for (i32 k = 0; k < n; k++)
        if (b->at[near[k]] == other && board_group(b, near[k], mark) == 0)
            for (i32 q = 0; q < points; q++)
                if (mark[q] == 1) captured[q] = 1;
    for (i32 q = 0; q < points; q++)
        if (captured[q]) { b->at[q] = EMPTY; count++; }
    if (board_group(b, p, mark) == 0)
        for (i32 q = 0; q < points; q++)
            if (mark[q] == 1) b->at[q] = EMPTY;
    return count;
}

/* board.from_gtp: false for a pass; 19 columns. */
static bool board_point(const char *move, i32 size, i32 *x, i32 *y) {
    if (!truthy(move) || is_pass(move)) return false;
    i64 col = column(move, COLS19), row = size - py_int(move + 1);
    if (col >= size || row < 0 || row >= size) die("a move off the board (%s): not supported", move);
    *x = (i32)col;
    *y = (i32)row;
    return true;
}

/* ---- named shapes of a move: the tags as bits, the lowest bit is the primary shape ---- */

enum { TAG_CAPTURE, TAG_ATARI, TAG_CONNECT, TAG_CUT, TAG_WEDGE, TAG_CROSSCUT, TAG_EMPTY_TRIANGLE, TAG_HANE,
       TAG_TIGERS_MOUTH, TAG_BAMBOO_JOINT, TAG_EXTEND, TAG_ATTACH, TAG_PEEP, TAG_KOSUMI, TAG_ONE_POINT_JUMP,
       TAG_KNIGHTS_MOVE, TAG_TWO_POINT_JUMP, TAG_LARGE_KNIGHT, TAG_33_INVASION, TAG_APPROACH, TAG_OPEN, TAGS };

static const char *TAG_NAMES[TAGS] = {"capture", "atari", "connect", "cut", "wedge", "crosscut", "empty triangle",
    "hane", "tiger's mouth", "bamboo joint", "extend", "attach", "peep", "kosumi", "one-point jump", "knight's move",
    "two-point jump", "large knight", "3-3 invasion", "approach", "open"};

static const i32 ORTH[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
static const i32 DIAG[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
static const i32 KNIGHT[8][2] = {{1, 2}, {1, -2}, {-1, 2}, {-1, -2}, {2, 1}, {2, -1}, {-2, 1}, {-2, -1}};
static const i32 LARGE_KNIGHT[8][2] = {{1, 3}, {1, -3}, {-1, 3}, {-1, -3}, {3, 1}, {3, -1}, {-3, 1}, {-3, -1}};

static i32 at(const Board *b, i32 x, i32 y) {
    return x >= 0 && x < b->size && y >= 0 && y < b->size ? b->at[y * b->size + x] : EDGE;
}

static u32 shape_tags(const Board *b, i32 color, i32 px, i32 py) {
    static Board after;
    unsigned char mark[POINTS];
    i32 size = b->size, opp = color == BLACK ? WHITE : BLACK, p = py * size + px;
    u32 tags = 0;
#define TAG(t) (tags |= 1u << (t))
#define HAS(t) ((tags >> (t)) & 1u)
#define AT(dx, dy) at(b, px + (dx), py + (dy))
    /* the move itself: captures, ataris, connections */
    after = *b;
    if (board_play(&after, color, p)) TAG(TAG_CAPTURE);
    for (i32 k = 0; k < 4; k++) {
        i32 x = px + ORTH[k][0], y = py + ORTH[k][1];
        if (at(&after, x, y) == opp && board_group(&after, y * size + x, mark) == 1) TAG(TAG_ATARI);
    }
    bool orth_own[4], orth_opp[4], any_own = false, any_opp = false;
    i32 own_groups = 0;
    unsigned char own_mark[4][POINTS];
    for (i32 k = 0; k < 4; k++) {
        i32 x = px + ORTH[k][0], y = py + ORTH[k][1], c = at(b, x, y);
        orth_own[k] = c == color;
        orth_opp[k] = c == opp;
        any_own |= orth_own[k];
        any_opp |= orth_opp[k];
        if (!orth_own[k]) continue;
        bool seen = false;   /* already one of the groups counted */
        for (i32 j = 0; j < own_groups; j++) seen |= own_mark[j][y * size + x] == 1;
        if (!seen) board_group(b, y * size + x, own_mark[own_groups++]);
    }
    if (own_groups >= 2) TAG(TAG_CONNECT);
    /* cut: two opponent stones touching the move, diagonal to each other, not already one group */
    for (i32 a = 0; a < 2; a++)
        for (i32 c = 2; c < 4; c++)
            if (orth_opp[a] && orth_opp[c]) {
                board_group(b, (py + ORTH[a][1]) * size + px + ORTH[a][0], mark);
                if (mark[(py + ORTH[c][1]) * size + px + ORTH[c][0]] != 1) TAG(TAG_CUT);
            }
    /* wedge: between two opponent stones on a line */
    if ((AT(1, 0) == opp && AT(-1, 0) == opp) || (AT(0, 1) == opp && AT(0, -1) == opp)) TAG(TAG_WEDGE);
    for (i32 k = 0; k < 4; k++) {
        i32 dx = DIAG[k][0], dy = DIAG[k][1], a = AT(dx, 0), c = AT(0, dy), d = AT(dx, dy);
        /* crosscut: a 2x2 with own stones on one diagonal and opponent on the other, the move one of them */
        if ((d == color && a == opp && c == opp) || (d == opp && ((a == opp && c == color) || (a == color && c == opp))))
            TAG(TAG_CROSSCUT);
        /* empty triangle: the move and two own stones make an L in a 2x2 square, the fourth point empty */
        if ((a == color) + (c == color) + (d == color) == 2 && (a == EMPTY) + (c == EMPTY) + (d == EMPTY) == 1)
            TAG(TAG_EMPTY_TRIANGLE);
        /* hane: diagonal to an own stone, touching the opponent stone that touches it */
        if (d == color && (a == opp || c == opp)) TAG(TAG_HANE);
    }
    /* tiger's mouth: an empty point next to the move touched by two other own stones */
    for (i32 k = 0; k < 4; k++) {
        i32 qx = px + ORTH[k][0], qy = py + ORTH[k][1], others = 0;
        if (at(b, qx, qy) != EMPTY) continue;
        for (i32 e = 0; e < 4; e++) {
            i32 rx = qx + ORTH[e][0], ry = qy + ORTH[e][1];
            if ((rx != px || ry != py) && at(b, rx, ry) == color) others++;
        }
        if (others >= 2) TAG(TAG_TIGERS_MOUTH);
    }
    /* bamboo joint: two parallel own pairs, one line apart, the move one of the four */
    for (i32 k = 0; k < 4; k++)
        for (i32 s = 1; s >= -1; s -= 2) {
            i32 dx = ORTH[k][0], dy = ORTH[k][1], ex = dy * s, ey = dx * s;
            if (AT(ex, ey) == color && AT(2 * dx, 2 * dy) == color && AT(ex + 2 * dx, ey + 2 * dy) == color
                && AT(dx, dy) == EMPTY && AT(ex + dx, ey + dy) == EMPTY)
                TAG(TAG_BAMBOO_JOINT);
        }
    if (any_own && !HAS(TAG_CONNECT) && !HAS(TAG_EMPTY_TRIANGLE) && !HAS(TAG_BAMBOO_JOINT)) TAG(TAG_EXTEND);
    if (any_opp && !any_own && !HAS(TAG_CUT) && !HAS(TAG_WEDGE) && !HAS(TAG_CROSSCUT) && !HAS(TAG_HANE))
        TAG(TAG_ATTACH);
    /* peep: touching an empty cutting point of the opponent (its first two opponent neighbours, other than the
     * move, belong to different groups) */
    for (i32 k = 0; k < 4; k++) {
        i32 qx = px + ORTH[k][0], qy = py + ORTH[k][1], found = 0, first = 0, second = 0;
        if (at(b, qx, qy) != EMPTY) continue;
        for (i32 e = 0; e < 4 && found < 2; e++) {
            i32 rx = qx + ORTH[e][0], ry = qy + ORTH[e][1];
            if ((rx == px && ry == py) || at(b, rx, ry) != opp) continue;
            if (found++ == 0) first = ry * size + rx;
            else second = ry * size + rx;
        }
        if (found < 2) continue;
        board_group(b, first, mark);
        if (mark[second] != 1) TAG(TAG_PEEP);
    }
    bool touching = any_own || any_opp;
    if (!touching) {
        for (i32 k = 0; k < 4; k++) {
            i32 dx = DIAG[k][0], dy = DIAG[k][1];
            if (AT(dx, dy) == color && AT(dx, 0) == EMPTY && AT(0, dy) == EMPTY) TAG(TAG_KOSUMI);
        }
        for (i32 k = 0; k < 4; k++) {
            i32 dx = ORTH[k][0], dy = ORTH[k][1];
            if (AT(2 * dx, 2 * dy) == color && AT(dx, dy) == EMPTY) TAG(TAG_ONE_POINT_JUMP);
            if (AT(3 * dx, 3 * dy) == color && AT(dx, dy) == EMPTY && AT(2 * dx, 2 * dy) == EMPTY)
                TAG(TAG_TWO_POINT_JUMP);
        }
        for (i32 k = 0; k < 8; k++) {
            if (AT(KNIGHT[k][0], KNIGHT[k][1]) == color) TAG(TAG_KNIGHTS_MOVE);
            if (AT(LARGE_KNIGHT[k][0], LARGE_KNIGHT[k][1]) == color) TAG(TAG_LARGE_KNIGHT);
        }
    }
    /* 3-3 invasion: the 3-3 point of a corner whose 4-4 point holds an opponent stone */
    if (size >= 13 && (px == 2 || px == size - 3) && (py == 2 || py == size - 3)) {
        i32 hx = px + (px < size / 2 ? 1 : -1), hy = py + (py < size / 2 ? 1 : -1);
        if (at(b, hx, hy) == opp) TAG(TAG_33_INVASION);
    }
    if (!touching && !HAS(TAG_KOSUMI) && !HAS(TAG_ONE_POINT_JUMP) && !HAS(TAG_KNIGHTS_MOVE)
        && !HAS(TAG_TWO_POINT_JUMP) && !HAS(TAG_LARGE_KNIGHT)) {
        bool near_opp = false;
        for (i32 k = 0; k < 8; k++)
            near_opp |= AT(KNIGHT[k][0], KNIGHT[k][1]) == opp || AT(LARGE_KNIGHT[k][0], LARGE_KNIGHT[k][1]) == opp;
        for (i32 k = 0; k < 4; k++)
            near_opp |= AT(2 * ORTH[k][0], 2 * ORTH[k][1]) == opp || AT(3 * ORTH[k][0], 3 * ORTH[k][1]) == opp
                || AT(DIAG[k][0], DIAG[k][1]) == opp;
        TAG(near_opp ? TAG_APPROACH : TAG_OPEN);
    }
#undef TAG
#undef HAS
#undef AT
    return tags;
}

static const char *first_tag(u32 tags) {
    for (i32 k = 0; k < TAGS; k++)
        if ((tags >> k) & 1u) return TAG_NAMES[k];
    return "";
}

/* ---- one game of the raw analysis ---- */

typedef struct { i32 color; const char *gtp; } Move;   /* gtp NULL: no move text */

typedef struct {
    yyjson_val *obj;        /* NULL: no analysis at this turn */
    bool parsed;
    yyjson_val *moves_val;
    i32 n;                  /* candidates */
    const char **name;
    f64 *lead;              /* scoreLead (Black's side), 0 when missing */
    f64 *wr;                /* winrate (Black's side), NAN when missing (difficulty in win rate) */
    i64 *visits;
    i32 *last;              /* the last candidate with the same name (a dict keeps the last value) */
    bool *first;            /* the first candidate with this name */
} Eng;

typedef struct {
    const char *file;
    i32 size;
    yyjson_val *root;
    i32 n_moves, n_setup, n_profiles, n_turns, n_slots;
    Move *moves, *setup;
    const char **profiles;
    i64 *turns;
    Eng *engine;                   /* by turn */
    yyjson_val **human, **cands;   /* by turn; human: a non-empty array or NULL */
    unsigned char *boards;         /* positions before each move, made at the first use */
    /* the stones' points for the symmetry test, made at the first use */
    bool points_ready, setup_bad;
    i64 *move_x, *move_y, *setup_x, *setup_y;
    unsigned char *move_state, *setup_state;   /* 0 no stone, 1 a point, 2 unreadable */
    i32 first_bad_move;
    /* scratch by board index */
    i32 n_index;
    Num *policy;
    f64 *loss_at;
    i64 *policy_stamp, *loss_stamp;
} Game;

static i64 stamp;   /* marks the scratch entries of the current use */

static i32 color_of(const char *text) {
    return !text ? 0 : strcmp(text, "B") == 0 ? BLACK : strcmp(text, "W") == 0 ? WHITE : 0;
}

static i32 turn_of_key(const char *key, i32 limit) {   /* the turn t with str(t) == key, or -1 */
    i64 t = 0;
    if (!*key || (key[0] == '0' && key[1])) return -1;
    for (const char *c = key; *c; c++) {
        if (*c < '0' || *c > '9') return -1;
        t = t * 10 + (*c - '0');
        if (t >= limit) return -1;
    }
    return (i32)t;
}

static Move *load_moves(yyjson_val *list, i32 *count) {
    size_t idx, max;
    yyjson_val *item;
    i32 n = (i32)yyjson_arr_size(list);
    Move *moves = arena_alloc((size_t)(n + 1) * sizeof *moves);
    yyjson_arr_foreach(list, idx, max, item) {
        if (!yyjson_is_arr(item) || yyjson_arr_size(item) != 2) fail_game("a move is not a [colour, point] pair");
        moves[idx].color = color_of(str_or_null(yyjson_arr_get(item, 0)));
        moves[idx].gtp = str_or_null(yyjson_arr_get(item, 1));
    }
    *count = n;
    return moves;
}

static yyjson_val *need(yyjson_val *obj, const char *key) {
    yyjson_val *v = yyjson_obj_get(obj, key);
    if (!v) fail_game("'%s'", key);
    return v;
}

static void game_load(Game *g, yyjson_val *doc) {
    size_t idx, max;
    yyjson_val *key, *val, *item;
    memset(g, 0, sizeof *g);
    if (!yyjson_is_obj(doc)) die("a line of the raw analysis is not an object");
    g->size = (i32)yyjson_get_int(need(doc, "size"));
    if (g->size < 1 || g->size > MAXN) die("board size %d: not supported", g->size);
    yyjson_val *profiles = need(doc, "profiles");
    g->n_profiles = (i32)yyjson_arr_size(profiles);
    g->profiles = arena_alloc((size_t)(g->n_profiles + 1) * sizeof *g->profiles);
    yyjson_arr_foreach(profiles, idx, max, item) {
        g->profiles[idx] = str_or_null(item);
        if (!g->profiles[idx]) die("a profile name is not text");
    }
    g->root = need(doc, "root");
    g->moves = load_moves(need(doc, "moves"), &g->n_moves);
    yyjson_val *setup = yyjson_obj_get(doc, "setup");
    g->setup = load_moves(setup, &g->n_setup);
    g->n_slots = g->n_moves + 3;
    g->engine = arena_alloc((size_t)g->n_slots * sizeof *g->engine);
    g->human = arena_alloc((size_t)g->n_slots * sizeof *g->human);
    g->cands = arena_alloc((size_t)g->n_slots * sizeof *g->cands);
    yyjson_val *engine = need(doc, "engine"), *human = need(doc, "human"), *cands = yyjson_obj_get(doc, "candidates");
    yyjson_obj_foreach(engine, idx, max, key, val) {
        i32 t = turn_of_key(yyjson_get_str(key), g->n_slots);
        if (t >= 0) g->engine[t].obj = yyjson_is_obj(val) && yyjson_obj_size(val) ? val : NULL;
    }
    yyjson_obj_foreach(human, idx, max, key, val) {
        i32 t = turn_of_key(yyjson_get_str(key), g->n_slots);
        if (t >= 0) g->human[t] = yyjson_is_arr(val) && yyjson_arr_size(val) ? val : NULL;
    }
    yyjson_obj_foreach(cands, idx, max, key, val) {
        i32 t = turn_of_key(yyjson_get_str(key), g->n_slots);
        if (t >= 0) g->cands[t] = yyjson_is_arr(val) ? val : NULL;
    }
    yyjson_val *turns = need(doc, "turns");
    g->n_turns = (i32)yyjson_arr_size(turns);
    g->turns = arena_alloc((size_t)(g->n_turns + 1) * sizeof *g->turns);
    yyjson_arr_foreach(turns, idx, max, item) {
        g->turns[idx] = yyjson_get_sint(item);
        if (!yyjson_is_int(item) || g->turns[idx] < 0 || g->turns[idx] >= g->n_moves)
            die("a turn outside the game: not supported");
    }
    g->file = str_or_null(need(doc, "file"));
    g->n_index = g->size * g->size + 1;
    g->policy = arena_alloc((size_t)g->n_index * sizeof *g->policy);
    g->loss_at = arena_alloc((size_t)g->n_index * sizeof *g->loss_at);
    g->policy_stamp = arena_alloc((size_t)g->n_index * sizeof *g->policy_stamp);
    g->loss_stamp = arena_alloc((size_t)g->n_index * sizeof *g->loss_stamp);
}

/* The analysis at turn t, or NULL (missing or empty: Python's falsy). */
static Eng *eng_at(Game *g, i64 t) {
    if (t < 0 || t >= g->n_slots || !g->engine[t].obj) return NULL;
    Eng *e = &g->engine[t];
    if (e->parsed) return e;
    e->parsed = true;
    e->moves_val = yyjson_obj_get(e->obj, "moves");
    i32 n = (i32)yyjson_arr_size(e->moves_val);
    size_t idx, max;
    yyjson_val *m;
    e->name = arena_alloc((size_t)(n + 1) * sizeof *e->name);
    e->lead = arena_alloc((size_t)(n + 1) * sizeof *e->lead);
    e->wr = arena_alloc((size_t)(n + 1) * sizeof *e->wr);
    e->visits = arena_alloc((size_t)(n + 1) * sizeof *e->visits);
    e->last = arena_alloc((size_t)(n + 1) * sizeof *e->last);
    e->first = arena_alloc((size_t)(n + 1) * sizeof *e->first);
    yyjson_arr_foreach(e->moves_val, idx, max, m) {
        yyjson_val *name = yyjson_obj_get(m, "move");
        if (!name) fail_game("'move'");
        if (!yyjson_is_str(name)) die("a candidate's move is not text");
        e->name[idx] = yyjson_get_str(name);
        e->lead[idx] = num_or_zero(yyjson_obj_get(m, "scoreLead"));
        Num w;
        e->wr[idx] = num_of(yyjson_obj_get(m, "winrate"), &w) ? w.v : NAN;
        e->visits[idx] = (i64)num_or_zero(yyjson_obj_get(m, "visits"));
    }
    e->n = n;
    for (i32 i = 0; i < n; i++) {
        e->last[i] = i;
        e->first[i] = true;
        for (i32 j = 0; j < i; j++)
            if (strcmp(e->name[j], e->name[i]) == 0) { e->first[i] = false; e->last[j] = i; }
    }
    return e;
}

static void eng_need_moves(const Eng *e) {   /* eng["moves"] */
    if (!e->moves_val) fail_game("'moves'");
}

static yyjson_val *eng_root(const Eng *e) {   /* eng["root"] */
    yyjson_val *root = yyjson_obj_get(e->obj, "root");
    if (!root) fail_game("'root'");
    return root;
}

static f64 root_lead(const Eng *e) { return num_or_zero(yyjson_obj_get(eng_root(e), "scoreLead")); }
static f64 root_wr(const Eng *e) {   /* NAN when missing */
    Num w;
    return num_of(yyjson_obj_get(eng_root(e), "winrate"), &w) ? w.v : NAN;
}

/* ---- a move equal to KataGo's best under a board symmetry ---- */

static void sym(i64 *x, i64 *y, i32 k, i32 size) {   /* the k-th of the board's 8 symmetries */
    i64 n = size - 1;
    for (i32 r = 0; r < k % 4; r++) {
        i64 was = *x;
        *x = n - *y;
        *y = was;
    }
    if (k >= 4) *x = n - *x;
}

static void point_state(const Move *m, i32 size, i64 *x, i64 *y, unsigned char *state) {
    *state = 0;
    if (!truthy(m->gtp) || is_pass(m->gtp)) return;
    char c = m->gtp[0];
    if (c >= 'a' && c <= 'z') c = (char)(c - 32);
    const char *col = strchr(COLS25, c);
    i64 row = 0;
    /* an unreadable point skips the game, but only once the test reaches it: remembered, not raised here */
    if (!c || !col || !parse_int(m->gtp + 1, &row)) { *state = 2; return; }
    *x = col - COLS25;
    *y = size - row;
    *state = 1;
}

static void game_points(Game *g) {
    if (g->points_ready) return;
    g->points_ready = true;
    g->move_x = arena_alloc((size_t)(g->n_moves + 1) * sizeof *g->move_x);
    g->move_y = arena_alloc((size_t)(g->n_moves + 1) * sizeof *g->move_y);
    g->move_state = arena_alloc((size_t)g->n_moves + 1);
    g->setup_x = arena_alloc((size_t)(g->n_setup + 1) * sizeof *g->setup_x);
    g->setup_y = arena_alloc((size_t)(g->n_setup + 1) * sizeof *g->setup_y);
    g->setup_state = arena_alloc((size_t)g->n_setup + 1);
    g->first_bad_move = g->n_moves;
    for (i32 k = 0; k < g->n_setup; k++) {
        point_state(&g->setup[k], g->size, &g->setup_x[k], &g->setup_y[k], &g->setup_state[k]);
        g->setup_bad |= g->setup_state[k] == 2;
    }
    for (i32 k = 0; k < g->n_moves; k++) {
        point_state(&g->moves[k], g->size, &g->move_x[k], &g->move_y[k], &g->move_state[k]);
        if (g->move_state[k] == 2 && g->first_bad_move == g->n_moves) g->first_bad_move = k;
    }
}

typedef struct { i64 x, y; i32 color; } Stone;

static bool stone_put(Stone *stones, i32 *n, i64 x, i64 y, i32 color) {   /* false: more than 24 stones */
    for (i32 k = 0; k < *n; k++)
        if (stones[k].x == x && stones[k].y == y) { stones[k].color = color; return true; }
    if (*n == 24) return false;
    stones[(*n)++] = (Stone){x, y, color};
    return true;
}

/* True when the position before move t is unchanged by a board symmetry that maps the played move onto KataGo's
 * best (D4 vs Q16 on an empty board). Captures are ignored: only early positions (at most 24 stones) are tested. */
static bool symmetric_match(Game *g, i32 t, const char *played, const char *best) {
    if (!truthy(played) || !truthy(best) || strcmp(played, best) == 0 || is_pass(played) || is_pass(best))
        return false;
    Stone stones[24];
    i32 n = 0;
    bool few = true;
    game_points(g);
    if (g->setup_bad || g->first_bad_move < t) fail_game("an unreadable point");
    for (i32 k = 0; k < g->n_setup && few; k++)
        if (g->setup_state[k]) few = stone_put(stones, &n, g->setup_x[k], g->setup_y[k], g->setup[k].color);
    for (i32 k = 0; k < t && few; k++)
        if (g->move_state[k]) few = stone_put(stones, &n, g->move_x[k], g->move_y[k], g->moves[k].color);
    if (!few) return false;
    i64 px, py, bx, by;
    xy(played, g->size, &px, &py);
    xy(best, g->size, &bx, &by);
    for (i32 k = 1; k < 8; k++) {
        i64 x = px, y = py;
        sym(&x, &y, k, g->size);
        if (x != bx || y != by) continue;
        bool all = true;
        for (i32 s = 0; s < n && all; s++) {
            x = stones[s].x;
            y = stones[s].y;
            sym(&x, &y, k, g->size);
            all = false;
            for (i32 o = 0; o < n; o++)
                if (stones[o].x == x && stones[o].y == y) all = stones[o].color == stones[s].color;
        }
        if (all) return true;
    }
    return false;
}

/* ---- where a move was played: areas at the 4th line, how settled the area is ---- */

static const char *area_of(const char *move, i32 size) {
    if (!truthy(move) || is_pass(move)) return "";
    i64 x, y;
    xy(move, size, &x, &y);
    bool left = x < AREA_LINE, right = x >= size - AREA_LINE, top = y < AREA_LINE, bottom = y >= size - AREA_LINE;
    if ((left || right) && (top || bottom)) return top ? (left ? "corner-tl" : "corner-tr") : (left ? "corner-bl" : "corner-br");
    if (top || bottom) return top ? "side-top" : "side-bottom";
    if (left || right) return left ? "side-left" : "side-right";
    return "center";
}

/* Mean |ownership| (0..100) over the 3x3 around a point; false when there is no ownership or no point. */
static bool settledness(yyjson_val *own, const char *move, i32 size, f64 *out) {
    if (!yyjson_is_arr(own) || !yyjson_arr_size(own) || !truthy(move) || is_pass(move)) return false;
    i64 x, y, count = 0, n = (i64)yyjson_arr_size(own);
    PySum sum = {0};
    xy(move, size, &x, &y);
    i64 y0 = y - 1 > 0 ? y - 1 : 0, y1 = y + 2 < size ? y + 2 : size;
    i64 x0 = x - 1 > 0 ? x - 1 : 0, x1 = x + 2 < size ? x + 2 : size;
    for (i64 yy = y0; yy < y1; yy++)
        for (i64 xx = x0; xx < x1; xx++) {
            Num v;
            if (yy * size + xx >= n || !num_of(yyjson_arr_get(own, (size_t)(yy * size + xx)), &v))
                die("ownership too short: not supported");
            v.v = fabs(v.v);
            sum_add(&sum, v);
            count++;
        }
    if (!count) die("a move off the board: not supported");
    *out = sum_value(&sum) / (f64)count;
    return true;
}

/* ---- forcing moves ---- */

static i64 dist(const char *a, const char *b, i32 size) {
    i64 ax, ay, bx, by;
    xy(a, size, &ax, &ay);
    xy(b, size, &bx, &by);
    i64 dx = ax > bx ? ax - bx : bx - ax, dy = ay > by ? ay - by : by - ay;
    return dx > dy ? dx : dy;
}

/* For the move at turn t, a reply to the opponent's move at t-1: did it face a forcing move (KataGo's best reply
 * is local and the best move elsewhere loses >= FORCE_TENUKI_LOSS points, or none was considered), did it answer
 * locally, did it lose >= FORCE_ERROR. */
static bool forcing_info(Game *g, i64 t, bool *answered, bool *error) {
    if (t < 1 || t >= g->n_moves) return false;
    const char *prev = g->moves[t - 1].gtp, *cur = g->moves[t].gtp;
    Eng *eng = eng_at(g, t), *nxt = eng_at(g, t + 1);
    if (!truthy(prev) || is_pass(prev) || !truthy(cur) || is_pass(cur) || !eng || !eng->n || !nxt) return false;
    f64 sign = g->moves[t].color == BLACK ? 1 : -1, best = 0, min_away = 0;
    bool any = false, away = false;
    for (i32 k = 0; k < eng->n; k++) {
        if (eng->visits[k] < 20 || is_pass(eng->name[k])) continue;
        f64 v = sign * eng->lead[k];
        bool far = dist(eng->name[k], prev, g->size) > FORCE_DIST;
        if (!any) {
            if (far) return false;   /* the best reply is elsewhere */
            any = true;
            best = v;
        }
        if (far && (!away || best - v < min_away)) { min_away = best - v; away = true; }
    }
    if (!any) return false;
    if (away && min_away < FORCE_TENUKI_LOSS) return false;   /* a good move elsewhere exists: not forcing */
    f64 loss = sign * (root_lead(eng) - root_lead(nxt));
    *answered = dist(cur, prev, g->size) <= FORCE_DIST;
    *error = loss >= FORCE_ERROR;
    return true;
}

/* ---- shapes of the played move and of KataGo's best ---- */

static void game_boards(Game *g) {   /* the positions before each move, one replay per game */
    if (g->boards) return;
    size_t points = (size_t)(g->size * g->size);
    static Board b;
    i32 x, y;
    unsigned char *boards = arena_alloc((size_t)(g->n_moves + 1) * points);
    memset(&b, 0, sizeof b);
    b.size = g->size;
    for (i32 k = 0; k < g->n_setup; k++) {
        if (!g->setup[k].color) die("a setup stone that is neither B nor W: not supported");
        if (!board_point(g->setup[k].gtp, g->size, &x, &y)) die("a setup pass: not supported");
        b.at[y * g->size + x] = (unsigned char)g->setup[k].color;
    }
    memcpy(boards, b.at, points);
    for (i32 t = 0; t < g->n_moves; t++) {
        if (g->moves[t].gtp && board_point(g->moves[t].gtp, g->size, &x, &y)) {
            if (!g->moves[t].color) die("a move that is neither B nor W: not supported");
            board_play(&b, g->moves[t].color, y * g->size + x);
        }
        memcpy(boards + (size_t)(t + 1) * points, b.at, points);
    }
    g->boards = boards;
}

static bool move_tags(Game *g, i32 t, const char *move, u32 *tags) {
    static Board b;
    i32 x, y;
    if (!board_point(move, g->size, &x, &y)) return false;
    b.size = g->size;
    memcpy(b.at, g->boards + (size_t)t * (size_t)(g->size * g->size), (size_t)(g->size * g->size));
    *tags = shape_tags(&b, g->moves[t].color, x, y);
    return *tags != 0;
}

/* ---- position difficulty ---- */

typedef struct { const char *name; f64 loss; } Loss;
typedef struct { i64 rank; f64 perr, mass; } CurvePoint;
typedef struct {
    bool has[DIFF_REFS];
    f64 perr[DIFF_REFS], coverage, rank;
    bool rank_is_int;   /* easier than every profile: the weakest profile's rank, an integer in the Python */
} Difficulty;

static void loss_put(Loss *out, i32 *n, const char *name, f64 loss, bool replace) {
    for (i32 k = 0; k < *n; k++)
        if (same(out[k].name, name)) {
            if (replace) out[k].loss = loss;
            return;
        }
    out[(*n)++] = (Loss){name, loss};
}

/* P(error) per rank profile at turn t over the moves with a known loss (the engine's candidates, the candidate
 * searches, the played move), the 9d coverage and the difficulty rank (the rank with even odds of not erring,
 * interpolated between profiles; 10 = harder than every profile). False: no difficulty. */
static bool difficulty(Game *g, i32 t, f64 sign, Difficulty *d) {
    Eng *eng = eng_at(g, t);
    yyjson_val *hum = g->human[t];
    i32 size = g->size, n = 0;
    if (!eng) return false;
    eng_need_moves(eng);
    if (!eng->n) return false;
    i32 n_cands = (i32)yyjson_arr_size(g->cands[t]);
    Loss *losses = arena_alloc((size_t)(eng->n + n_cands + 2) * sizeof *losses);
    /* The loss a 9d's move would cost: in points (scoreLead), or with GORANK_DIFFICULTY_UNIT=winrate in win rate (a
     * point matters more in a close game, so strong games, which stay close, are the hard ones).
     * side(): the mover's value of an engine number given for Black. */
#define SIDE(v) (diff_winrate ? (sign > 0 ? (v) : 1.0 - (v)) : sign * (v))
    f64 best = 0;
    bool any = false;
    const f64 *val = diff_winrate ? eng->wr : eng->lead;
    for (i32 k = 0; k < eng->n; k++) {
        if (!eng->first[k] || isnan(val[eng->last[k]])) continue;
        f64 v = SIDE(val[eng->last[k]]);
        if (!any || v > best) { best = v; any = true; }
    }
    for (i32 k = 0; k < eng->n; k++)
        if (eng->visits[k] >= MIN_LOSS_VISITS && !isnan(val[eng->last[k]]))
            loss_put(losses, &n, eng->name[k], best - SIDE(val[eng->last[k]]), true);
    size_t idx, max;
    yyjson_val *c;
    yyjson_arr_foreach(g->cands[t], idx, max, c) {
        const char *move = str_or_null(yyjson_obj_get(c, "move"));
        Num v;
        if (truthy(move) && num_of(yyjson_obj_get(c, diff_winrate ? "winrate" : "scoreLead"), &v)
            && (i64)num_or_zero(yyjson_obj_get(c, "visits")) >= MIN_LOSS_VISITS)
            loss_put(losses, &n, move, best - SIDE(v.v), false);
    }
    Eng *nxt = eng_at(g, t + 1);
    if (nxt) {
        bool known = false;
        for (i32 k = 0; k < n; k++) known |= same(losses[k].name, g->moves[t].gtp);
        if (!known) {
            f64 drop = diff_winrate ? SIDE(root_wr(eng)) - SIDE(root_wr(nxt)) : sign * (root_lead(eng) - root_lead(nxt));
            if (!isnan(drop)) losses[n++] = (Loss){g->moves[t].gtp, drop};
        }
    }
#undef SIDE
    if (!n || !hum) return false;
    stamp++;
    for (i32 k = 0; k < n; k++) {
        i64 at_index = gtp_index(losses[k].name, size);
        if (at_index < 0 || at_index >= g->n_index) continue;
        g->loss_at[at_index] = losses[k].loss;
        g->loss_stamp[at_index] = stamp;
    }
    CurvePoint curve[64];
    i32 n_curve = 0, k = 0;
    bool have_9d = false;
    f64 cover = 0;
    yyjson_val *profile;
    if ((i32)yyjson_arr_size(hum) < g->n_profiles) die("fewer human profiles than names: not supported");
    yyjson_arr_foreach(hum, idx, max, profile) {
        k = (i32)idx;
        if (k >= g->n_profiles) break;
        if (strncmp(g->profiles[k], "rank_", 5) != 0 || yyjson_is_null(profile)) continue;
        i64 v;
        if (!rank_value(g->profiles[k] + 5, &v)) die("profile %s: not a rank, not supported", g->profiles[k]);
        PySum mass_sum = {0}, err_sum = {0};
        size_t pi, pmax;
        yyjson_val *pair;
        yyjson_arr_foreach(profile, pi, pmax, pair) {
            if (yyjson_arr_size(pair) != 2) fail_game("a policy entry is not an [index, probability] pair");
            i64 at_index = index_of(yyjson_arr_get_first(pair));
            Num p;
            if (!num_of(yyjson_arr_get(pair, 1), &p)) die("a policy probability is missing");
            if (p.v < 0) continue;   /* an illegal point filling up a short list: left out */
            if (at_index < 0 || at_index >= g->n_index || g->loss_stamp[at_index] != stamp) continue;
            sum_add(&mass_sum, p);
            if (g->loss_at[at_index] >= diff_tau) sum_add(&err_sum, p);
        }
        f64 mass = sum_value(&mass_sum);
        if (!(mass > 0)) continue;
        if (n_curve == 64) die("too many rank profiles");
        curve[n_curve++] = (CurvePoint){v, sum_value(&err_sum) / mass, mass};
        if (strcmp(g->profiles[k], "rank_9d") == 0) {   /* difficulty is always referenced to a top amateur (9d) */
            have_9d = true;
            cover = mass;
        }
    }
    /* Not enough of the 9d profile's choices with a reliable loss: no difficulty rather than a misleading one. */
    if (!n_curve || !have_9d || cover < MIN_COVERAGE) return false;
    for (i32 i = 1; i < n_curve; i++) {   /* sorted as (rank, P(error), mass) */
        CurvePoint p = curve[i];
        i32 j = i;
        for (; j > 0; j--) {
            const CurvePoint *q = &curve[j - 1];
            bool after = q->rank != p.rank ? q->rank > p.rank : q->perr != p.perr ? q->perr > p.perr : q->mass > p.mass;
            if (!after) break;
            curve[j] = *q;
        }
        curve[j] = p;
    }
    for (i32 r = 0; r < DIFF_REFS; r++) {
        d->has[r] = false;
        for (i32 i = 0; i < n_curve && !d->has[r]; i++)
            if (curve[i].rank == DIFF_REF_RANKS[r]) { d->has[r] = true; d->perr[r] = curve[i].perr; }
    }
    d->rank = 10.0;
    d->rank_is_int = false;
    bool crossed = false;
    for (i32 i = 0; i + 1 < n_curve && !crossed; i++) {
        f64 e0 = curve[i].perr, e1 = curve[i + 1].perr;
        if (e0 > 0.5 && 0.5 >= e1) {
            d->rank = (f64)curve[i].rank + (e0 - 0.5) / (e0 - e1) * (f64)(curve[i + 1].rank - curve[i].rank);
            crossed = true;
        }
    }
    if (!crossed && curve[0].perr <= 0.5) { d->rank = (f64)curve[0].rank; d->rank_is_int = true; }
    d->coverage = cover;
    return true;
}

/* ---- engine likeness ---- */

/* P(an engine-assisted player plays candidate `played`): softmax of -loss / temperature over the candidates' point
 * losses, mixed with `floor` spread over the board. played = -1: not among the candidates. */
static f64 engine_probability(const f64 *losses, i32 n, i32 played, i32 points) {
    f64 t = 1e-3 > temperature ? 1e-3 : temperature, mine = 0;
    PySum total = {0};
    for (i32 k = 0; k < n; k++) {
        f64 l = 0.0 > losses[k] ? 0.0 : losses[k], w = exp(-l / t);
        sum_float(&total, w);
        if (k == played) mine = w;
    }
    f64 sum = sum_value(&total), listed = played >= 0 && played < n && sum > 0 ? mine / sum : 0.0;
    f64 f = 1e-9 > prob_floor ? 1e-9 : prob_floor;
    if (1.0 < f) f = 1.0;
    return (1.0 - f) * listed + f / (f64)(points > 1 ? points : 1);
}

static f64 log_add(f64 a, f64 b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    return a > b ? a + log1p(exp(b - a)) : b + log1p(exp(a - b));
}

/* Forward-backward over per-move log likelihood ratios (assisted vs human). Returns the log Bayes factor of the
 * two-state model vs "human throughout"; post[] gets P(assisted) per move. */
static f64 posterior(const f64 *llr, i32 n, f64 *post) {
    f64 enter = runtime(0.02), leave = runtime(0.1), start = runtime(0.02);
    f64 lt[2][2] = {{log1p(-enter), log(enter)}, {log(leave), log1p(-leave)}};
    f64 (*fw)[2] = arena_alloc((size_t)n * sizeof *fw), (*bw)[2] = arena_alloc((size_t)n * sizeof *bw);
    fw[0][0] = log1p(-start);
    fw[0][1] = log(start) + llr[0];
    for (i32 i = 1; i < n; i++) {
        fw[i][0] = log_add(fw[i - 1][0] + lt[0][0], fw[i - 1][1] + lt[1][0]);
        fw[i][1] = log_add(fw[i - 1][0] + lt[0][1], fw[i - 1][1] + lt[1][1]) + llr[i];
    }
    f64 total = log_add(fw[n - 1][0], fw[n - 1][1]);
    for (i32 i = n - 2; i >= 0; i--) {
        bw[i][0] = log_add(lt[0][0] + bw[i + 1][0], lt[0][1] + llr[i + 1] + bw[i + 1][1]);
        bw[i][1] = log_add(lt[1][0] + bw[i + 1][0], lt[1][1] + llr[i + 1] + bw[i + 1][1]);
    }
    for (i32 i = 0; i < n; i++) post[i] = exp(fw[i][1] + bw[i][1] - total);
    return total;
}

/* ---- the tables ---- */

static const char MOVES_HEADER[] =
    "file,color,declared,date,move,phase,played,engine_best,engine_rank,accuracy,area,area_best,same_area,liked,"
    "direction_error,local_error,resolved_play,low_value_area,settled_here,forced_faced,forced_error,"
    "forced_tenuki_error,forcing_made,forcing_induced_error,shape,shape_best,same_shape,bad_shape,symmetric,match,"
    "loss,best_loss_gap,winrate,p_human,p_engine,human_expected_loss,critical,weight,llr,counted,decided,coverage,"
    "complete,p_err_1d,p_err_5d,p_err_7d,p_err_9d,coverage_9d,difficulty_rank,p_assisted\r\n";
static const char SCORES_HEADER[] =
    "file,color,player,declared,date,moves,log_bf,max_post,mean_llr,assisted_moves,top1_rate,critical_moves,"
    "critical_top1_rate,critical_h_median,stretch_moves,stretch_from,stretch_to\r\n";

static Buf moves_out, scores_out;     /* rows not yet written */
static Buf game_scores;               /* the summary rows of the game being scored: dropped when it is skipped */
static i64 n_move_rows, n_score_rows, n_assisted;
static f64 *bayes;                    /* log_bf of every summary row, as written */
static i64 n_bayes, cap_bayes;
static f64 game_bayes[2];
static bool game_assisted[2];
static i32 n_game_rows;

typedef struct { f64 v; bool is_int; } Human;   /* a critical move's human probability */

static const char *root_text(Game *g, const char *key) {   /* a root property as the csv writer prints it */
    yyjson_val *v = yyjson_obj_get(g->root, key);
    if (yyjson_is_str(v)) return yyjson_get_str(v);
    if (yyjson_is_int(v)) {
        char *text = arena_alloc(32);
        snprintf(text, 32, "%lld", (long long)yyjson_get_sint(v));
        return text;
    }
    if (v && !yyjson_is_null(v)) die("root property %s is neither text nor an integer: not supported", key);
    return NULL;
}

static void comma(Buf *b) { buf_char(b, ','); }
static void put_flag(Buf *b, bool x) { buf_char(b, x ? '1' : '0'); }

/* --declare FILE (2026-12-04): a player's rank where the game record has none (or another scale), for a profile of
 * one player's games. Lines: file<TAB>color<TAB>rank. Ranks only select the human
 * profile the per-move figures are read at; the rank models do not use them as an input. */
static char **declare_keys, **declare_ranks;
static i32 n_declare;
static bool no_rank_mode;   /* --no-rank: profiles from the moves, never from the declared rank */

static void load_declare(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read %s", path);
    char line[1024];
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *t1 = strchr(line, '\t'), *t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
        if (!t2) continue;
        *t2 = 0;
        declare_keys = xrealloc(declare_keys, (size_t)(n_declare + 1) * sizeof *declare_keys);
        declare_ranks = xrealloc(declare_ranks, (size_t)(n_declare + 1) * sizeof *declare_ranks);
        declare_keys[n_declare] = xrealloc(NULL, strlen(line) + 1);
        strcpy(declare_keys[n_declare], line);   /* "file\tcolor" */
        declare_ranks[n_declare] = xrealloc(NULL, strlen(t2 + 1) + 1);
        strcpy(declare_ranks[n_declare], t2 + 1);
        n_declare++;
    }
    fclose(f);
}

static const char *declared_for(const char *file, const char *color) {   /* NULL: none given */
    char key[1024];
    snprintf(key, sizeof key, "%s\t%s", file ? file : "", color);
    for (i32 k = 0; k < n_declare; k++)
        if (strcmp(declare_keys[k], key) == 0) return declare_ranks[k];
    return NULL;
}

/* The rank of the profile most likely to have chosen the player's moves: the summed log probability of each played
 * move under each plain rank profile (floored at 0.001, as train_rank's human-style rank). False: no move to read. */
static bool best_profile_rank(const Game *g, i32 color, i64 *rank) {
    f64 best = -INFINITY;
    bool found = false;
    for (i32 p = 0; p < g->n_profiles; p++) {
        const char *name = g->profiles[p];
        i64 v;
        if (strncmp(name, "rank_", 5) != 0 || strchr(name + 5, '_') || !rank_value(name + 5, &v)) continue;
        f64 ll = 0;
        i64 n = 0;
        for (i32 i = 0; i < g->n_moves; i++) {
            const Move *mv = &g->moves[i];
            if (mv->color != color || !truthy(mv->gtp) || is_pass(mv->gtp) || !g->human[i]) continue;
            yyjson_val *policy = yyjson_arr_get(g->human[i], (size_t)p);
            if (!policy || yyjson_is_null(policy)) continue;
            i64 played = gtp_index(mv->gtp, g->size);
            f64 prob = 0;
            size_t idx, max;
            yyjson_val *pair;
            yyjson_arr_foreach(policy, idx, max, pair) {
                if (index_of(yyjson_arr_get_first(pair)) == played) {
                    Num pr;
                    if (num_of(yyjson_arr_get(pair, 1), &pr) && pr.v > prob) prob = pr.v;
                }
            }
            ll += log(prob > 1e-3 ? prob : 1e-3);
            n++;
        }
        if (n && ll > best) { best = ll; *rank = v; found = true; }
    }
    return found;
}

static void score_player(Game *g, i32 color) {
    static Buf rows;                       /* this player's per-move rows, without the last column */
    static size_t *row_end;
    static bool *row_counted;
    static f64 *llr, *post, *losses;
    static i32 *moves_used;
    static Human *crit_h;
    static i32 cap_rows, cap_losses;
    i32 size = g->size, n_rows = 0, n = 0, n_crit_h = 0;
    const char *color_text = color == BLACK ? "B" : "W";
    const char *declared_text = declared_for(g->file, color_text);
    if (!declared_text) declared_text = root_text(g, color == BLACK ? "BR" : "WR");
    i64 declared;
    if (!rank_value(declared_text, &declared)) {
        /* a rank written as a word (CGOS AI games: BR[AI]; Pro / Top pro): the strongest profile, 9d */
        if (declared_text && (strcmp(declared_text, "AI") == 0 || strcmp(declared_text, "Pro") == 0
                              || strcmp(declared_text, "Top pro") == 0)) declared = 9;
        /* No rank: the game is still estimated from its moves. The player is read at the profile most likely to
           have played them; the declared column stays empty. */
        else if (best_profile_rank(g, color, &declared)) declared_text = "";
        else return;
    }
    /* --no-rank (for models without a rank input): every player is read at the profile their
       moves point to, never at their declared rank; the declared rank is still written (the label, not an input) */
    if (no_rank_mode && !best_profile_rank(g, color, &declared)) return;
    /* The nearest saved rank profile. */
    i32 k = -1;
    i64 nearest = 1000000000;
    for (i32 p = 0; p < g->n_profiles; p++) {
        const char *name = g->profiles[p];
        i64 v;
        if (strncmp(name, "rank_", 5) != 0 || strchr(name + 5, '_') || !rank_value(name + 5, &v)) continue;
        i64 gap = v > declared ? v - declared : declared - v;
        if (gap < nearest) { k = p; nearest = gap; }
    }
    if (k < 0) die("no rank profile in the raw analysis: not supported");
    /* Fully analysed = every one of the player's moves has the engine (before and after) and every human profile. */
    i64 n_own = 0, n_have = 0;
    for (i32 i = 0; i < g->n_moves; i++) {
        if (g->moves[i].color != color || !truthy(g->moves[i].gtp) || is_pass(g->moves[i].gtp)) continue;
        n_own++;
        if (!g->engine[i].obj || !g->engine[i + 1].obj || !g->human[i]) continue;
        bool all = true;
        size_t idx, max;
        yyjson_val *profile;
        yyjson_arr_foreach(g->human[i], idx, max, profile) all &= !yyjson_is_null(profile);
        n_have += all;
    }
    f64 coverage = (f64)n_have / (f64)(n_own > 1 ? n_own : 1);
    const char *date = root_text(g, "DT");
    if (!date) date = "";
    size_t date_bytes = utf8_prefix(date, 10);
    i64 top1 = 0, crit = 0, crit_top1 = 0;
    rows.n = 0;
    if (g->n_turns + 1 > cap_rows) {
        cap_rows = g->n_turns + 1;
        row_end = xrealloc(row_end, (size_t)cap_rows * sizeof *row_end);
        row_counted = xrealloc(row_counted, (size_t)cap_rows * sizeof *row_counted);
        llr = xrealloc(llr, (size_t)cap_rows * sizeof *llr);
        post = xrealloc(post, (size_t)cap_rows * sizeof *post);
        moves_used = xrealloc(moves_used, (size_t)cap_rows * sizeof *moves_used);
        crit_h = xrealloc(crit_h, (size_t)cap_rows * sizeof *crit_h);
    }
    for (i32 turn = 0; turn < g->n_turns; turn++) {
        i32 t = (i32)g->turns[turn];
        const Move *mv = &g->moves[t];
        if (mv->color != color) continue;
        bool counted = t >= FIRST_COUNTED;
        Eng *eng = eng_at(g, t);
        yyjson_val *hum = g->human[t];
        if (!eng || !hum) continue;
        eng_need_moves(eng);
        if (!eng->n) continue;
        yyjson_val *policy = yyjson_arr_get(hum, (size_t)k);
        if (!policy) die("fewer human profiles than names: not supported");
        if (yyjson_is_null(policy)) continue;
        Num wr;
        if (!num_of(yyjson_obj_get(eng_root(eng), "winrate"), &wr)) continue;
        /* Decided position: the score lead is beyond DECIDED_LEAD points either way. Such a move is only left
         * out of the Engine Likeness evidence, and marked in the per-move table. */
        bool decided = fabs(root_lead(eng)) > DECIDED_LEAD;
        f64 sign = color == BLACK ? 1.0 : -1.0, best = 0;
        i64 max_visits = 0;
        if (eng->n > cap_losses) {
            cap_losses = eng->n * 2;
            losses = xrealloc(losses, (size_t)cap_losses * sizeof *losses);
        }
        for (i32 i = 0; i < eng->n; i++) {
            losses[i] = sign * eng->lead[i];
            if (i == 0 || losses[i] > best) best = losses[i];
            if (i == 0 || eng->visits[i] > max_visits) max_visits = eng->visits[i];
        }
        for (i32 i = 0; i < eng->n; i++) losses[i] = best - losses[i];
        const char **names = eng->name;
        /* In a symmetric position (the opening) a move equivalent to KataGo's best under a board symmetry IS the
         * best move: it counts as such for every agreement figure. */
        bool is_sym = symmetric_match(g, t, mv->gtp, names[0]);
        const char *pmv = is_sym ? names[0] : mv->gtp;
        i32 played = -1;
        for (i32 i = 0; i < eng->n && played < 0 && pmv; i++)
            if (strcmp(names[i], pmv) == 0) played = i;
        /* Hawk Eye: the played move's visits as a share of the best candidate's (the first choice counts 1, an
         * unlisted move 0) -> Accuracy (x 100) and Match. */
        bool has_hawk = max_visits > 0, hawk_match = false;
        f64 hawk = 0;
        if (has_hawk) {
            hawk = played == 0 ? 1.0 : played > 0 ? (f64)eng->visits[played] / (f64)max_visits : 0.0;
            hawk_match = played >= 0 && played < MATCH_MOVES && 100 * hawk >= MATCH_PERCENT - 1e-4;
        }
        f64 e = engine_probability(losses, eng->n, played, size * size);
        /* The human net's probabilities at the player's rank, by board index (a later entry replaces an earlier). */
        size_t idx, max;
        yyjson_val *pair;
        stamp++;
        yyjson_arr_foreach(policy, idx, max, pair) {
            if (yyjson_arr_size(pair) != 2) fail_game("a policy entry is not an [index, probability] pair");
            i64 at_index = index_of(yyjson_arr_get_first(pair));
            if (at_index < 0 || at_index >= g->n_index) continue;
            Num listed_p;
            if (!num_of(yyjson_arr_get(pair, 1), &listed_p)) die("a policy probability is missing");
            if (listed_p.v < 0) continue;   /* an illegal point filling up a short list: not a move */
            g->policy[at_index] = listed_p;
            g->policy_stamp[at_index] = stamp;
        }
        i64 played_index = gtp_index(mv->gtp, size);
        Human h = {1e-4, false};
        if (played_index >= 0 && played_index < g->n_index && g->policy_stamp[played_index] == stamp
            && !(1e-4 > g->policy[played_index].v))
            h = (Human){g->policy[played_index].v, g->policy[played_index].is_int};
        /* Criticality: expected loss of a human at this rank, over the candidates the engine evaluated. */
        PySum mass_sum = {0}, loss_sum = {0};
        for (i32 i = 0; i < eng->n; i++) {
            i64 at_index = gtp_index(names[i], size);
            Num p = {0.0, false};
            if (at_index >= 0 && at_index < g->n_index && g->policy_stamp[at_index] == stamp) p = g->policy[at_index];
            sum_add(&mass_sum, p);
            sum_float(&loss_sum, p.v * losses[i]);
        }
        f64 mass = sum_value(&mass_sum), exp_loss = mass > 0 ? sum_value(&loss_sum) / mass : 0.0;
        f64 w = 0.2 + (0.0 > exp_loss ? 0.0 : exp_loss) / 2.0;
        if (3.0 < w) w = 3.0;
        f64 move_llr = w * (log(e) - log(h.v));
        bool evidence = counted && !decided;
        if (evidence) {
            llr[n] = move_llr;
            moves_used[n++] = t + 1;
        }
        /* The played move's loss from consecutive roots (every turn is analysed): defined even when the played
         * move is not among the search's candidates. */
        Eng *nxt = eng_at(g, t + 1);
        bool has_loss = nxt || played >= 0;
        f64 loss_played = !has_loss ? 0 : py_round(nxt ? sign * (root_lead(eng) - root_lead(nxt)) : losses[played], 2);
        /* Where the move was played against KataGo's best, and the kind of mistake. */
        const char *best_name = names[0], *where = pmv ? pmv : mv->gtp;
        const char *a_p = area_of(where, size), *a_b = area_of(best_name, size);
        yyjson_val *own = yyjson_obj_get(eng->obj, "ownership");
        f64 s_p = 0, s_b = 0;
        bool has_sp = settledness(own, where, size, &s_p), has_sb = settledness(own, best_name, size, &s_b);
        bool areas = *a_p && *a_b, same_area = strcmp(a_p, a_b) == 0, big = has_loss && loss_played >= error_points;
        bool answered = false, f_error = false, mine_answered = false, mine_error = false;
        bool forced = forcing_info(g, t, &answered, &f_error);
        bool forcing = forcing_info(g, (i64)t + 1, &mine_answered, &mine_error);
        game_boards(g);
        u32 tags_played = 0, tags_best = 0;
        bool has_tp = truthy(where) && move_tags(g, t, where, &tags_played);
        bool has_tb = truthy(best_name) && !is_pass(best_name) && move_tags(g, t, best_name, &tags_best);
        Difficulty diff = {0};
        bool has_diff = difficulty(g, t, sign, &diff);

        Buf *r = &rows;
        buf_csv(r, g->file); comma(r);
        buf_puts(r, color_text); comma(r);
        buf_csv(r, declared_text); comma(r);
        buf_csv_n(r, date, date_bytes); comma(r);
        buf_int(r, t + 1); comma(r);
        { static const char *const PHASE_TEXT[3] = {"opening", "middle", "end"}; buf_puts(r, PHASE_TEXT[phase_rule(t + 1, phase_game_moves(g->file, strlen(g->file), g->n_moves))]); } comma(r);
        buf_csv(r, mv->gtp); comma(r);
        buf_csv(r, best_name); comma(r);
        buf_int(r, played); comma(r);
        if (has_hawk) buf_round(r, 100 * hawk, 1);
        comma(r);
        buf_puts(r, a_p); comma(r);
        buf_puts(r, a_b); comma(r);
        if (areas) put_flag(r, same_area);
        comma(r);
        if (has_hawk) put_flag(r, 100 * hawk >= LIKED_PERCENT - 1e-4);
        comma(r);
        if (areas) put_flag(r, big && !same_area);
        comma(r);
        if (areas) put_flag(r, big && same_area);
        comma(r);
        put_flag(r, has_sp && has_sb && s_p >= SETTLED && s_b < SETTLED); comma(r);
        if (areas) put_flag(r, !same_area && has_loss && loss_played >= LOW_VALUE_LOSS);
        comma(r);
        if (has_sp) buf_round(r, s_p, 1);
        comma(r);
        put_flag(r, forced); comma(r);
        put_flag(r, forced && answered && f_error); comma(r);
        put_flag(r, forced && !answered && f_error); comma(r);
        put_flag(r, forcing); comma(r);
        put_flag(r, forcing && mine_error); comma(r);
        buf_puts(r, has_tp ? first_tag(tags_played) : ""); comma(r);
        buf_puts(r, has_tb ? first_tag(tags_best) : ""); comma(r);
        if (has_tp && has_tb) put_flag(r, first_tag(tags_played) == first_tag(tags_best));
        comma(r);
        put_flag(r, has_tp && ((tags_played >> TAG_EMPTY_TRIANGLE) & 1u)); comma(r);
        put_flag(r, is_sym); comma(r);
        if (has_hawk) put_flag(r, hawk_match);
        comma(r);
        if (has_loss) buf_float(r, loss_played);
        comma(r);
        if (eng->n > 1) buf_round(r, losses[1], 2);
        comma(r);
        buf_round_num(r, wr, 3); comma(r);
        buf_round_num(r, (Num){h.v, h.is_int}, 5); comma(r);
        buf_round(r, e, 5); comma(r);
        buf_round(r, exp_loss, 2); comma(r);
        put_flag(r, exp_loss >= error_points); comma(r);
        buf_round(r, w, 3); comma(r);
        buf_round(r, move_llr, 4); comma(r);
        put_flag(r, evidence); comma(r);
        put_flag(r, decided); comma(r);
        buf_round(r, coverage, 3); comma(r);
        put_flag(r, coverage >= 1.0); comma(r);
        for (i32 ref = 0; ref < DIFF_REFS; ref++) {
            if (has_diff && diff.has[ref]) buf_round(r, diff.perr[ref], 3);
            comma(r);
        }
        if (has_diff) buf_round(r, diff.coverage, 3);
        comma(r);
        if (has_diff) {
            if (diff.rank_is_int) buf_int(r, (i64)diff.rank);
            else buf_round(r, diff.rank, 2);
        }
        comma(r);
        if (diff_winrate) {   /* wr_loss: the mover's win rate before minus after (consecutive roots) */
            f64 a = nxt ? root_wr(eng) : NAN, b = nxt ? root_wr(nxt) : NAN;
            if (!isnan(a) && !isnan(b)) buf_round(r, sign > 0 ? a - b : b - a, 4);
            comma(r);
        }
        row_end[n_rows] = rows.n;
        row_counted[n_rows++] = evidence;

        bool is_top = played == 0 || (played > 0 && losses[played] <= 0.05);
        if (!evidence) continue;
        top1 += is_top;
        if (exp_loss >= error_points) {   /* a human at this rank would lose a lot here on average */
            crit++;
            crit_top1 += is_top;
            crit_h[n_crit_h++] = h;
        }
    }
    if (n < MIN_MOVES) return;
    f64 bf = posterior(llr, n, post), max_post = post[0];
    PySum post_sum = {0}, llr_sum = {0};
    for (i32 i = 0; i < n; i++) {
        if (post[i] > max_post) max_post = post[i];
        sum_float(&post_sum, post[i]);
        sum_float(&llr_sum, llr[i]);
    }
    size_t from = 0;
    for (i32 i = 0, at_post = 0; i < n_rows; i++) {
        buf_add(&moves_out, rows.data + from, row_end[i] - from);
        if (row_counted[i]) buf_round(&moves_out, post[at_post++], 4);
        buf_puts(&moves_out, "\r\n");
        from = row_end[i];
    }
    n_move_rows += n_rows;
    /* Longest stretch with P(assisted) > 0.5, as move numbers. */
    i32 best_run = 0, best_from = 0, best_to = 0, run_start = 0, cur = 0;
    for (i32 i = 0; i < n; i++) {
        if (post[i] > 0.5) {
            if (cur == 0) run_start = i;
            cur++;
            if (cur > best_run) { best_run = cur; best_from = moves_used[run_start]; best_to = moves_used[i]; }
        } else cur = 0;
    }
    for (i32 i = 1; i < n_crit_h; i++) {   /* sorted, equal values in their order */
        Human x = crit_h[i];
        i32 j = i;
        for (; j > 0 && crit_h[j - 1].v > x.v; j--) crit_h[j] = crit_h[j - 1];
        crit_h[j] = x;
    }
    Buf *s = &game_scores;
    buf_csv(s, g->file); comma(s);
    buf_puts(s, color_text); comma(s);
    buf_csv(s, root_text(g, color == BLACK ? "PB" : "PW")); comma(s);
    buf_csv(s, declared_text); comma(s);
    buf_csv_n(s, date, date_bytes); comma(s);
    buf_int(s, n); comma(s);
    buf_round(s, bf, 3); comma(s);
    buf_round(s, max_post, 4); comma(s);
    buf_round(s, sum_value(&llr_sum) / (f64)n, 4); comma(s);
    buf_round(s, sum_value(&post_sum), 2); comma(s);
    buf_round(s, (f64)top1 / (f64)n, 3); comma(s);
    buf_int(s, crit); comma(s);
    if (crit) buf_round(s, (f64)crit_top1 / (f64)crit, 3);
    comma(s);
    if (n_crit_h) buf_round_num(s, (Num){crit_h[n_crit_h / 2].v, crit_h[n_crit_h / 2].is_int}, 4);
    comma(s);
    buf_int(s, best_run); comma(s);
    if (best_run && best_from) buf_int(s, best_from);
    comma(s);
    if (best_run && best_to) buf_int(s, best_to);
    buf_puts(s, "\r\n");
    game_bayes[n_game_rows] = py_round(bf, 3);
    game_assisted[n_game_rows++] = py_round(max_post, 4) > 0.5;
}

/* ---- reading the raw files, writing the tables ---- */

static FILE *scores_file, *moves_file;
static const char *scores_path, *moves_path;

static void write_out(FILE *f, Buf *b, const char *path) {
    if (b->n && fwrite(b->data, 1, b->n, f) != b->n) die("cannot write %s", path);
    b->n = 0;
}

/* Rows reach the disk once the first player-game is scored (with none, the Python writes no file at all). */
static void flush_tables(void) {
    if (!n_score_rows) return;
    if (moves_path && !moves_file) {
        moves_file = fopen(moves_path, "wb");
        if (!moves_file) die("cannot write %s", moves_path);
        if (diff_winrate) {   /* one more column before p_assisted: the played move's win-rate loss (report.c) */
            const char *at = strstr(MOVES_HEADER, ",p_assisted");
            fprintf(moves_file, "%.*s,wr_loss%s", (int)(at - MOVES_HEADER), MOVES_HEADER, at);
        } else {
            fputs(MOVES_HEADER, moves_file);
        }
    }
    if (!scores_file) {
        scores_file = fopen(scores_path, "wb");
        if (!scores_file) die("cannot write %s", scores_path);
        fputs(SCORES_HEADER, scores_file);
    }
    if (moves_file) write_out(moves_file, &moves_out, moves_path);
    else moves_out.n = 0;
    write_out(scores_file, &scores_out, scores_path);
}

static Game game;   /* not on the stack: a skipped game leaves through longjmp */

static void score_line(char *line, size_t length, const char *path) {
    yyjson_read_err err;
    yyjson_doc *doc = yyjson_read_opts(line, length, YYJSON_READ_INSITU | YYJSON_READ_ALLOW_INF_AND_NAN, NULL, &err);
    if (!doc) {
        fprintf(stderr, "%s: skipped a game (%s)\n", path, err.msg);
        return;
    }
    game_scores.n = 0;
    n_game_rows = 0;
    if (setjmp(game_jump) == 0) {
        game_load(&game, yyjson_doc_get_root(doc));
        score_player(&game, BLACK);
        score_player(&game, WHITE);
        buf_add(&scores_out, game_scores.data, game_scores.n);
        for (i32 k = 0; k < n_game_rows; k++) {
            if (n_bayes == cap_bayes) {
                cap_bayes = cap_bayes ? cap_bayes * 2 : 1024;
                bayes = xrealloc(bayes, (size_t)cap_bayes * sizeof *bayes);
            }
            bayes[n_bayes++] = game_bayes[k];
            n_assisted += game_assisted[k];
        }
        n_score_rows += n_game_rows;
    } else {
        fprintf(stderr, "%s: skipped a game (%s)\n", path, game_error);
    }
    yyjson_doc_free(doc);
    arena_reset();
    flush_tables();
}

/* One raw file: .jsonl.gz or packed .grpk (rawin.h). A file still being written or cut short gives the records that
 * are complete. The parser works in place on rawin's buffer (zero-padded), which is refilled at the next record. */
static void score_file(const char *path) {
    RawIn *in = rawin_open(path);
    if (!in) die("cannot read %s", path);
    char *text;
    size_t n;
    while (rawin_next(in, &text, &n)) score_line(text, n, path);
    rawin_close(in);
}

static int compare_f64(const void *a, const void *b) {
    f64 x = *(const f64 *)a, y = *(const f64 *)b;
    return (x > y) - (x < y);
}

static i32 find_arg(i32 n, char **args, const char *name) {
    for (i32 k = 0; k < n; k++)
        if (strcmp(args[k], name) == 0) return k;
    return -1;
}

static f64 env_number(const char *name, f64 fallback) {
    const char *text = getenv(name);
    if (!text || !*text) return fallback;
    char *end;
    f64 value = strtod(text, &end);
    if (end == text) die("%s is not a number: %s", name, text);
    return value;
}

static bool is_option(const char *arg) {
    return strcmp(arg, "--temperature") == 0 || strcmp(arg, "--floor") == 0 || strcmp(arg, "--moves") == 0
           || strcmp(arg, "--declare") == 0;
}

int main(int argc, char **argv) {
    i32 n = argc - 1, at_arg;
    char **args = argv + 1;
    if (n < 1) die("usage: ai_scores OUT.csv RAW.jsonl.gz... [--moves MOVES.csv] [--temperature 1.0] [--floor 0.05]");
    error_points = env_number("GORANK_ERROR", 2.0);
    diff_tau = env_number("GORANK_DIFFICULTY", error_points);
    const char *unit = getenv("GORANK_DIFFICULTY_UNIT");
    diff_winrate = unit && strcmp(unit, "winrate") == 0;
    if (diff_winrate) diff_tau = env_number("GORANK_DIFFICULTY_WR", 0.025);
    if ((at_arg = find_arg(n, args, "--temperature")) >= 0) {
        if (at_arg + 1 >= n) die("--temperature needs a value");
        temperature = strtod(args[at_arg + 1], NULL);
    }
    if ((at_arg = find_arg(n, args, "--floor")) >= 0) {
        if (at_arg + 1 >= n) die("--floor needs a value");
        prob_floor = strtod(args[at_arg + 1], NULL);
    }
    if ((at_arg = find_arg(n, args, "--moves")) >= 0) {
        if (at_arg + 1 >= n) die("--moves needs a file name");
        moves_path = args[at_arg + 1];
    }
    no_rank_mode = find_arg(n, args, "--no-rank") >= 0;
    if ((at_arg = find_arg(n, args, "--declare")) >= 0) {
        if (at_arg + 1 >= n) die("--declare needs a file name");
        load_declare(args[at_arg + 1]);
    }
    scores_path = args[0];
    for (i32 k = 1; k < n; k++) {
        size_t length = strlen(args[k]);
        bool raw = (length >= 3 && strcmp(args[k] + length - 3, ".gz") == 0) ||
                   (length >= 5 && strcmp(args[k] + length - 5, ".grpk") == 0);
        if (raw && !is_option(args[k - 1])) score_file(args[k]);
    }
    if (!n_score_rows) {
        puts("nothing scored");
        return 1;
    }
    flush_tables();
    if (moves_file) {
        if (fclose(moves_file) != 0) die("cannot write %s", moves_path);
        printf("%lld move rows -> %s\n", (long long)n_move_rows, moves_path);
    }
    if (fclose(scores_file) != 0) die("cannot write %s", scores_path);
    qsort(bayes, (size_t)n_bayes, sizeof *bayes, compare_f64);
#define QUANTILE(p) bayes[(i64)((p) * (f64)n_bayes) < n_bayes - 1 ? (i64)((p) * (f64)n_bayes) : n_bayes - 1]
    printf("%lld player-games -> %s; log Bayes factor: median %.2f, 90%% %.2f, 99%% %.2f, max %.2f; "
           "max P(assisted) > 0.5 in %lld player-games\n",
           (long long)n_score_rows, scores_path, QUANTILE(0.5), QUANTILE(0.9), QUANTILE(0.99), bayes[n_bayes - 1],
           (long long)n_assisted);
    return 0;
}
