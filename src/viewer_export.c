/* viewer_export: the data files of the local viewer (GoRanks/viewer/index.html) from the report, the per-move table
 * and the raw analysis files, in C. The same files as the earlier Python version (archived), byte for
 * byte, in bounded memory.
 *
 *   viewer_export REPORT.csv MOVES.csv [VIEWER_DIR] [--out DATA_DIR] [--perf PERFORMANCE.csv] [--timeline TIMELINE.csv]
 *       [--levels LEVELS.csv] [--measures CSV[,CSV...]] [--orig-ranks MOVES.csv] [--detail DETAIL.csv]
 *       [--raw RAW.jsonl.gz ...]
 *
 * Writes DATA_DIR/summary.js (every band and rank row, and each game's Overall row per player) and one
 * DATA_DIR/games/<id>.js per game: both players' per-move data, the game's report rows, its timeline and, from
 * --raw, the board (size, setup, moves, game info, ownership and good alternatives per position). DATA_DIR is
 * --out, or VIEWER_DIR/data, or viewer/data under the current directory. Job progress goes to
 * DATA_DIR/progress (GR_PROGRESS_PID names the owning process; no page reads it now). Everything after --raw is a
 * raw file. Each raw file's game headers are cached beside it (<raw>.roots.json).
 *
 * Memory: the tables are read as streams. Of the per-move table and the per-move levels only the byte ranges of
 * each game's rows are kept; a game's rows are read again when its file is written, one game at a time. Held for
 * every player-game: the Performance Rank, the original rank, the timeline stretches, the game header fields and
 * the per-game measures (--measures: the largest, about 16 bytes per value).
 *
 * Build: make (or gcc -O2 -std=c17 -I<yyjson src> -o viewer_export src/viewer_export.c <yyjson src>/yyjson.c -lz -lm)
 */
#define _POSIX_C_SOURCE 200809L   /* only for the "operating system" section below */
#define _FILE_OFFSET_BITS 64
#include "platform.h"   /* the OS-specific calls (first: it sets the feature macros) */
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <zlib.h>
#include "yyjson.h"
#include "rawin.h"

typedef int32_t i32;
typedef int64_t i64;
typedef uint32_t u32;
typedef uint64_t u64;
typedef double f64;

static void die(const char *what, const char *detail) {
    fprintf(stderr, "viewer_export: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    exit(1);
}

static void *xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}

static char *copy_text(const char *s, size_t n) {
    char *p = xrealloc(NULL, n + 1);
    memcpy(p, s, n);
    p[n] = 0;
    return p;
}

/* room for one more item in a growable array */
#define GROW(array, n, cap) \
    do { if ((n) >= (cap)) { (cap) = (cap) ? (cap) * 2 : 64; (array) = xrealloc((array), (size_t)(cap) * sizeof *(array)); } } while (0)

/* ---- operating system: through platform.h ---- */
static void make_dirs(const char *path) { plat_mkdirs(path); }   /* mkdir -p; a failure shows when the first file is written */

static char **list_dir(const char *dir, i32 *n) {   /* the names, read before anything is removed */
    char **names = NULL;
    i32 cap = 0;
    *n = 0;
    DIR *d = opendir(dir);
    if (!d) return NULL;
    for (struct dirent *e; (e = readdir(d)) != NULL;) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        GROW(names, *n, cap);
        names[(*n)++] = copy_text(e->d_name, strlen(e->d_name));
    }
    closedir(d);
    return names;
}

static bool file_time(const char *path, i64 *ns) { int64_t t; if (!plat_mtime_ns(path, &t)) return false; *ns = t; return true; }
static bool file_exists(const char *path) { struct stat st; return stat(path, &st) == 0; }
static void file_seek(FILE *f, i64 at) { if (fseeko(f, (off_t)at, SEEK_SET) != 0) die("cannot seek", NULL); }
static i64 own_pid(void) { return plat_pid(); }
static bool process_alive(i64 pid) { return plat_pid_alive(pid); }
static f64 now_seconds(void) { return plat_wall(); }

/* ---- text buffers ---- */

typedef struct { char *p; size_t n, cap; } Buf;

static void buf_room(Buf *b, size_t more) {
    if (b->n + more + 1 > b->cap) {
        b->cap = (b->n + more + 1) * 2 + 64;
        b->p = xrealloc(b->p, b->cap);
    }
}
static void buf_put(Buf *b, const char *s, size_t n) { buf_room(b, n); memcpy(b->p + b->n, s, n); b->n += n; }
static void buf_puts(Buf *b, const char *s) { buf_put(b, s, strlen(s)); }
static void buf_putc(Buf *b, char c) { buf_room(b, 1); b->p[b->n++] = c; }
static char *buf_text(Buf *b) { buf_room(b, 0); b->p[b->n] = 0; return b->p; }   /* NUL-terminated */

static bool read_file(const char *path, Buf *b) {
    FILE *f = fopen(path, "rb");
    b->n = 0;
    if (!f) return false;
    for (;;) {
        buf_room(b, 65536);
        size_t got = fread(b->p + b->n, 1, 65536, f);
        b->n += got;
        if (got < 65536) break;
    }
    bool ok = !ferror(f);
    fclose(f);
    return ok;
}

static void write_file(const char *path, const Buf *b) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    if (fwrite(b->p, 1, b->n, f) != b->n || fclose(f) != 0) die("cannot write", path);
}

/* ---- numbers and text as Python reads and writes them ---- */

static bool py_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f); }
static bool digit(char c) { return c >= '0' && c <= '9'; }
static char lower(char c) { return c >= 'A' && c <= 'Z' ? (char)(c + 32) : c; }

static bool same_word(const char *s, size_t n, const char *word) {   /* ignoring case */
    if (strlen(word) != n) return false;
    for (size_t k = 0; k < n; k++)
        if (lower(s[k]) != word[k]) return false;
    return true;
}

/* digits with single underscores between them (Python's rule); copies the digits to `clean` */
static const char *digit_part(const char *s, Buf *clean) {
    if (!digit(*s)) return NULL;
    for (;;) {
        buf_putc(clean, *s++);
        if (*s == '_' && digit(s[1])) s++;
        if (!digit(*s)) return s;
    }
}

static bool py_float(const char *s, f64 *out) {   /* float(s); false where Python raises ValueError */
    static Buf clean;
    size_t n = strlen(s);
    while (n && py_space(s[n - 1])) n--;
    while (n && py_space(*s)) { s++; n--; }
    const char *end = s + n;
    clean.n = 0;
    if (*s == '+' || *s == '-') buf_putc(&clean, *s++);
    size_t left = (size_t)(end - s);
    if (same_word(s, left, "inf") || same_word(s, left, "infinity")) { *out = clean.n && clean.p[0] == '-' ? -INFINITY : INFINITY; return true; }
    if (same_word(s, left, "nan")) { *out = NAN; return true; }
    const char *c = s;
    if (digit(*c)) {
        c = digit_part(c, &clean);
        if (*c == '.') {
            buf_putc(&clean, *c++);
            if (digit(*c)) c = digit_part(c, &clean);
        }
    } else if (*c == '.' && digit(c[1])) {
        buf_putc(&clean, *c++);
        c = digit_part(c, &clean);
    } else return false;
    if (*c == 'e' || *c == 'E') {
        buf_putc(&clean, *c++);
        if (*c == '+' || *c == '-') buf_putc(&clean, *c++);
        c = digit_part(c, &clean);
        if (!c) return false;
    }
    if (c != end) return false;
    *out = strtod(buf_text(&clean), NULL);
    return true;
}

static bool py_int(const char *s, i64 *out) {   /* int(s) */
    size_t n = strlen(s);
    while (n && py_space(s[n - 1])) n--;
    while (n && py_space(*s)) { s++; n--; }
    const char *end = s + n;
    bool negative = *s == '-';
    if (*s == '+' || *s == '-') s++;
    if (!digit(*s)) return false;
    i64 x = 0;
    for (;;) {
        if (x > (INT64_MAX - 9) / 10) die("an integer too large", s);
        x = x * 10 + (*s++ - '0');
        if (*s == '_' && digit(s[1])) s++;
        if (!digit(*s)) break;
    }
    if (s != end) return false;
    *out = negative ? -x : x;
    return true;
}

static f64 need_float(const char *v, const char *column) {
    f64 x;
    if (!v || !py_float(v, &x)) die("not a number in column", column);
    return x;
}

static i64 need_int(const char *v, const char *column) {
    i64 x;
    if (!v || !py_int(v, &x)) die("not an integer in column", column);
    return x;
}

static f64 py_round(f64 x, i32 digits) {   /* round(x, digits): correctly rounded in decimal, then read back */
    char text[400];
    if (!isfinite(x)) return x;
    snprintf(text, sizeof text, "%.*f", digits, x);
    return strtod(text, NULL);
}

static void put_float(Buf *b, f64 x) {   /* repr(x): the shortest text that reads back as x */
    char text[48];
    if (isnan(x)) { buf_puts(b, "NaN"); return; }
    if (isinf(x)) { buf_puts(b, x > 0 ? "Infinity" : "-Infinity"); return; }
    if (x == floor(x) && fabs(x) < 1e16) snprintf(text, sizeof text, "%.1f", x);
    else
        for (i32 digits = 1; digits <= 17; digits++) {
            snprintf(text, sizeof text, "%.*g", digits, x);
            if (strtod(text, NULL) == x) break;
        }
    buf_puts(b, text);
}

static void put_int(Buf *b, i64 x) {
    char text[32];
    snprintf(text, sizeof text, "%lld", (long long)x);
    buf_puts(b, text);
}

/* a JSON string as json.dumps writes it: everything outside printable ASCII as \uXXXX */
static void put_string(Buf *b, const char *s, size_t n) {
    static const char HEX[] = "0123456789abcdef";
    buf_putc(b, '"');
    for (size_t k = 0; k < n;) {
        unsigned char c = (unsigned char)s[k];
        u64 point = c;
        size_t len = 1;
        if (c >= 0xF0 && k + 3 < n) { point = ((u64)(c & 0x07) << 18) | ((u64)(s[k + 1] & 0x3F) << 12) | ((u64)(s[k + 2] & 0x3F) << 6) | (u64)(s[k + 3] & 0x3F); len = 4; }
        else if (c >= 0xE0 && c < 0xF0 && k + 2 < n) { point = ((u64)(c & 0x0F) << 12) | ((u64)(s[k + 1] & 0x3F) << 6) | (u64)(s[k + 2] & 0x3F); len = 3; }
        else if (c >= 0xC0 && c < 0xE0 && k + 1 < n) { point = ((u64)(c & 0x1F) << 6) | (u64)(s[k + 1] & 0x3F); len = 2; }
        k += len;
        if (point == '"') buf_puts(b, "\\\"");
        else if (point == '\\') buf_puts(b, "\\\\");
        else if (point == '\n') buf_puts(b, "\\n");
        else if (point == '\r') buf_puts(b, "\\r");
        else if (point == '\t') buf_puts(b, "\\t");
        else if (point == '\b') buf_puts(b, "\\b");
        else if (point == '\f') buf_puts(b, "\\f");
        else if (point >= 0x20 && point < 0x7F) buf_putc(b, (char)point);
        else {
            u64 units[2] = {point, 0};
            i32 n_units = 1;
            if (point >= 0x10000) {   /* a surrogate pair */
                units[0] = 0xD800 + ((point - 0x10000) >> 10);
                units[1] = 0xDC00 + ((point - 0x10000) & 0x3FF);
                n_units = 2;
            }
            for (i32 u = 0; u < n_units; u++) {
                buf_puts(b, "\\u");
                for (i32 shift = 12; shift >= 0; shift -= 4) buf_putc(b, HEX[(units[u] >> shift) & 15]);
            }
        }
    }
    buf_putc(b, '"');
}

static void put_text(Buf *b, const char *s) { put_string(b, s, strlen(s)); }

/* num(v) of the Python: empty -> null, a whole number written without a point -> integer, another number -> float,
 * anything else stays text. True when a number was written (its value in *x). */
static bool put_num(Buf *b, const char *v, f64 *x) {
    *x = 0;
    if (!v || !*v) { buf_puts(b, "null"); return false; }
    if (!py_float(v, x)) { put_text(b, v); return false; }
    if (isfinite(*x) && *x == floor(*x) && !strchr(v, '.')) {
        char text[400];
        if (fabs(*x) < 1e18) put_int(b, (i64)*x);
        else { snprintf(text, sizeof text, "%.0f", *x); buf_puts(b, text); }
    } else put_float(b, *x);
    return true;
}

/* a parsed JSON value written back as json.dump does, with the given separators */
static void put_json(Buf *b, yyjson_val *v, const char *item_sep, const char *key_sep) {
    size_t at, max;
    yyjson_val *key, *item;
    switch (yyjson_get_type(v)) {
    case YYJSON_TYPE_NULL: buf_puts(b, "null"); break;
    case YYJSON_TYPE_BOOL: buf_puts(b, yyjson_get_bool(v) ? "true" : "false"); break;
    case YYJSON_TYPE_RAW: buf_put(b, yyjson_get_raw(v), yyjson_get_len(v)); break;   /* an integer beyond 64 bits */
    case YYJSON_TYPE_NUM:
        if (yyjson_is_real(v)) put_float(b, yyjson_get_real(v));
        else if (yyjson_is_sint(v)) put_int(b, yyjson_get_sint(v));
        else { char text[32]; snprintf(text, sizeof text, "%llu", (unsigned long long)yyjson_get_uint(v)); buf_puts(b, text); }
        break;
    case YYJSON_TYPE_STR: put_string(b, yyjson_get_str(v), yyjson_get_len(v)); break;
    case YYJSON_TYPE_ARR:
        buf_putc(b, '[');
        yyjson_arr_foreach(v, at, max, item) {
            if (at) buf_puts(b, item_sep);
            put_json(b, item, item_sep, key_sep);
        }
        buf_putc(b, ']');
        break;
    case YYJSON_TYPE_OBJ:
        buf_putc(b, '{');
        yyjson_obj_foreach(v, at, max, key, item) {
            if (at) buf_puts(b, item_sep);
            put_string(b, yyjson_get_str(key), yyjson_get_len(key));
            buf_puts(b, key_sep);
            put_json(b, item, item_sep, key_sep);
        }
        buf_putc(b, '}');
        break;
    default: buf_puts(b, "null"); break;
    }
}

static bool truthy(yyjson_val *v) {   /* Python's bool(v) */
    switch (yyjson_get_type(v)) {
    case YYJSON_TYPE_NONE: case YYJSON_TYPE_NULL: return false;
    case YYJSON_TYPE_BOOL: return yyjson_get_bool(v);
    case YYJSON_TYPE_NUM: return yyjson_get_num(v) != 0;
    case YYJSON_TYPE_STR: return yyjson_get_len(v) > 0;
    case YYJSON_TYPE_ARR: return yyjson_arr_size(v) > 0;
    case YYJSON_TYPE_OBJ: return yyjson_obj_size(v) > 0;
    default: return true;
    }
}

#define JSON_FLAGS (YYJSON_READ_ALLOW_INF_AND_NAN | YYJSON_READ_BIGNUM_AS_RAW)

/* the game's id: the file name with every character outside A-Z a-z 0-9 _ . - replaced by _ */
static void game_id(Buf *b, const char *file, size_t n) {
    b->n = 0;
    for (size_t k = 0; k < n; k++) {
        unsigned char c = (unsigned char)file[k];
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || digit((char)c) || c == '_' || c == '.' || c == '-') buf_putc(b, (char)c);
        else if (c < 0x80 || c >= 0xC0) buf_putc(b, '_');   /* one _ per character, not per byte */
    }
    buf_text(b);
}

/* ---- a table of text keys that keeps the order they were added in (keys may hold NUL separators) ---- */

typedef struct { Buf keys; size_t *at, *len; i32 n, cap, *slot, n_slot; } Map;   /* key k: len[k] bytes at keys.p + at[k] */

static u64 hash_bytes(const char *s, size_t n) {
    u64 h = 0xCBF29CE484222325ULL;
    for (size_t k = 0; k < n; k++) h = (h ^ (unsigned char)s[k]) * 0x100000001B3ULL;
    return h ^ (h >> 29);
}

static i32 map_get(const Map *m, const char *key, size_t n) {
    if (!m->n_slot) return -1;
    u64 at = hash_bytes(key, n) & (u64)(m->n_slot - 1);
    while (m->slot[at] >= 0) {
        i32 id = m->slot[at];
        if (m->len[id] == n && !memcmp(m->keys.p + m->at[id], key, n)) return id;
        at = (at + 1) & (u64)(m->n_slot - 1);
    }
    return -1;
}

static i32 map_put(Map *m, const char *key, size_t n, bool *added) {
    i32 id = map_get(m, key, n);
    if (added) *added = id < 0;
    if (id >= 0) return id;
    if ((m->n + 1) * 2 > m->n_slot) {
        m->n_slot = m->n_slot ? m->n_slot * 2 : 256;
        m->slot = xrealloc(m->slot, (size_t)m->n_slot * sizeof *m->slot);
        for (i32 k = 0; k < m->n_slot; k++) m->slot[k] = -1;
        for (i32 k = 0; k < m->n; k++) {
            u64 at = hash_bytes(m->keys.p + m->at[k], m->len[k]) & (u64)(m->n_slot - 1);
            while (m->slot[at] >= 0) at = (at + 1) & (u64)(m->n_slot - 1);
            m->slot[at] = k;
        }
    }
    if (m->n == m->cap) {
        m->cap = m->cap ? m->cap * 2 : 64;
        m->at = xrealloc(m->at, (size_t)m->cap * sizeof *m->at);
        m->len = xrealloc(m->len, (size_t)m->cap * sizeof *m->len);
    }
    id = m->n++;
    m->at[id] = m->keys.n;
    m->len[id] = n;
    buf_put(&m->keys, key, n);
    buf_putc(&m->keys, 0);   /* so that a key without separators reads as C text */
    u64 at = hash_bytes(key, n) & (u64)(m->n_slot - 1);
    while (m->slot[at] >= 0) at = (at + 1) & (u64)(m->n_slot - 1);
    m->slot[at] = id;
    return id;
}

/* a key of several parts, NUL between them */
static Buf key_buf;

/* ---- CSV as Python's csv module reads a text file: quotes, and \r, \n or \r\n ends a row ---- */

typedef struct {
    FILE *f;                       /* NULL: the bytes in `block` are everything */
    char *block; size_t at, len, block_cap;
    i64 base;                      /* the file offset of block[0] */
    Buf text; size_t *field; i32 n, cap;   /* the row: fields as NUL-terminated text */
    char **names; i32 n_names;     /* the header */
    i64 row_start, row_end;        /* the row's bytes in the file */
} Csv;

static int csv_byte(Csv *c) {
    if (c->at == c->len) {
        if (!c->f) return -1;
        c->base += (i64)c->len;
        c->len = fread(c->block, 1, c->block_cap, c->f);
        c->at = 0;
        if (!c->len) return -1;
    }
    return (unsigned char)c->block[c->at++];
}

static void csv_newline(Csv *c, int ch) {   /* \r\n is one line end */
    if (ch != '\r') return;
    int next = csv_byte(c);
    if (next >= 0 && next != '\n') c->at--;
}

static void csv_end_field(Csv *c) {
    buf_putc(&c->text, 0);
    GROW(c->field, c->n + 1, c->cap);
    c->field[++c->n] = c->text.n;
}

static bool csv_row(Csv *c) {   /* the next row that is not an empty line */
    enum { START, PLAIN, QUOTED, QUOTE_SEEN } state = START;
    int ch = csv_byte(c);
    while (ch == '\n' || ch == '\r') ch = csv_byte(c);
    if (ch < 0) return false;
    c->row_start = c->base + (i64)c->at - 1;
    c->text.n = 0;
    c->n = 0;
    GROW(c->field, 1, c->cap);
    c->field[0] = 0;
    for (;; ch = csv_byte(c)) {
        bool line_end = ch == '\n' || ch == '\r';
        if (ch < 0) { csv_end_field(c); break; }
        if (state == QUOTED) {
            if (ch == '"') state = QUOTE_SEEN;
            else if (line_end) { csv_newline(c, ch); buf_putc(&c->text, '\n'); }
            else buf_putc(&c->text, (char)ch);
            continue;
        }
        if (line_end) { csv_end_field(c); csv_newline(c, ch); break; }
        if (ch == ',') { csv_end_field(c); state = START; }
        else if (ch == '"' && state == START) state = QUOTED;
        else if (ch == '"' && state == QUOTE_SEEN) { buf_putc(&c->text, '"'); state = QUOTED; }
        else { buf_putc(&c->text, (char)ch); state = PLAIN; }
    }
    c->row_end = c->base + (i64)c->at;
    return true;
}

static void csv_open(Csv *c, const char *path) {   /* reads the header */
    memset(c, 0, sizeof *c);
    c->f = fopen(path, "rb");
    if (!c->f) die("cannot read", path);
    c->block_cap = 1 << 16;
    c->block = xrealloc(NULL, c->block_cap);
    if (!csv_row(c)) return;
    c->n_names = c->n;
    c->names = xrealloc(NULL, (size_t)c->n * sizeof *c->names);
    for (i32 k = 0; k < c->n; k++) c->names[k] = copy_text(c->text.p + c->field[k], strlen(c->text.p + c->field[k]));
}

static void csv_close(Csv *c) {   /* the header names stay: records point at them */
    if (c->f) fclose(c->f);
    free(c->block); free(c->text.p); free(c->field);
    c->f = NULL; c->block = NULL; c->text = (Buf){0}; c->field = NULL; c->cap = 0;
}

static void csv_memory(Csv *c, char *bytes, size_t n) {   /* rows (no header) from bytes already read */
    c->f = NULL; c->block = bytes; c->at = 0; c->len = n; c->base = 0;
}

static i32 csv_column(const Csv *c, const char *name) {   /* the last column of that name (a dict keeps the last), or -1 */
    for (i32 k = c->n_names - 1; k >= 0; k--)
        if (!strcmp(c->names[k], name)) return k;
    return -1;
}

static i32 csv_need(const Csv *c, const char *name, const char *path) {
    i32 k = csv_column(c, name);
    if (k < 0) { fprintf(stderr, "viewer_export: no column %s in %s\n", name, path); exit(1); }
    return k;
}

/* the field; NULL when the column is not there or the row is short (Python's None) */
static const char *csv_get(const Csv *c, i32 column) { return column >= 0 && column < c->n ? c->text.p + c->field[column] : NULL; }
static const char *csv_text(const Csv *c, i32 column) { const char *v = csv_get(c, column); return v ? v : ""; }

/* ---- byte ranges of a table's rows, to read a game's rows again later ---- */

typedef struct { i64 off, len; i32 next; } Extent;
typedef struct { i32 head, tail; } Span;
static Extent *extents;
static i32 n_extents, cap_extents;
static const Span NO_SPAN = {-1, -1};

static void span_add(Span *s, i64 off, i64 len) {
    if (s->tail >= 0 && extents[s->tail].off + extents[s->tail].len == off) { extents[s->tail].len += len; return; }
    GROW(extents, n_extents, cap_extents);
    extents[n_extents] = (Extent){off, len, -1};
    if (s->tail >= 0) extents[s->tail].next = n_extents;
    else s->head = n_extents;
    s->tail = n_extents++;
}

static void span_read(FILE *f, Span s, Buf *b) {
    b->n = 0;
    for (i32 e = s.head; e >= 0; e = extents[e].next) {
        buf_room(b, (size_t)extents[e].len);
        file_seek(f, extents[e].off);
        if (fread(b->p + b->n, 1, (size_t)extents[e].len, f) != (size_t)extents[e].len) die("a table changed while it was read", NULL);
        b->n += (size_t)extents[e].len;
    }
}

/* ---- job progress: one small file per job and an index of all jobs (progress.js) ---- */

#define KEEP_DONE 3600
static Buf progress_dir;

typedef struct { const char *name, *unit; i64 total, count, pid; f64 started, last; Buf path; } Progress;   /* total < 0: unknown */

static bool write_atomic(const char *path, const Buf *text) {
    static Buf tmp;
    char pid[32];
    snprintf(pid, sizeof pid, ".%lld.tmp", (long long)own_pid());
    tmp.n = 0; buf_puts(&tmp, path); buf_puts(&tmp, pid);
    FILE *f = fopen(buf_text(&tmp), "wb");
    if (!f) return false;
    bool ok = fwrite(text->p, 1, text->n, f) == text->n;
    ok = fclose(f) == 0 && ok;
    return ok && plat_rename(tmp.p, path) == 0;
}

static void progress_index(void) {   /* progress.js = every job's state in one script */
    static Buf path, text, out;
    i32 n_names, n_jobs = 0;
    char **names = list_dir(buf_text(&progress_dir), &n_names);
    yyjson_doc **jobs = xrealloc(NULL, (size_t)(n_names + 1) * sizeof *jobs);
    f64 now = now_seconds();
    for (i32 k = 0; k < n_names; k++) {
        size_t len = strlen(names[k]);
        if (len < 5 || strcmp(names[k] + len - 5, ".json")) continue;
        path.n = 0; buf_puts(&path, progress_dir.p); buf_putc(&path, '/'); buf_puts(&path, names[k]);
        if (!read_file(buf_text(&path), &text)) continue;
        yyjson_doc *doc = yyjson_read(text.p, text.n, JSON_FLAGS);
        yyjson_val *j = yyjson_doc_get_root(doc);
        if (!yyjson_is_obj(j)) { yyjson_doc_free(doc); continue; }
        yyjson_val *finished = yyjson_obj_get(j, "finished"), *pid = yyjson_obj_get(j, "pid");
        bool old = truthy(finished) && now - yyjson_get_num(finished) > KEEP_DONE;
        bool dead = !truthy(finished) && truthy(pid) && !(yyjson_is_num(pid) && process_alive((i64)yyjson_get_num(pid)));
        if (old || dead) { remove(path.p); yyjson_doc_free(doc); continue; }   /* finished long ago, or stopped: not "running" */
        f64 started = yyjson_get_num(yyjson_obj_get(j, "started"));
        i32 at = n_jobs++;
        for (; at > 0 && yyjson_get_num(yyjson_obj_get(yyjson_doc_get_root(jobs[at - 1]), "started")) > started; at--) jobs[at] = jobs[at - 1];
        jobs[at] = doc;
    }
    out.n = 0;
    buf_puts(&out, "window.GR_PROGRESS = {\"now\": ");
    put_float(&out, now);
    buf_puts(&out, ", \"jobs\": [");
    for (i32 k = 0; k < n_jobs; k++) {
        if (k) buf_puts(&out, ", ");
        put_json(&out, yyjson_doc_get_root(jobs[k]), ", ", ": ");
        yyjson_doc_free(jobs[k]);
    }
    buf_puts(&out, "]};\n");
    path.n = 0; buf_puts(&path, progress_dir.p); buf_puts(&path, "/progress.js");
    write_atomic(buf_text(&path), &out);
    for (i32 k = 0; k < n_names; k++) free(names[k]);
    free(names); free(jobs);
}

static void progress_save(Progress *p, bool force, f64 finished) {   /* finished: the time, or < 0 while running */
    static Buf text;
    f64 now = now_seconds();
    if (!force && now - p->last < 1.0) return;   /* at most about once a second */
    p->last = now;
    text.n = 0;
    buf_puts(&text, "{\"name\": "); put_text(&text, p->name);
    buf_puts(&text, ", \"total\": ");
    if (p->total < 0) buf_puts(&text, "null"); else put_int(&text, p->total);
    buf_puts(&text, ", \"count\": "); put_int(&text, p->count);
    buf_puts(&text, ", \"unit\": "); put_text(&text, p->unit);
    buf_puts(&text, ", \"started\": "); put_float(&text, p->started);
    buf_puts(&text, ", \"updated\": "); put_float(&text, now);
    buf_puts(&text, ", \"finished\": ");
    if (finished >= 0) put_float(&text, finished); else buf_puts(&text, "null");
    buf_puts(&text, ", \"pid\": "); put_int(&text, p->pid);
    buf_putc(&text, '}');
    if (write_atomic(buf_text(&p->path), &text)) progress_index();   /* progress is a convenience: failures are ignored */
}

static void progress_start(Progress *p, const char *name, i64 total, const char *unit) {
    memset(p, 0, sizeof *p);
    make_dirs(buf_text(&progress_dir));
    p->name = name; p->unit = unit; p->total = total; p->started = now_seconds();
    const char *owner = getenv("GR_PROGRESS_PID");   /* the long-running process the job belongs to */
    if (!owner || !*owner) p->pid = own_pid();
    else if (!py_int(owner, &p->pid)) die("GR_PROGRESS_PID is not a number", owner);
    buf_puts(&p->path, progress_dir.p); buf_putc(&p->path, '/');
    i32 written = 0;
    bool gap = false;
    for (const char *c = name; *c && written < 60; c++) {   /* runs of other characters become one _ */
        bool keep = (*c >= 'A' && *c <= 'Z') || (*c >= 'a' && *c <= 'z') || digit(*c) || *c == '_' || *c == '-';
        if (!keep && gap) continue;
        buf_putc(&p->path, keep ? *c : '_');
        gap = !keep;
        written++;
    }
    char tail[40];
    snprintf(tail, sizeof tail, "_%lld.json", (long long)p->pid);
    buf_puts(&p->path, tail);
    progress_save(p, true, -1);
    p->last = 0.0;   /* the first step right after creation is written too */
}

static void progress_set(Progress *p, i64 count) { p->count = count; progress_save(p, false, -1); }
static void progress_done(Progress *p) { if (p->total >= 0) p->count = p->total; progress_save(p, true, now_seconds()); }

/* ---- ranks: the declared rank's value and the 15k-9d range ---- */

#define MAX_RANK_GAP 2
#define NO_RANK INT32_MIN

/* strip and lower-case `text`; then its digits and the first character after as many characters as it has digits */
static void rank_parts(const char *text, Buf *t, Buf *digits, char *unit) {
    size_t n = strlen(text);
    while (n && py_space(text[n - 1])) n--;
    while (n && py_space(*text)) { text++; n--; }
    t->n = 0; digits->n = 0;
    for (size_t k = 0; k < n; k++) {
        buf_putc(t, lower(text[k]));
        if (digit(text[k])) buf_putc(digits, text[k]);
    }
    const char *c = buf_text(t);
    for (size_t skip = digits->n; skip && *c; skip--) {   /* characters, not bytes */
        c++;
        while (((unsigned char)*c & 0xC0) == 0x80) c++;
    }
    while (py_space(*c)) c++;
    *unit = (unsigned char)*c < 0x80 ? *c : '?';   /* 0 when nothing follows */
    buf_text(digits);
}

static i64 small_int(const Buf *digits) {   /* the number, capped (only compared with small limits) */
    i64 x = 0;
    for (size_t k = 0; k < digits->n && x < 1000000000; k++) x = x * 10 + (digits->p[k] - '0');
    return x;
}

static bool weak_player(const char *declared) {   /* outside 15k-9d: weaker than 15k, above 9d, or a professional */
    static Buf t, digits;
    char unit;
    rank_parts(declared, &t, &digits, &unit);
    return (digits.n && unit == 'k' && small_int(&digits) > 15) || (digits.n && unit == 'd' && small_int(&digits) > 9) || unit == 'p';
}

static i32 rank_value(const char *declared) {   /* 1k = 0, 1d = 1, professionals 10..12; NO_RANK when unknown */
    static Buf text, t, digits;
    char unit;
    text.n = 0;
    for (const char *c = declared; *c;) {   /* Fox: 10级 = 10k, 9段 = 9d */
        if (!strncmp(c, "\xE7\xBA\xA7", 3)) { buf_putc(&text, 'k'); c += 3; }
        else if (!strncmp(c, "\xE6\xAE\xB5", 3)) { buf_putc(&text, 'd'); c += 3; }
        else buf_putc(&text, *c++);
    }
    rank_parts(buf_text(&text), &t, &digits, &unit);
    if (!strcmp(t.p, "pro")) return 10;   /* the report's labels above 9d */
    if (!strcmp(t.p, "top pro")) return 11;
    if (!strcmp(t.p, "ai")) return 12;
    if (!digits.n || (unit && unit != 'k' && unit != 'd' && unit != 'p')) return NO_RANK;
    i64 n = small_int(&digits);
    return (i32)(unit == 'k' ? 1 - n : unit == 'd' ? n : 9 + (n < 1 ? 1 : n > 3 ? 3 : n));
}

/* ---- what is held for every game and player ---- */

typedef struct { i32 file; bool partial, wide, written; Span moves, rows; } Game;   /* file: its first file name */
typedef struct { i32 rank[2]; bool seen[2]; } Players;                                /* B, W of one file */
typedef struct { i64 handicap; size_t komi, black, white, date; } Root;               /* header fields as JSON text */
typedef struct { f64 rank, sd, split; bool has_split; } Perf;
typedef struct { i64 start, end; f64 rank, sd; i32 next; } Stretch;
typedef struct { i32 key, next; f64 value; } Cell;        /* one measure value; `key` indexes x_names */
typedef struct { i32 key, next; f64 total; i64 n; } SumCell;
typedef struct { i32 head, tail; } List;
typedef struct { FILE *f; const char *path; Map files; Span *span; i32 cap, c_file, c_color, c_move, c_level; } LevelTable;

static Map game_ids, file_ids, root_ids, perf_ids, orig_ids, tl_ids, measure_ids, x_ids, sum_ids, detail_ids;
static Game *games;         static i32 cap_games;
static Players *players;    static i32 cap_players;
static Root *roots;         static i32 cap_roots;
static Buf root_text;
static Perf *perfs;         static i32 cap_perfs;
static size_t *origs;       static i32 cap_origs;
static Buf orig_text;
static List *tl_lists;      static i32 cap_tl_lists;
static Stretch *stretches;  static i32 n_stretches, cap_stretches;
static List *measure_lists; static i32 cap_measure_lists;
static Cell *cells;         static i32 n_cells, cap_cells;
static char **x_names;      static i32 cap_x_names;
static List *sum_lists;     static i32 cap_sum_lists;
static SumCell *sum_cells;  static i32 n_sum_cells, cap_sum_cells;
static char **detail_names; static i32 n_detail_names;
static f64 *detail_values;  static bool *detail_has;  static i32 cap_details;
static LevelTable level_tables[2];
static i32 n_level_tables;
static bool have_perf, have_orig, have_detail, have_measures;

static const char *map_key(const Map *m, i32 id) { return m->keys.p + m->at[id]; }

static i32 x_key(const char *name) {   /* the id of a measure's name ("x_...") */
    bool added;
    i32 id = map_put(&x_ids, name, strlen(name), &added);
    if (added) {
        GROW(x_names, id, cap_x_names);
        x_names[id] = copy_text(name, strlen(name));
    }
    return id;
}

static void key_player(const char *file, size_t file_n, const char *color) {   /* (file, colour) */
    key_buf.n = 0;
    buf_put(&key_buf, file, file_n); buf_putc(&key_buf, 0); buf_puts(&key_buf, color);
}

/* ---- the side tables ---- */

static void read_timeline(const char *path) {
    Csv c;
    csv_open(&c, path);
    i32 c_file = csv_need(&c, "file", path), c_color = csv_need(&c, "color", path), c_start = csv_need(&c, "start", path),
        c_end = csv_need(&c, "end", path), c_rank = csv_need(&c, "rank", path), c_sd = csv_need(&c, "sd", path);
    while (csv_row(&c)) {
        bool added;
        const char *file = csv_text(&c, c_file);
        key_player(file, strlen(file), csv_text(&c, c_color));
        i32 id = map_put(&tl_ids, key_buf.p, key_buf.n, &added);
        if (added) { GROW(tl_lists, id, cap_tl_lists); tl_lists[id] = (List){-1, -1}; }
        GROW(stretches, n_stretches, cap_stretches);
        stretches[n_stretches] = (Stretch){need_int(csv_get(&c, c_start), "start"), need_int(csv_get(&c, c_end), "end"),
                                           need_float(csv_get(&c, c_rank), "rank"), need_float(csv_get(&c, c_sd), "sd"), -1};
        if (tl_lists[id].tail >= 0) stretches[tl_lists[id].tail].next = n_stretches;
        else tl_lists[id].head = n_stretches;
        tl_lists[id].tail = n_stretches++;
    }
    csv_close(&c);
}

/* the per-move levels: only where each file's rows are; the table stays open to read them game by game */
static void index_levels(const char *path) {
    if (!file_exists(path)) return;
    LevelTable *t = &level_tables[n_level_tables++];
    Csv c;
    csv_open(&c, path);
    t->path = path;
    t->c_file = csv_need(&c, "file", path); t->c_color = csv_need(&c, "color", path);
    t->c_move = csv_need(&c, "move", path); t->c_level = csv_need(&c, "level", path);
    while (csv_row(&c)) {
        bool added;
        const char *file = csv_text(&c, t->c_file);
        i32 id = map_put(&t->files, file, strlen(file), &added);
        if (added) { GROW(t->span, id, t->cap); t->span[id] = NO_SPAN; }
        span_add(&t->span[id], c.row_start, c.row_end - c.row_start);
    }
    t->f = c.f;
    c.f = NULL;
    csv_close(&c);
}

static void read_perf(const char *path) {
    Csv c;
    csv_open(&c, path);
    i32 c_file = csv_need(&c, "file", path), c_color = csv_need(&c, "color", path), c_rank = csv_need(&c, "performance", path),
        c_sd = csv_need(&c, "performance_sd", path), c_split = csv_column(&c, "disagreement");
    while (csv_row(&c)) {
        bool added;
        const char *file = csv_text(&c, c_file), *split = csv_get(&c, c_split);
        key_player(file, strlen(file), csv_text(&c, c_color));
        Perf p = {need_float(csv_get(&c, c_rank), "performance"), need_float(csv_get(&c, c_sd), "performance_sd"), 0, split && *split};
        if (p.has_split) p.split = need_float(split, "disagreement");
        i32 id = map_put(&perf_ids, key_buf.p, key_buf.n, &added);
        GROW(perfs, id, cap_perfs);
        perfs[id] = p;
    }
    csv_close(&c);
}

static void read_measures(const char *path) {   /* (file, colour, phase) -> the row's numbers, each rounded to 4 places */
    Csv c;
    csv_open(&c, path);
    i32 c_file = csv_need(&c, "file", path), c_color = csv_need(&c, "color", path), c_phase = csv_column(&c, "phase");
    i32 *key = xrealloc(NULL, (size_t)c.n_names * sizeof *key);
    static Buf name;
    for (i32 k = 0; k < c.n_names; k++) {
        const char *col = c.names[k];
        key[k] = -1;
        if (!strcmp(col, "file") || !strcmp(col, "color") || !strcmp(col, "phase") || !strcmp(col, "positions")) continue;
        name.n = 0; buf_puts(&name, "x_"); buf_puts(&name, col);
        key[k] = x_key(buf_text(&name));
    }
    while (csv_row(&c)) {
        bool added;
        const char *phase = csv_get(&c, c_phase);
        const char *file = csv_text(&c, c_file);
        key_player(file, strlen(file), csv_text(&c, c_color));
        buf_putc(&key_buf, 0); buf_puts(&key_buf, phase && *phase ? phase : "overall");
        i32 id = map_put(&measure_ids, key_buf.p, key_buf.n, &added);
        if (added) { GROW(measure_lists, id, cap_measure_lists); measure_lists[id] = (List){-1, -1}; }
        for (i32 k = 0; k < c.n_names && k < c.n; k++) {
            f64 x;
            const char *v = csv_get(&c, k);
            if (key[k] < 0 || !*v || !py_float(v, &x)) continue;
            x = py_round(x, 4);
            i32 at = measure_lists[id].head;
            while (at >= 0 && cells[at].key != key[k]) at = cells[at].next;
            if (at >= 0) { cells[at].value = x; continue; }   /* a later row of the same player and phase replaces it */
            GROW(cells, n_cells, cap_cells);
            cells[n_cells] = (Cell){key[k], -1, x};
            if (measure_lists[id].tail >= 0) cells[measure_lists[id].tail].next = n_cells;
            else measure_lists[id].head = n_cells;
            measure_lists[id].tail = n_cells++;
        }
    }
    free(key);
    csv_close(&c);
}

/* the server's own declared rank where it differs from the aligned one (the first such row of each player) */
static void read_orig_ranks(const char *path) {
    Csv c;
    csv_open(&c, path);
    i32 c_file = csv_need(&c, "file", path), c_color = csv_need(&c, "color", path), c_orig = csv_column(&c, "declared_orig"),
        c_declared = csv_column(&c, "declared");
    while (csv_row(&c)) {
        bool added;
        const char *orig = csv_get(&c, c_orig), *declared = csv_get(&c, c_declared);
        if (!orig || !*orig || (declared && !strcmp(orig, declared))) continue;
        const char *file = csv_text(&c, c_file);
        key_player(file, strlen(file), csv_text(&c, c_color));
        i32 id = map_put(&orig_ids, key_buf.p, key_buf.n, &added);
        if (!added) continue;
        GROW(origs, id, cap_origs);
        origs[id] = orig_text.n;
        buf_puts(&orig_text, orig); buf_putc(&orig_text, 0);
    }
    csv_close(&c);
}

static void read_detail(const char *path) {   /* (file, colour) -> each measure's own rank reading */
    Csv c;
    csv_open(&c, path);
    i32 c_file = csv_need(&c, "file", path), c_color = csv_need(&c, "color", path);
    detail_names = c.names; n_detail_names = c.n_names;
    while (csv_row(&c)) {
        bool added;
        const char *file = csv_text(&c, c_file);
        key_player(file, strlen(file), csv_text(&c, c_color));
        i32 id = map_put(&detail_ids, key_buf.p, key_buf.n, &added);
        if (id >= cap_details) {
            cap_details = cap_details ? cap_details * 2 : 256;
            detail_values = xrealloc(detail_values, (size_t)cap_details * (size_t)n_detail_names * sizeof *detail_values);
            detail_has = xrealloc(detail_has, (size_t)cap_details * (size_t)n_detail_names * sizeof *detail_has);
        }
        for (i32 k = 0; k < n_detail_names; k++) {
            const char *v = csv_get(&c, k);
            bool has = v && *v && strcmp(c.names[k], "file") && strcmp(c.names[k], "color") && csv_column(&c, c.names[k]) == k;
            detail_has[(size_t)id * (size_t)n_detail_names + (size_t)k] = has;
            if (has) detail_values[(size_t)id * (size_t)n_detail_names + (size_t)k] = need_float(v, c.names[k]);
        }
    }
    csv_close(&c);
}

/* ---- the raw analysis files: one game per line, gzip ---- */

/* .jsonl.gz or packed .grpk (rawin.h); a file that ends mid-stream (still being written) gives its complete
 * records only */
typedef struct { RawIn *in; Buf line; } RawFile;

static void raw_open(RawFile *r, const char *path) { r->in = rawin_open(path); }

static bool raw_line(RawFile *r) {   /* the next record, copied into r->line */
    r->line.n = 0;
    char *text;
    size_t n;
    if (!r->in || !rawin_next(r->in, &text, &n)) return false;
    buf_put(&r->line, text, n);
    return true;
}

static void raw_close(RawFile *r) { rawin_close(r->in); r->in = NULL; }

/* the line's game, or NULL where Python stops reading the file (a line that is not JSON) */
static yyjson_doc *raw_parse(RawFile *r) {
    buf_room(&r->line, YYJSON_PADDING_SIZE);
    memset(r->line.p + r->line.n, 0, YYJSON_PADDING_SIZE);
    yyjson_doc *doc = yyjson_read_opts(r->line.p, r->line.n, JSON_FLAGS | YYJSON_READ_INSITU, NULL, NULL);
    if (!doc) return NULL;
    yyjson_val *file = yyjson_obj_get(yyjson_doc_get_root(doc), "file");
    if (!yyjson_is_str(file)) die("a raw record without its file name", NULL);
    return doc;
}

/* ---- game headers (SGF root properties): the fields the game rows carry ---- */

static size_t root_field(yyjson_val *root, const char *name) {   /* root.get(name, "") as JSON text */
    size_t at = root_text.n;
    yyjson_val *v = yyjson_obj_get(root, name);
    if (v) put_json(&root_text, v, ",", ":");
    else buf_puts(&root_text, "\"\"");
    buf_putc(&root_text, 0);
    return at;
}

static void root_store(const char *gid, size_t gid_n, yyjson_val *root) {
    bool added;
    Root r = {0};
    yyjson_val *ha = yyjson_obj_get(root, "HA"), *dt = yyjson_obj_get(root, "DT");
    if (yyjson_is_str(ha)) { if (!py_int(yyjson_get_str(ha), &r.handicap)) r.handicap = 0; }
    else if (yyjson_is_num(ha)) r.handicap = (i64)yyjson_get_num(ha);
    else if (yyjson_is_true(ha)) r.handicap = 1;
    if (r.handicap < 2) r.handicap = 0;
    r.komi = root_field(root, "KM");
    r.black = root_field(root, "PB");
    r.white = root_field(root, "PW");
    r.date = root_text.n;
    if (truthy(dt) && !yyjson_is_str(dt)) die("a game date that is not text", gid);
    const char *date = truthy(dt) ? yyjson_get_str(dt) : "", *end = date;
    for (i32 k = 0; k < 10 && *end; k++) {   /* its first ten characters */
        end++;
        while (((unsigned char)*end & 0xC0) == 0x80) end++;
    }
    put_string(&root_text, date, (size_t)(end - date));
    buf_putc(&root_text, 0);
    i32 id = map_put(&root_ids, gid, gid_n, &added);
    GROW(roots, id, cap_roots);
    roots[id] = r;
}

/* one raw file's headers, from the cache beside it (<raw>.roots.json) unless the raw file is newer */
/* Each raw file's games (their ids, NUL-separated), from its header pass: with --board-cache, a raw file whose games
 * all have a cached board is not decoded again (2026-12-04: re-decoding every game took ~25 minutes a rebuild). */
static Buf *raw_games;

static void read_roots_of(const char *path, i32 raw_index) {
    static Buf cache, text, gid, out, tmp;
    static RawFile raw;
    i64 cache_time, raw_time;
    Buf *mine = &raw_games[raw_index];
    cache.n = 0; buf_puts(&cache, path); buf_puts(&cache, ".roots.json");
    if (file_time(buf_text(&cache), &cache_time) && file_time(path, &raw_time) && cache_time >= raw_time && read_file(cache.p, &text)) {
        yyjson_doc *doc = yyjson_read(text.p, text.n, JSON_FLAGS);
        yyjson_val *all = yyjson_doc_get_root(doc), *key, *root;
        if (yyjson_is_obj(all)) {
            size_t at, max;
            yyjson_obj_foreach(all, at, max, key, root) {
                root_store(yyjson_get_str(key), yyjson_get_len(key), root);
                buf_put(mine, yyjson_get_str(key), yyjson_get_len(key));
                buf_putc(mine, 0);
            }
            yyjson_doc_free(doc);
            return;
        }
        yyjson_doc_free(doc);
    }
    Map ids = {0};                       /* this file's games in order; a game seen again keeps its place */
    size_t *at = NULL, *len = NULL;      /* each game's header as json.dump writes it */
    i32 cap = 0;
    out.n = 0;
    raw_open(&raw, path);
    while (raw_line(&raw)) {
        yyjson_doc *doc = raw_parse(&raw);
        if (!doc) break;
        yyjson_val *rec = yyjson_doc_get_root(doc), *file = yyjson_obj_get(rec, "file"), *root = yyjson_obj_get(rec, "root");
        game_id(&gid, yyjson_get_str(file), yyjson_get_len(file));
        root_store(gid.p, gid.n, root);
        bool added_here;
        i32 id = map_put(&ids, gid.p, gid.n, &added_here);
        if (added_here) { buf_put(mine, gid.p, gid.n); buf_putc(mine, 0); }
        if (id >= cap) {
            cap = cap ? cap * 2 : 256;
            at = xrealloc(at, (size_t)cap * sizeof *at);
            len = xrealloc(len, (size_t)cap * sizeof *len);
        }
        at[id] = out.n;
        if (root) put_json(&out, root, ", ", ": ");
        else buf_puts(&out, "{}");
        len[id] = out.n - at[id];
        yyjson_doc_free(doc);
    }
    raw_close(&raw);
    text.n = 0;
    buf_putc(&text, '{');
    for (i32 k = 0; k < ids.n; k++) {
        if (k) buf_puts(&text, ", ");
        put_string(&text, map_key(&ids, k), ids.len[k]);
        buf_puts(&text, ": ");
        buf_put(&text, out.p + at[k], len[k]);
    }
    buf_putc(&text, '}');
    tmp.n = 0; buf_puts(&tmp, cache.p); buf_puts(&tmp, ".part");
    FILE *f = fopen(buf_text(&tmp), "wb");   /* a cache that cannot be written is only slower next time */
    if (f) {
        bool ok = fwrite(text.p, 1, text.n, f) == text.n;
        if ((fclose(f) == 0) && ok) plat_rename(tmp.p, cache.p);
    }
    free(ids.keys.p); free(ids.at); free(ids.len); free(ids.slot); free(at); free(len);
}

/* ---- the report rows ---- */

typedef struct { const char *key; size_t at, len; bool is_num; f64 num; } Field;   /* the value: JSON text in Rec.text */
typedef struct { Field *f; i32 n, cap, open; Buf text; } Rec;   /* open: the field being written */
typedef struct { bool game; i32 game_id; bool wide, external; const char *era, *server, *color, *phase, *band, *rank, *level; } RowInfo;

static Csv report;
static const char *report_path;
static i32 r_level, r_game, r_phase, r_band, r_rank, r_era, r_server, r_color;
static i32 *r_value;    /* per column: -1 for a repeated name, else the column whose value the name keeps (the last) */
static bool *r_text;    /* columns kept as text */

/* a field to fill: the existing one of that name (it keeps its place) or a new one at the end */
static Buf *rec_begin(Rec *r, const char *key, bool lookup) {
    i32 at = r->n;
    if (lookup)
        for (at = 0; at < r->n && strcmp(r->f[at].key, key); at++) {}
    if (at == r->n) { GROW(r->f, r->n, r->cap); r->n++; }
    r->f[at] = (Field){key, r->text.n, 0, false, 0};
    r->open = at;
    return &r->text;
}

static Field *rec_end(Rec *r) {
    Field *f = &r->f[r->open];
    f->len = r->text.n - f->at;
    return f;
}

static Field *rec_find(Rec *r, const char *key) {
    for (i32 k = 0; k < r->n; k++)
        if (!strcmp(r->f[k].key, key)) return &r->f[k];
    return NULL;
}

static void rec_text(Rec *r, const char *key, const char *s, size_t n) { put_string(rec_begin(r, key, true), s, n); rec_end(r); }
static void rec_json(Rec *r, const char *key, const char *json) { buf_puts(rec_begin(r, key, true), json); rec_end(r); }
static void rec_float(Rec *r, const char *key, f64 x) {
    put_float(rec_begin(r, key, true), x);
    Field *f = rec_end(r);
    f->is_num = true; f->num = x;
}
static void rec_int(Rec *r, const char *key, i64 x) {
    put_int(rec_begin(r, key, true), x);
    Field *f = rec_end(r);
    f->is_num = true; f->num = (f64)x;
}

static void put_rec(Buf *b, const Rec *r) {   /* without the per-area fields (the game view computes its area table) */
    bool first = true;
    buf_putc(b, '{');
    for (i32 k = 0; k < r->n; k++) {
        if (!strncmp(r->f[k].key, "area_", 5)) continue;
        if (!first) buf_putc(b, ',');
        first = false;
        put_text(b, r->f[k].key);
        buf_putc(b, ':');
        buf_put(b, r->text.p + r->f[k].at, r->f[k].len);
    }
    buf_putc(b, '}');
}

static void report_open(const char *path) {
    static const char *TEXT[] = {"level", "era", "server", "color", "band", "rank", "game", "phase", "ai_like_span", "difficulty_p90"};
    report_path = path;
    csv_open(&report, path);
    r_level = csv_need(&report, "level", path); r_game = csv_need(&report, "game", path); r_phase = csv_need(&report, "phase", path);
    r_band = csv_need(&report, "band", path); r_rank = csv_need(&report, "rank", path);
    r_era = csv_column(&report, "era"); r_server = csv_column(&report, "server"); r_color = csv_column(&report, "color");
    r_value = xrealloc(NULL, (size_t)report.n_names * sizeof *r_value);
    r_text = xrealloc(NULL, (size_t)report.n_names * sizeof *r_text);
    for (i32 k = 0; k < report.n_names; k++) {
        r_value[k] = csv_column(&report, report.names[k]);
        for (i32 j = 0; j < k; j++)
            if (!strcmp(report.names[j], report.names[k])) r_value[k] = -1;
        r_text[k] = false;
        for (size_t t = 0; t < sizeof TEXT / sizeof *TEXT; t++)
            if (!strcmp(report.names[k], TEXT[t])) r_text[k] = true;
    }
}

static void report_rewind(void) {   /* back to the first row */
    file_seek(report.f, 0);
    report.at = report.len = 0;
    report.base = 0;
    csv_row(&report);
}

/* the record of the row in `c` (a row of the report), with everything the viewer adds to a game's row */
static void build_rec(const Csv *c, Rec *r, RowInfo *info) {
    static Buf gid, file;
    r->n = 0;
    r->text.n = 0;
    for (i32 k = 0; k < report.n_names; k++) {
        if (r_value[k] < 0) continue;
        const char *v = csv_get(c, r_value[k]);
        Buf *b = rec_begin(r, report.names[k], false);
        f64 x = 0;
        bool is_num = false;
        if (!r_text[k]) is_num = put_num(b, v, &x);
        else if (v) put_text(b, v);
        else buf_puts(b, "null");
        Field *f = rec_end(r);
        f->is_num = is_num; f->num = x;
    }
    memset(info, 0, sizeof *info);
    info->level = csv_text(c, r_level); info->phase = csv_text(c, r_phase);
    info->band = csv_text(c, r_band); info->rank = csv_text(c, r_rank);
    info->era = csv_text(c, r_era); info->server = csv_text(c, r_server); info->color = csv_text(c, r_color);
    info->game_id = -1;
    if (strcmp(info->level, "game")) return;
    const char *game = csv_text(c, r_game), *space = strrchr(game, ' ');
    if (!space) die("a game row without \"file colour\"", game);
    file.n = 0; buf_put(&file, game, (size_t)(space - game)); buf_text(&file);
    const char *color = space + 1;
    bool black = !strcmp(color, "B");
    game_id(&gid, file.p, file.n);
    i32 root = map_get(&root_ids, gid.p, gid.n);
    info->game = true;
    info->color = color;
    info->game_id = map_get(&game_ids, gid.p, gid.n);
    rec_text(r, "file", file.p, file.n);
    rec_text(r, "color", color, strlen(color));
    rec_text(r, "id", gid.p, gid.n);
    rec_int(r, "handicap", root >= 0 ? roots[root].handicap : 0);
    rec_json(r, "komi", root >= 0 ? root_text.p + roots[root].komi : "\"\"");
    rec_json(r, "player", root < 0 ? "\"\"" : root_text.p + (black ? roots[root].black : roots[root].white));
    rec_json(r, "opponent", root < 0 ? "\"\"" : root_text.p + (black ? roots[root].white : roots[root].black));
    rec_json(r, "date", root >= 0 ? root_text.p + roots[root].date : "\"\"");
    key_player(file.p, file.n, color);
    i32 id;
    if (have_perf && (id = map_get(&perf_ids, key_buf.p, key_buf.n)) >= 0) {
        rec_float(r, "performance", perfs[id].rank);
        rec_float(r, "performance_sd", perfs[id].sd);
        if (perfs[id].has_split) rec_float(r, "performance_split", perfs[id].split);
        else rec_json(r, "performance_split", "null");
    }
    if (have_orig && (id = map_get(&orig_ids, key_buf.p, key_buf.n)) >= 0)   /* KGS / OGS: the rank the server gave */
        rec_text(r, "rank_orig", orig_text.p + origs[id], strlen(orig_text.p + origs[id]));
    if (have_detail && (id = map_get(&detail_ids, key_buf.p, key_buf.n)) >= 0) {   /* each measure's own rank reading */
        Buf *b = rec_begin(r, "readings", true);
        bool first = true;
        buf_putc(b, '{');
        for (i32 k = 0; k < n_detail_names; k++) {
            if (!detail_has[(size_t)id * (size_t)n_detail_names + (size_t)k]) continue;
            if (!first) buf_putc(b, ',');
            first = false;
            put_text(b, detail_names[k]);
            buf_putc(b, ':');
            put_float(b, detail_values[(size_t)id * (size_t)n_detail_names + (size_t)k]);
        }
        buf_putc(b, '}');
        rec_end(r);
    }
    if (have_measures) {   /* this phase's values */
        buf_putc(&key_buf, 0); buf_puts(&key_buf, info->phase);
        if ((id = map_get(&measure_ids, key_buf.p, key_buf.n)) >= 0)
            for (i32 at = measure_lists[id].head; at >= 0; at = cells[at].next) rec_float(r, x_names[cells[at].key], cells[at].value);
    }
    if (info->game_id >= 0 && games[info->game_id].wide) { info->wide = true; rec_int(r, "wide_gap", 1); }
    if (!strncmp(file.p, "ext_", 4)) { info->external = true; rec_int(r, "external", 1); }   /* tournament games from outside the data */
}

static const char *or_all(const char *s) { return *s ? s : "all"; }

static void sum_key(const char *era, const char *server, const char *color, const char *phase, const char *level, const char *band, const char *rank) {
    const char *parts[] = {era, server, color, phase, level, band, rank};
    key_buf.n = 0;
    for (i32 k = 0; k < 7; k++) { buf_puts(&key_buf, parts[k]); buf_putc(&key_buf, 0); }
}

/* a game row's measures into the totals of its band and its rank, for every era / server / colour split */
static void add_to_sums(const Rec *r, const RowInfo *info) {
    const char *eras[2] = {or_all(info->era), "all"}, *servers[2] = {or_all(info->server), "all"}, *colors[2] = {or_all(info->color), "all"};
    for (i32 e = 0; e < 2; e++)
        for (i32 s = 0; s < 2; s++)
            for (i32 c = 0; c < 2; c++)
                for (i32 level = 0; level < 2; level++) {
                    bool added;
                    if ((e && !strcmp(eras[0], "all")) || (s && !strcmp(servers[0], "all")) || (c && !strcmp(colors[0], "all"))) continue;
                    sum_key(eras[e], servers[s], colors[c], info->phase, level ? "rank" : "band", info->band, level ? info->rank : "");
                    i32 id = map_put(&sum_ids, key_buf.p, key_buf.n, &added);
                    if (added) { GROW(sum_lists, id, cap_sum_lists); sum_lists[id] = (List){-1, -1}; }
                    for (i32 k = 0; k < r->n; k++) {
                        if (!r->f[k].is_num || strncmp(r->f[k].key, "x_", 2)) continue;
                        i32 key = x_key(r->f[k].key), at = sum_lists[id].head;
                        while (at >= 0 && sum_cells[at].key != key) at = sum_cells[at].next;
                        if (at < 0) {
                            GROW(sum_cells, n_sum_cells, cap_sum_cells);
                            at = n_sum_cells++;
                            sum_cells[at] = (SumCell){key, -1, 0.0, 0};
                            if (sum_lists[id].tail >= 0) sum_cells[sum_lists[id].tail].next = at;
                            else sum_lists[id].head = at;
                            sum_lists[id].tail = at;
                        }
                        sum_cells[at].total += r->f[k].num;
                        sum_cells[at].n++;
                    }
                }
}

/* ---- one game's file ---- */

static FILE *moves_file;
static const char *MOVE_KEYS[] = {"move", "phase", "played", "engine_best", "engine_rank", "loss", "winrate", "p_human", "p_engine",
    "human_expected_loss", "critical", "p_err_9d", "difficulty_rank", "llr", "counted", "p_assisted", "decided",
    "accuracy", "area", "area_best", "same_area", "liked", "direction_error", "local_error", "resolved_play",
    "low_value_area", "settled_here", "forced_faced", "forced_error", "forced_tenuki_error", "forcing_made",
    "forcing_induced_error", "symmetric", "shape", "shape_best", "same_shape", "bad_shape"};
#define N_MOVE_KEYS ((i32)(sizeof MOVE_KEYS / sizeof *MOVE_KEYS))
static i32 m_column[N_MOVE_KEYS], m_file, m_color;
static bool m_is_text[N_MOVE_KEYS];
static Buf games_dir;

typedef struct { size_t at, len; f64 key; } Item;        /* a move's JSON text and its sort key */
typedef struct { i64 a, b; f64 x, y; } Row4;              /* a timeline stretch, or a level (a, x) */

static int row4_cmp(const Row4 *p, const Row4 *q, bool level) {   /* as Python compares the lists */
    if (p->a != q->a) return p->a < q->a ? -1 : 1;
    if (!level && p->b != q->b) return p->b < q->b ? -1 : 1;
    if (p->x != q->x) return p->x < q->x ? -1 : 1;
    if (!level && p->y != q->y) return p->y < q->y ? -1 : 1;
    return 0;
}

static void put_row4s(Buf *b, Row4 *rows, i32 n, bool level) {   /* sorted (stable), as [[...],...] */
    for (i32 k = 1; k < n; k++) {
        Row4 x = rows[k];
        i32 at = k;
        for (; at > 0 && row4_cmp(&rows[at - 1], &x, level) > 0; at--) rows[at] = rows[at - 1];
        rows[at] = x;
    }
    buf_putc(b, '[');
    for (i32 k = 0; k < n; k++) {
        if (k) buf_putc(b, ',');
        buf_putc(b, '[');
        put_int(b, rows[k].a); buf_putc(b, ',');
        if (!level) { put_int(b, rows[k].b); buf_putc(b, ','); }
        put_float(b, rows[k].x);
        if (!level) { buf_putc(b, ','); put_float(b, rows[k].y); }
        buf_putc(b, ']');
    }
    buf_putc(b, ']');
}

/* the board of a raw record: size, setup, moves, game info, ownership and good alternatives per position */
static void put_board(Buf *b, yyjson_val *raw) {
    static const char OWN[] = "abcdefghijklmnopqrstu";   /* ownership -100..100 in 21 steps of 10, one character per point */
    static yyjson_val **cands;
    static i32 cap_cands;
    yyjson_val *size = yyjson_obj_get(raw, "size"), *moves = yyjson_obj_get(raw, "moves"), *setup = yyjson_obj_get(raw, "setup"),
               *root = yyjson_obj_get(raw, "root"), *engine = yyjson_obj_get(raw, "engine"), *turn, *e, *item;
    size_t at, max, k, n;
    if (!size || !moves) die("a raw record without size or moves", NULL);
    buf_puts(b, "{\"size\":"); put_json(b, size, ",", ":");
    buf_puts(b, ",\"setup\":"); if (setup) put_json(b, setup, ",", ":"); else buf_puts(b, "[]");
    buf_puts(b, ",\"moves\":"); put_json(b, moves, ",", ":");
    buf_puts(b, ",\"root\":"); if (root) put_json(b, root, ",", ":"); else buf_puts(b, "{}");
    buf_puts(b, ",\"own\":{");
    bool first = true;
    yyjson_obj_foreach(engine, at, max, turn, e) {
        yyjson_val *own = yyjson_obj_get(e, "ownership");
        if (!yyjson_is_arr(own) || !yyjson_arr_size(own)) continue;
        if (!first) buf_putc(b, ',');
        first = false;
        put_string(b, yyjson_get_str(turn), yyjson_get_len(turn));
        buf_puts(b, ":\"");
        yyjson_arr_foreach(own, k, n, item) {
            f64 step = rint((yyjson_get_num(item) + 100) / 10);   /* halves to even, as Python's round */
            buf_putc(b, OWN[step < 0 ? 0 : step > 20 ? 20 : (i32)step]);
        }
        buf_putc(b, '"');
    }
    buf_puts(b, "},\"good\":{");
    static Buf good;
    yyjson_obj_foreach(engine, at, max, turn, e) {
        /* candidates (not the best one) with at least 20 % of the best move's visits: the moves that count for Match % */
        i32 n_cands = 0;
        yyjson_arr_foreach(yyjson_obj_get(e, "moves"), k, n, item) {
            if (!truthy(yyjson_obj_get(item, "visits"))) continue;
            GROW(cands, n_cands, cap_cands);
            f64 order = yyjson_get_num(yyjson_obj_get(item, "order"));
            i32 to = n_cands++;
            for (; to > 0 && yyjson_get_num(yyjson_obj_get(cands[to - 1], "order")) > order; to--) cands[to] = cands[to - 1];
            cands[to] = item;
        }
        good.n = 0;
        f64 floor_visits = n_cands ? yyjson_get_num(yyjson_obj_get(cands[0], "visits")) * 20.0 / 100.0 : 0;
        bool any = false;
        for (i32 c = 1; c < n_cands; c++) {
            yyjson_val *move = yyjson_obj_get(cands[c], "move");
            if (!yyjson_is_str(move)) die("a candidate without its move", NULL);
            if (yyjson_get_num(yyjson_obj_get(cands[c], "visits")) < floor_visits || same_word(yyjson_get_str(move), yyjson_get_len(move), "pass")) continue;
            if (any) buf_putc(&good, ' ');
            any = true;
            buf_put(&good, yyjson_get_str(move), yyjson_get_len(move));
        }
        if (at) buf_putc(b, ',');
        put_string(b, yyjson_get_str(turn), yyjson_get_len(turn));
        buf_putc(b, ':');
        put_string(b, good.p, good.n);
    }
    buf_puts(b, "}}");
}

/* Atomic: written to a temporary name, then renamed into place, so a viewer file is never half-written. */
/* --board-cache DIR: each game's board (from the raw analysis, which never changes), so later rebuilds read it
 * instead of decoding the raw analysis again */
static const char *board_cache;
static Buf cache_file, cached_board;

static void board_path(const char *gid, size_t gid_n) {
    cache_file.n = 0;
    buf_puts(&cache_file, board_cache);
    buf_putc(&cache_file, '/');
    buf_put(&cache_file, gid, gid_n);
    buf_puts(&cache_file, ".board.json");
    buf_text(&cache_file);
}

/* Faster rebuilds (2026-12-05: writing 27,000 game files, ~6 GB, onto the Windows drive took ~10 minutes):
 * - the game's report rows (its grades: they change with every model) leave the game file for DATA_DIR/rows/r_<b>.js,
 *   256 files, b = FNV-1a 32 of the game id & 255 (viewer/index.html rowsBucket: the same function);
 * - with --stage DIR (on a fast disk), a game file is written only when its content changed or it is missing:
 *   DIR/game_hashes.tsv keeps each file's hash; the row buckets are gathered in DIR and copied once. */
#define ROW_BUCKETS 256
static const char *stage_dir;
static FILE *row_bucket[ROW_BUCKETS];
static bool row_bucket_any[ROW_BUCKETS];
static Map old_hash_ids, existing_games;
static u64 *old_hashes;
static i32 cap_old_hashes, games_written, games_kept;
static FILE *new_hashes;

static u32 rows_bucket(const char *gid, size_t n) {
    u32 h = 2166136261u;
    for (size_t k = 0; k < n; k++) { h ^= (unsigned char)gid[k]; h *= 16777619u; }
    return h & (ROW_BUCKETS - 1);
}

static void rows_bucket_path(Buf *b, const char *dir, i32 k) {
    char name[32];
    snprintf(name, sizeof name, "/r_%03d.js", k);
    b->n = 0; buf_puts(b, dir); buf_puts(b, name); buf_text(b);
}

static void stage_open(const char *data_dir) {   /* the hashes of the last run; the row buckets' files */
    static Buf p, line;
    if (stage_dir) {
        make_dirs(stage_dir);
        p.n = 0; buf_puts(&p, stage_dir); buf_puts(&p, "/game_hashes.tsv");
        if (read_file(buf_text(&p), &line)) {
            for (char *s = line.p, *end = line.p + line.n; s < end;) {
                char *nl = memchr(s, '\n', (size_t)(end - s)), *tab = memchr(s, '\t', (size_t)((nl ? nl : end) - s));
                if (tab) {
                    bool added;
                    i32 id = map_put(&old_hash_ids, s, (size_t)(tab - s), &added);
                    GROW(old_hashes, id, cap_old_hashes);
                    old_hashes[id] = strtoull(tab + 1, NULL, 16);
                }
                s = nl ? nl + 1 : end;
            }
        }
        buf_puts(&p, ".part");
        new_hashes = fopen(buf_text(&p), "wb");
        if (!new_hashes) die("cannot write", p.p);
    }
    static Buf dir;
    dir.n = 0; buf_puts(&dir, stage_dir ? stage_dir : data_dir); buf_puts(&dir, "/rows"); buf_text(&dir);
    make_dirs(dir.p);
    for (i32 k = 0; k < ROW_BUCKETS; k++) {
        rows_bucket_path(&p, dir.p, k);
        if (!(row_bucket[k] = fopen(p.p, "wb"))) die("cannot write", p.p);
        fputs("window.GR_ROWS = window.GR_ROWS || {}; Object.assign(window.GR_ROWS, {\n", row_bucket[k]);
    }
}

static void stage_close(const char *data_dir) {   /* the buckets closed (copied from the stage), the hashes saved */
    static Buf from, to, dir, text;
    dir.n = 0; buf_puts(&dir, data_dir); buf_puts(&dir, "/rows"); buf_text(&dir);
    make_dirs(dir.p);
    for (i32 k = 0; k < ROW_BUCKETS; k++) {
        fputs("\n});\n", row_bucket[k]);
        if (fclose(row_bucket[k]) != 0) die("cannot write the rows", NULL);
        if (!stage_dir) continue;
        static Buf sdir;
        sdir.n = 0; buf_puts(&sdir, stage_dir); buf_puts(&sdir, "/rows"); buf_text(&sdir);
        rows_bucket_path(&from, sdir.p, k);
        rows_bucket_path(&to, dir.p, k);
        if (!read_file(from.p, &text)) die("cannot read", from.p);
        buf_puts(&to, ".part");
        write_file(buf_text(&to), &text);
        static Buf final;
        rows_bucket_path(&final, dir.p, k);
        if (plat_rename(to.p, final.p) != 0) die("cannot write", final.p);
    }
    if (stage_dir) {
        static Buf p, q;
        p.n = 0; buf_puts(&p, stage_dir); buf_puts(&p, "/game_hashes.tsv.part");
        q.n = 0; buf_puts(&q, stage_dir); buf_puts(&q, "/game_hashes.tsv");
        if (fclose(new_hashes) != 0 || plat_rename(buf_text(&p), buf_text(&q)) != 0) die("cannot write", q.p);
    }
}

static void write_game(i32 g, yyjson_val *raw) {
    static Buf out, chunk, texts, path, tmp;
    static Csv rows;
    static Rec rec;
    static Item *items[2];
    static i32 cap_items[2];
    static Row4 *row4s;
    static i32 cap_row4s;
    i32 n_items[2] = {0, 0};
    const char *gid = map_key(&game_ids, g), *file = map_key(&file_ids, games[g].file);
    size_t gid_n = game_ids.len[g], file_n = file_ids.len[games[g].file];

    /* the moves, per colour, in the order of the move number (rows of the same number keep the table's order) */
    span_read(moves_file, games[g].moves, &chunk);
    csv_memory(&rows, chunk.p, chunk.n);
    texts.n = 0;
    while (csv_row(&rows)) {
        const char *color = csv_text(&rows, m_color);
        i32 side = !strcmp(color, "B") ? 0 : !strcmp(color, "W") ? 1 : -1;
        if (side < 0) die("a move whose colour is not B or W in", file);
        Item it = {texts.n, 0, 0};
        buf_putc(&texts, '{');
        for (i32 k = 0; k < N_MOVE_KEYS; k++) {
            f64 x = 0;
            const char *v = m_column[k] < 0 ? "" : csv_get(&rows, m_column[k]);
            if (k) buf_putc(&texts, ',');
            put_text(&texts, MOVE_KEYS[k]);
            buf_putc(&texts, ':');
            if (!m_is_text[k]) put_num(&texts, v, &x);
            else if (v) put_text(&texts, v);
            else buf_puts(&texts, "null");
            if (!k) it.key = x;
        }
        buf_putc(&texts, '}');
        it.len = texts.n - it.at;
        GROW(items[side], n_items[side], cap_items[side]);
        i32 at = n_items[side]++;
        for (; at > 0 && items[side][at - 1].key > it.key; at--) items[side][at] = items[side][at - 1];
        items[side][at] = it;
    }
    out.n = 0;
    buf_puts(&out, "window.GR_GAMES = window.GR_GAMES || {}; window.GR_GAMES[");
    put_string(&out, gid, gid_n);
    buf_puts(&out, "] = {\"file\":");
    put_string(&out, file, file_n);
    buf_puts(&out, ",\"moves\":{");
    for (i32 side = 0; side < 2; side++) {
        buf_puts(&out, side ? ",\"W\":[" : "\"B\":[");
        for (i32 k = 0; k < n_items[side]; k++) {
            if (k) buf_putc(&out, ',');
            buf_put(&out, texts.p + items[side][k].at, items[side][k].len);
        }
        buf_putc(&out, ']');
    }
    buf_puts(&out, "},\"board\":");
    if (raw) {
        size_t board_at = out.n;
        put_board(&out, raw);
        if (board_cache) {   /* the board never changes: kept for the next rebuild */
            board_path(gid, gid_n);
            if (!file_exists(cache_file.p)) {
                tmp.n = 0; buf_puts(&tmp, cache_file.p); buf_puts(&tmp, ".part");
                FILE *f = fopen(buf_text(&tmp), "wb");   /* a cache that cannot be written is only slower next time */
                if (f) {
                    bool ok = fwrite(out.p + board_at, 1, out.n - board_at, f) == out.n - board_at;
                    if ((fclose(f) == 0) && ok) plat_rename(tmp.p, cache_file.p);
                }
            }
        }
    } else if (board_cache && (board_path(gid, gid_n), read_file(cache_file.p, &cached_board))) {
        buf_put(&out, cached_board.p, cached_board.n);
    } else buf_puts(&out, "null");

    /* the game's report rows, every phase */
    if (games[g].rows.head >= 0) {
        RowInfo info;
        static Buf rows_text;
        bool first = true;
        span_read(report.f, games[g].rows, &chunk);
        csv_memory(&rows, chunk.p, chunk.n);
        rows_text.n = 0;
        put_string(&rows_text, gid, gid_n);
        buf_puts(&rows_text, ":[");
        while (csv_row(&rows)) {
            build_rec(&rows, &rec, &info);
            if (!first) buf_putc(&rows_text, ',');
            first = false;
            put_rec(&rows_text, &rec);
        }
        buf_putc(&rows_text, ']');
        u32 b = rows_bucket(gid, gid_n);   /* the rows go to their bucket file, not the game file */
        if (row_bucket_any[b]) fputs(",\n", row_bucket[b]);
        row_bucket_any[b] = true;
        if (fwrite(rows_text.p, 1, rows_text.n, row_bucket[b]) != rows_text.n) die("cannot write the rows", NULL);
    }

    /* the game timeline: each player's stretches of steady play, then the per-move levels (the chart's highlights) */
    for (i32 pass = 0; pass < 2; pass++) {
        size_t start = out.n;
        bool any = false;
        buf_puts(&out, pass ? ",\"levels\":{" : ",\"stretches\":{");
        for (i32 side = 0; side < 2; side++) {
            i32 n = 0;
            if (!pass) {
                key_player(file, file_n, side ? "W" : "B");
                i32 id = map_get(&tl_ids, key_buf.p, key_buf.n);
                for (i32 at = id >= 0 ? tl_lists[id].head : -1; at >= 0; at = stretches[at].next) {
                    GROW(row4s, n, cap_row4s);
                    row4s[n++] = (Row4){stretches[at].start, stretches[at].end, stretches[at].rank, stretches[at].sd};
                }
            } else
                for (i32 t = 0; t < n_level_tables; t++) {
                    LevelTable *table = &level_tables[t];
                    i32 id = map_get(&table->files, file, file_n);
                    if (id < 0) continue;
                    span_read(table->f, table->span[id], &chunk);
                    csv_memory(&rows, chunk.p, chunk.n);
                    while (csv_row(&rows)) {
                        if (strcmp(csv_text(&rows, table->c_color), side ? "W" : "B")) continue;
                        GROW(row4s, n, cap_row4s);
                        row4s[n++] = (Row4){need_int(csv_get(&rows, table->c_move), "move"), 0, need_float(csv_get(&rows, table->c_level), "level"), 0};
                    }
                }
            buf_puts(&out, side ? ",\"W\":" : "\"B\":");
            put_row4s(&out, row4s, n, pass == 1);
            any = any || n > 0;
        }
        buf_putc(&out, '}');
        if (!any) out.n = start;
    }
    buf_puts(&out, "};\n");

    games[g].written = true;
    if (stage_dir) {   /* unchanged and present: not written again */
        u64 h = hash_bytes(out.p, out.n);
        fprintf(new_hashes, "%.*s\t%016llx\n", (int)gid_n, gid, (unsigned long long)h);
        i32 old = map_get(&old_hash_ids, gid, gid_n);
        static Buf name;
        name.n = 0; buf_put(&name, gid, gid_n); buf_puts(&name, ".js");
        if (old >= 0 && old_hashes[old] == h && map_get(&existing_games, name.p, name.n) >= 0) { games_kept++; return; }
    }
    games_written++;
    char pid[40];
    snprintf(pid, sizeof pid, ".%lld.part", (long long)own_pid());
    path.n = 0; buf_puts(&path, games_dir.p); buf_putc(&path, '/'); buf_put(&path, gid, gid_n); buf_puts(&path, ".js");
    tmp.n = 0; buf_puts(&tmp, buf_text(&path)); buf_puts(&tmp, pid);
    write_file(buf_text(&tmp), &out);
    if (plat_rename(tmp.p, path.p) != 0) die("cannot write", path.p);
}

/* ---- the run ---- */

static const char *take_option(int *argc, char **argv, const char *name) {   /* removes the option and its value */
    for (int k = 0; k < *argc; k++)
        if (!strcmp(argv[k], name)) {
            if (k + 1 >= *argc) die("a value is missing after", name);
            const char *value = argv[k + 1];
            memmove(argv + k, argv + k + 2, (size_t)(*argc - k - 2) * sizeof *argv);
            *argc -= 2;
            return value;
        }
    return NULL;
}

static bool ends_with(const char *s, const char *tail) {
    size_t n = strlen(s), t = strlen(tail);
    return n >= t && !strcmp(s + n - t, tail);
}

int main(int argc, char **argv) {
    char **raws = NULL;
    i32 n_raws = 0;
    for (int k = 0; k < argc; k++)
        if (!strcmp(argv[k], "--raw")) { raws = argv + k + 1; n_raws = argc - k - 1; argc = k; break; }
    /* --raw takes everything after it: an option there would be read as a raw file (2026-12-05: a misplaced --out
       wrote into viewer/data with no game headers) */
    for (i32 k = 0; k < n_raws; k++)
        if (!strncmp(raws[k], "--", 2)) die("--raw must come last; an option follows it:", raws[k]);
    /* "@LIST": the raw files named in LIST, one per line (2026-12-03: 25,000 packed results passed one per argument
     * hit the system's limit, "Argument list too long") */
    if (n_raws == 1 && raws[0][0] == '@') {
        FILE *list = fopen(raws[0] + 1, "rb");
        if (!list) die("cannot read the list of raw files", raws[0] + 1);
        char **names = NULL, line[4096];
        i32 n = 0, cap = 0;
        while (fgets(line, sizeof line, list)) {
            size_t len = strcspn(line, "\r\n");
            if (!len) continue;
            line[len] = 0;
            if (n == cap) { cap = cap ? cap * 2 : 1024; names = xrealloc(names, (size_t)cap * sizeof *names); }
            names[n] = xrealloc(NULL, len + 1);
            memcpy(names[n++], line, len + 1);
        }
        fclose(list);
        raws = names;
        n_raws = n;
    }
    const char *out_option = take_option(&argc, argv, "--out");
    board_cache = take_option(&argc, argv, "--board-cache");
    stage_dir = take_option(&argc, argv, "--stage");
    if (board_cache) make_dirs(board_cache);
    const char *timeline = take_option(&argc, argv, "--timeline"), *levels = take_option(&argc, argv, "--levels");
    take_option(&argc, argv, "--features");   /* the old per-move timeline; replaced by --timeline */
    const char *perf = take_option(&argc, argv, "--perf"), *measures = take_option(&argc, argv, "--measures");
    const char *orig = take_option(&argc, argv, "--orig-ranks"), *detail = take_option(&argc, argv, "--detail");
    if (argc < 3) {
        fputs("viewer_export REPORT.csv MOVES.csv [VIEWER_DIR] [--out DATA_DIR] [--perf PERFORMANCE.csv] [--timeline TIMELINE.csv]\n"
              "    [--levels LEVELS.csv] [--measures CSV[,CSV...]] [--orig-ranks MOVES.csv] [--detail DETAIL.csv] [--raw RAW.jsonl.gz ...]\n", stdout);
        return 2;
    }
    static Buf data_dir, path, gid, levels_path;
    if (out_option) buf_puts(&data_dir, out_option);
    else if (argc > 3) { buf_puts(&data_dir, argv[3]); buf_puts(&data_dir, "/data"); }
    else buf_puts(&data_dir, "viewer/data");
    buf_puts(&games_dir, buf_text(&data_dir)); buf_puts(&games_dir, "/games");
    buf_puts(&progress_dir, data_dir.p); buf_puts(&progress_dir, "/progress");
    buf_text(&progress_dir);

    if (timeline) {
        read_timeline(timeline);
        for (const char *c = timeline; *c;) {   /* its per-move levels beside it: <timeline>_moves.csv */
            if (!strncmp(c, ".csv", 4)) { buf_puts(&levels_path, "_moves.csv"); c += 4; }
            else buf_putc(&levels_path, *c++);
        }
        index_levels(buf_text(&levels_path));
        if (levels) index_levels(levels);
    }
    if (perf) { read_perf(perf); have_perf = true; }
    if (measures) {
        char *list = copy_text(measures, strlen(measures));
        for (char *one = list;;) {
            char *comma = strchr(one, ',');
            if (comma) *comma = 0;
            read_measures(one);
            if (!comma) break;
            one = comma + 1;
        }
        free(list);
        have_measures = true;
    }
    if (orig) { read_orig_ranks(orig); have_orig = true; }
    if (detail) { read_detail(detail); have_detail = true; }
    make_dirs(buf_text(&games_dir));

    /* Game info from the raw analysis first (handicap, komi, players), so the game rows can carry it. */
    Progress head;
    progress_start(&head, "Viewer export: reading game headers", n_raws, "raw files");
    raw_games = calloc((size_t)(n_raws ? n_raws : 1), sizeof *raw_games);
    if (!raw_games) die("out of memory", NULL);
    for (i32 k = 0; k < n_raws; k++) {
        read_roots_of(raws[k], k);
        progress_set(&head, k + 1);
    }
    progress_done(&head);

    /* One pass over the per-move table: which games are left out (not fully analysed, or a player outside the rank
     * range), each player's declared rank (for the rank gap), and where each game's rows are. */
    Progress prog;
    progress_start(&prog, "Viewer export: reading the per-move data", -1, "moves");
    Csv moves;
    csv_open(&moves, argv[2]);
    m_file = csv_need(&moves, "file", argv[2]); m_color = csv_need(&moves, "color", argv[2]);
    i32 m_declared = csv_column(&moves, "declared"), m_complete = csv_column(&moves, "complete");
    for (i32 k = 0; k < N_MOVE_KEYS; k++) {
        static const char *TEXT[] = {"phase", "played", "engine_best", "area", "area_best", "shape", "shape_best"};
        m_column[k] = csv_column(&moves, MOVE_KEYS[k]);
        for (size_t t = 0; t < sizeof TEXT / sizeof *TEXT; t++)
            if (!strcmp(MOVE_KEYS[k], TEXT[t])) m_is_text[k] = true;
    }
    for (i64 n_rows = 0; csv_row(&moves); n_rows++) {
        bool added;
        const char *file = csv_text(&moves, m_file), *color = csv_text(&moves, m_color), *declared = csv_text(&moves, m_declared),
                   *complete = csv_get(&moves, m_complete);
        size_t file_n = strlen(file);
        i32 side = !strcmp(color, "B") ? 0 : !strcmp(color, "W") ? 1 : -1;
        if (side < 0) die("a move whose colour is not B or W in", file);
        i32 f = map_put(&file_ids, file, file_n, &added);
        if (added) { GROW(players, f, cap_players); players[f] = (Players){{NO_RANK, NO_RANK}, {false, false}}; }
        if (!players[f].seen[side]) { players[f].seen[side] = true; players[f].rank[side] = rank_value(declared); }
        game_id(&gid, file, file_n);
        i32 g = map_put(&game_ids, gid.p, gid.n, &added);
        if (added) { GROW(games, g, cap_games); games[g] = (Game){f, false, false, false, NO_SPAN, NO_SPAN}; }
        bool incomplete = m_complete >= 0 && (!complete || strcmp(complete, "1"));
        /* outside 15k-9d is left out, but for the pro (kifudepot, Fox pro) and AI (CGOS, declared 3p) games */
        if (incomplete || (weak_player(declared) && strncmp(file, "kd_", 3) && strncmp(file, "fox_pro_", 8)
                           && strncmp(file, "cgos_", 5))) games[g].partial = true;
        span_add(&games[g].moves, moves.row_start, moves.row_end - moves.row_start);
        if (n_rows % 20000 == 0) progress_set(&prog, n_rows);
    }
    moves_file = moves.f;
    moves.f = NULL;
    csv_close(&moves);
    progress_done(&prog);
    /* Players more than MAX_RANK_GAP ranks apart: out of every total, but shown in the game list, flagged. */
    for (i32 f = 0; f < file_ids.n; f++) {
        i32 b = players[f].rank[0], w = players[f].rank[1];
        if (!players[f].seen[0] || !players[f].seen[1] || b == NO_RANK || w == NO_RANK || abs(b - w) <= MAX_RANK_GAP) continue;
        game_id(&gid, map_key(&file_ids, f), file_ids.len[f]);
        games[map_get(&game_ids, gid.p, gid.n)].wide = true;
    }

    /* The report, first pass: the totals of each per-game measure (x_...) per band and rank, for every phase and
     * every era / server / colour split, over the games that count; and where each game's rows are. */
    static Rec rec;
    RowInfo info;
    i64 n_report_rows = 0;
    report_open(argv[1]);
    for (; csv_row(&report); n_report_rows++) {
        build_rec(&report, &rec, &info);
        if (!info.game) continue;
        if (info.game_id >= 0 && !games[info.game_id].partial) {
            Span rows = games[info.game_id].rows;   /* (a copy: span_add may move the extents, never the games) */
            span_add(&rows, report.row_start, report.row_end - report.row_start);
            games[info.game_id].rows = rows;
        }
        Field *complete = rec_find(&rec, "complete");
        if ((info.game_id >= 0 && games[info.game_id].partial) || info.wide || info.external || (complete && complete->is_num && complete->num == 0)) continue;
        add_to_sums(&rec, &info);
    }

    /* Second pass: the summary. Band and rank rows get the mean of each measure; of the game rows only Overall. */
    static Buf line;
    char stamp[32];
    time_t now = time(NULL);
    strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M", localtime(&now));
    path.n = 0; buf_puts(&path, data_dir.p); buf_puts(&path, "/summary.js");
    FILE *summary = fopen(buf_text(&path), "wb");
    if (!summary) die("cannot write", path.p);
    fprintf(summary, "window.GR_SUMMARY = {\"generated\":\"%s\",\"rows\":[", stamp);
    report_rewind();
    /* The games' Overall rows are most of the summary (tens of MB): they go to summary_games_<n>.js, PART_ROWS rows
     * each, which the page loads one after another once it is up (loading in chunks avoids lag);
     * summary.js keeps the band and rank rows and says how many parts there are. */
    enum { PART_ROWS = 2000 };
    FILE *part = NULL;
    i32 n_parts = 0, in_part = 0;
    i64 n_game_rows = 0;
    static Buf part_path;
    for (bool first = true; csv_row(&report);) {
        build_rec(&report, &rec, &info);
        bool rank_row = !strcmp(info.level, "rank");
        if (info.game && strcmp(info.phase, "overall")) continue;
        if (rank_row || !strcmp(info.level, "band")) {
            sum_key(or_all(info.era), or_all(info.server), or_all(info.color), info.phase, info.level, info.band, rank_row ? info.rank : "");
            i32 id = map_get(&sum_ids, key_buf.p, key_buf.n);
            for (i32 at = id >= 0 ? sum_lists[id].head : -1; at >= 0; at = sum_cells[at].next)
                rec_float(&rec, x_names[sum_cells[at].key], py_round(sum_cells[at].total / (f64)sum_cells[at].n, 3));
        }
        line.n = 0;
        if (info.game) {
            if (!part) {
                char number[16];
                snprintf(number, sizeof number, "%d", n_parts);
                part_path.n = 0; buf_puts(&part_path, data_dir.p); buf_puts(&part_path, "/summary_games_");
                buf_puts(&part_path, number); buf_puts(&part_path, ".js");
                part = fopen(buf_text(&part_path), "wb");
                if (!part) die("cannot write", part_path.p);
                fputs("window.GR_SUMMARY_ADD([", part);
                in_part = 0;
            }
            if (in_part) buf_putc(&line, ',');
            put_rec(&line, &rec);
            fwrite(line.p, 1, line.n, part);
            n_game_rows++;
            if (++in_part == PART_ROWS) {
                fputs("]);\n", part);
                if (ferror(part) || fclose(part) != 0) die("cannot write", part_path.p);
                part = NULL;
                n_parts++;
            }
            continue;
        }
        if (!first) buf_putc(&line, ',');
        first = false;
        put_rec(&line, &rec);
        fwrite(line.p, 1, line.n, summary);
    }
    if (part) {
        fputs("]);\n", part);
        if (ferror(part) || fclose(part) != 0) die("cannot write", part_path.p);
        n_parts++;
    }
    for (i32 k = n_parts;; k++) {   /* parts left by an export that had more games */
        char number[16];
        snprintf(number, sizeof number, "%d", k);
        part_path.n = 0; buf_puts(&part_path, data_dir.p); buf_puts(&part_path, "/summary_games_");
        buf_puts(&part_path, number); buf_puts(&part_path, ".js");
        if (remove(buf_text(&part_path)) != 0) break;
    }
    fprintf(summary, "],\"game_parts\":%d,\"game_rows\":%lld};\n", n_parts, (long long)n_game_rows);
    if (ferror(summary) || fclose(summary) != 0) die("cannot write", path.p);

    /* files of games no longer in the data (and the old per-player files) */
    i32 n_names, n_games = 0, n_boards = 0;
    char **names = list_dir(games_dir.p, &n_names);
    for (i32 k = 0; k < n_names; k++) {
        size_t len = strlen(names[k]);
        i32 g = ends_with(names[k], ".js") ? map_get(&game_ids, names[k], len - 3) : -1;
        if (ends_with(names[k], ".js") && (g < 0 || games[g].partial)) {
            path.n = 0; buf_puts(&path, games_dir.p); buf_putc(&path, '/'); buf_puts(&path, names[k]);
            remove(buf_text(&path));
        } else if (ends_with(names[k], ".js")) {
            bool added;
            map_put(&existing_games, names[k], len, &added);   /* --stage: present, so it may be kept */
        }
        free(names[k]);
    }
    free(names);
    for (i32 g = 0; g < game_ids.n; g++) n_games += !games[g].partial;
    stage_open(data_dir.p);

    /* The boards come from the raw analysis files: each game is written when its record is read (the first record of
     * a game wins); games with no raw record are written without a board afterwards. */
    if (n_raws) {
        static RawFile raw;
        progress_start(&prog, "Viewer export: game files", n_games, "games");
        for (i32 k = 0; k < n_raws; k++) {
            if (board_cache) {   /* decode only a raw file that has a needed game without a cached board */
                bool needed = false;
                for (const char *id = raw_games[k].p; id && id < raw_games[k].p + raw_games[k].n && !needed; id += strlen(id) + 1) {
                    i32 g = map_get(&game_ids, id, strlen(id));
                    if (g < 0 || games[g].partial || games[g].written) continue;
                    board_path(id, strlen(id));
                    needed = !file_exists(cache_file.p);
                }
                if (!needed) continue;
            }
            raw_open(&raw, raws[k]);
            while (raw_line(&raw)) {
                yyjson_doc *doc = raw_parse(&raw);
                if (!doc) break;
                yyjson_val *record = yyjson_doc_get_root(doc), *file = yyjson_obj_get(record, "file");
                game_id(&gid, yyjson_get_str(file), yyjson_get_len(file));
                i32 g = map_get(&game_ids, gid.p, gid.n);
                if (g >= 0 && !games[g].partial && !games[g].written) {
                    write_game(g, record);
                    games[g].written = true;
                    n_boards++;
                }
                yyjson_doc_free(doc);
            }
            raw_close(&raw);
            progress_set(&prog, n_boards);
        }
        progress_done(&prog);
    }
    for (i32 g = 0; g < game_ids.n; g++)
        if (!games[g].partial && !games[g].written) write_game(g, NULL);
    stage_close(data_dir.p);
    if (stage_dir) printf("game files: %d written, %d unchanged\n", games_written, games_kept);
    names = list_dir(games_dir.p, &n_names);   /* temporary files of an export that was stopped midway */
    for (i32 k = 0; k < n_names; k++) {
        if (ends_with(names[k], ".part")) {
            path.n = 0; buf_puts(&path, games_dir.p); buf_putc(&path, '/'); buf_puts(&path, names[k]);
            remove(buf_text(&path));
        }
        free(names[k]);
    }
    free(names);
    printf("%lld report rows, %d games (%d with a board) -> %s\n", (long long)n_report_rows, n_games, n_boards, data_dir.p);
    return 0;
}
