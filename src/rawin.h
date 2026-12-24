/* rawin.h: raw analysis records, one JSON text at a time, from a packed .grpk (the GRPK1 format, decoded
 * here in C: no unpacking step, no Python) or a .jsonl / .jsonl.gz file. Told apart by the first bytes, not the name.
 *
 *   RawIn *r = rawin_open(path);           NULL when the file cannot be opened
 *   char *text; size_t n;
 *   while (rawin_next(r, &text, &n)) ...   text: one record as JSON, NUL-terminated, YYJSON_PADDING_SIZE zero bytes
 *                                          after it (yyjson may parse it in place); valid until the next call
 *   rawin_damaged(r)                       the file ended mid-record or did not decode (what was read stays good)
 *   rawin_close(r);
 *
 * .grpk: b"GRPK1\n", then an xz stream of records, each a varint length and one value (tags):
 *   0 null  1 false  2 true  3 int (zigzag varint)  4 float (zigzag mantissa, zigzag decimal exponent)
 *   5 new string (joins the string table)  6 string-table reference  7 list  8 object (key as 5/6, value)
 *   9 float list (n, n exponents, n mantissas)  10 repeat of a recent float list  11 NaN  12 +inf  13 -inf  14 -0.0
 *   15 int list  16 table (objects with the same keys, by column)  17 rows of equal length, by column
 * A float is written as "<mantissa>e<exponent>", the exact decimal raw_pack stored, so it parses to the same double
 * (both raw_pack's float("me") and yyjson round correctly). Specials as Python's json.dumps: NaN, Infinity,
 * -Infinity, -0.0. The string table and the repeat window are per file.
 *
 * Duplicates (2026-12-03): a game analysed twice is saved twice. With the environment variable RAWIN_SKIP=FILE (game
 * names, one per line), packed records whose "file" is listed, or was already read by this process, are skipped;
 * with RAWIN_NEW=FILE as well, the names of the records returned are appended there (the caller adds them to its
 * list once its work succeeded). Off when neither is set; rawin_open_peek's records never count.
 *
 * Needs <lzma.h> (liblzma) and <zlib.h>; include yyjson.h first (YYJSON_PADDING_SIZE). */
#ifndef RAWIN_H
#define RAWIN_H

#include "platform.h"
#include <fcntl.h>
#include <lzma.h>
#include <stdbool.h>
#include <sys/types.h>
#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zlib.h>

#define RAWIN_WINDOW 4096   /* float lists remembered for repeats (raw_pack.REPEAT_WINDOW) */

/* A file read once is dropped from the page cache when closed: WSL keeps file cache as Windows memory (2026-12-03,
 * the cache of a scoring pass reached 5 GB; rank_train.c does the same for its tables). platform.h does it. */
static void rawin_drop_cache(const char *path) { plat_drop_cache_path(path); }

typedef struct RawVal RawVal;
struct RawVal {
    uint8_t t;          /* the tag's kind: 0 null 1 false 2 true 3 int 4 float 5 string 7 list 8 object 11-14 specials */
    uint32_t n;         /* list items; object pairs */
    union {
        int64_t i;
        struct { int64_t m; int32_t e; } f;
        struct { uint32_t off, len; } s;   /* into the string table */
        RawVal *items;  /* list: n values; object: 2n (key, value) */
    } u;
};

typedef struct { int64_t *m; int32_t *e; uint32_t n; } RawFloats;

typedef struct {
    FILE *f;
    gzFile gz;
    bool packed, damaged, done, peek;   /* peek: never counts as reading a game */
    char *path;         /* for dropping its pages from the cache at close */
    /* xz */
    lzma_stream xz;
    uint8_t *in, *out;
    size_t out_at, out_len;
    bool in_end;
    /* the current record */
    uint8_t *rec;
    size_t rec_cap, rec_len, at;
    /* per-file tables */
    char *strs;
    size_t strs_len, strs_cap;
    uint32_t *str_off, *str_len;
    size_t n_strs, strs_n_cap;
    RawFloats ring[RAWIN_WINDOW];
    uint64_t next_list;
    /* per-record value arena */
    RawVal *vals;
    size_t n_vals, vals_cap;
    char *arena;   /* float mantissas / exponents of the record's float lists */
    size_t arena_len, arena_cap;
    /* output */
    char *text;
    size_t text_len, text_cap;
} RawIn;

/* ---- small helpers ---- */

static void *rawin_grow(void *p, size_t *cap, size_t need, size_t item) {
    if (need <= *cap) return p;
    size_t c = *cap ? *cap : 64;
    while (c < need) c *= 2;
    void *q = realloc(p, c * item);
    if (!q) { fputs("rawin: out of memory\n", stderr); exit(1); }
    *cap = c;
    return q;
}

static void rawin_put(RawIn *r, const char *s, size_t n) {
    r->text = rawin_grow(r->text, &r->text_cap, r->text_len + n + 1, 1);
    memcpy(r->text + r->text_len, s, n);
    r->text_len += n;
}

static void rawin_putc(RawIn *r, char c) { rawin_put(r, &c, 1); }

/* ---- the decompressed byte stream ---- */

static bool rawin_fill(RawIn *r) {   /* more decompressed bytes into out; false at the end (or damage) */
    if (r->damaged) return false;
    r->xz.next_out = r->out;
    r->xz.avail_out = 1 << 20;
    for (;;) {
        if (r->xz.avail_in == 0 && !r->in_end) {
            size_t got = fread(r->in, 1, 1 << 18, r->f);
            r->xz.next_in = r->in;
            r->xz.avail_in = got;
            if (got == 0) r->in_end = true;
        }
        lzma_ret ret = lzma_code(&r->xz, r->in_end ? LZMA_FINISH : LZMA_RUN);
        size_t made = (size_t)(1 << 20) - r->xz.avail_out;
        if (ret != LZMA_OK && ret != LZMA_STREAM_END) { r->damaged = true; }
        if (made > 0 || ret == LZMA_STREAM_END || r->damaged || (r->in_end && ret != LZMA_OK)) {
            r->out_at = 0;
            r->out_len = made;
            return made > 0;
        }
    }
}

static bool rawin_bytes(RawIn *r, uint8_t *dst, size_t n) {   /* exactly n bytes, or false */
    while (n) {
        if (r->out_at == r->out_len && !rawin_fill(r)) return false;
        size_t k = r->out_len - r->out_at < n ? r->out_len - r->out_at : n;
        memcpy(dst, r->out + r->out_at, k);
        r->out_at += k;
        dst += k;
        n -= k;
    }
    return true;
}

/* ---- the record's bytes ---- */

static bool rawin_uv(RawIn *r, uint64_t *v) {
    uint64_t x = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        if (r->at >= r->rec_len) return false;
        uint8_t c = r->rec[r->at++];
        x |= (uint64_t)(c & 0x7F) << shift;
        if (c < 0x80) { *v = x; return true; }
    }
    return false;
}

static int64_t rawin_unzz(uint64_t z) { return (z & 1) ? -(int64_t)((z + 1) >> 1) : (int64_t)(z >> 1); }

static bool rawin_zz(RawIn *r, int64_t *v) {
    uint64_t z;
    if (!rawin_uv(r, &z)) return false;
    *v = rawin_unzz(z);
    return true;
}

/* ---- values ---- */

static RawVal *rawin_vals(RawIn *r, size_t n) {   /* n fresh values (indices stay valid: callers keep indices) */
    r->vals = rawin_grow(r->vals, &r->vals_cap, r->n_vals + n, sizeof *r->vals);
    RawVal *v = r->vals + r->n_vals;
    memset(v, 0, n * sizeof *v);
    r->n_vals += n;
    return v;
}

/* Values live in one growing array, so a value is referred to by its index while children are decoded (a realloc
 * moves them); items are stored as an index too and turned into pointers only when the record is written. */
#define RAWIN_IDX(r, p) ((size_t)((p) - (r)->vals))

static bool rawin_value(RawIn *r, size_t slot);

static bool rawin_add_string(RawIn *r, size_t len) {
    if (r->at + len > r->rec_len) return false;
    r->strs = rawin_grow(r->strs, &r->strs_cap, r->strs_len + len, 1);
    memcpy(r->strs + r->strs_len, r->rec + r->at, len);
    r->at += len;
    size_t cap = r->strs_n_cap;
    r->str_off = rawin_grow(r->str_off, &cap, r->n_strs + 1, sizeof *r->str_off);
    cap = r->strs_n_cap;
    r->str_len = rawin_grow(r->str_len, &cap, r->n_strs + 1, sizeof *r->str_len);
    r->strs_n_cap = cap;
    r->str_off[r->n_strs] = (uint32_t)r->strs_len;
    r->str_len[r->n_strs] = (uint32_t)len;
    r->strs_len += len;
    r->n_strs++;
    return true;
}

static void rawin_remember(RawIn *r, const int64_t *m, const int32_t *e, uint32_t n) {
    RawFloats *slot = &r->ring[r->next_list % RAWIN_WINDOW];
    free(slot->m);
    free(slot->e);
    slot->m = malloc((n ? n : 1) * sizeof *slot->m);
    slot->e = malloc((n ? n : 1) * sizeof *slot->e);
    if (!slot->m || !slot->e) { fputs("rawin: out of memory\n", stderr); exit(1); }
    memcpy(slot->m, m, n * sizeof *m);
    memcpy(slot->e, e, n * sizeof *e);
    slot->n = n;
    r->next_list++;
}

/* a list of n floats as values (copied: the ring slot may be reused while this record is still being read) */
static void rawin_float_list(RawIn *r, size_t slot, const int64_t *m, const int32_t *e, uint32_t n) {
    size_t first = r->n_vals;
    RawVal *items = rawin_vals(r, n);
    for (uint32_t k = 0; k < n; k++) {
        items[k].t = 4;
        items[k].u.f.m = m[k];
        items[k].u.f.e = e[k];
    }
    r->vals[slot].t = 7;
    r->vals[slot].n = n;
    r->vals[slot].u.i = (int64_t)first;   /* index of the first item */
}

static bool rawin_value(RawIn *r, size_t slot) {
    if (r->at >= r->rec_len) return false;
    uint8_t t = r->rec[r->at++];
    uint64_t u, n, k;
    switch (t) {
    case 0: case 1: case 2: case 11: case 12: case 13: case 14:
        r->vals[slot].t = t;
        return true;
    case 3:
        r->vals[slot].t = 3;
        return rawin_zz(r, &r->vals[slot].u.i);
    case 4: {
        int64_t m, e;
        if (!rawin_zz(r, &m) || !rawin_zz(r, &e)) return false;
        r->vals[slot].t = 4;
        r->vals[slot].u.f.m = m;
        r->vals[slot].u.f.e = (int32_t)e;
        return true;
    }
    case 5:
        if (!rawin_uv(r, &n) || !rawin_add_string(r, (size_t)n)) return false;
        r->vals[slot].t = 5;
        r->vals[slot].u.s.off = r->str_off[r->n_strs - 1];
        r->vals[slot].u.s.len = r->str_len[r->n_strs - 1];
        return true;
    case 6:
        if (!rawin_uv(r, &u) || u >= r->n_strs) return false;
        r->vals[slot].t = 5;
        r->vals[slot].u.s.off = r->str_off[u];
        r->vals[slot].u.s.len = r->str_len[u];
        return true;
    case 7: case 15: {
        if (!rawin_uv(r, &n) || n > r->rec_len) return false;
        size_t first = r->n_vals;
        rawin_vals(r, (size_t)n);
        for (uint64_t j = 0; j < n; j++) {
            if (t == 15) {
                r->vals[first + j].t = 3;
                if (!rawin_zz(r, &r->vals[first + j].u.i)) return false;
            } else if (!rawin_value(r, first + j)) return false;
        }
        r->vals[slot].t = 7;
        r->vals[slot].n = (uint32_t)n;
        r->vals[slot].u.i = (int64_t)first;
        return true;
    }
    case 8: {
        if (!rawin_uv(r, &n) || n > r->rec_len) return false;
        size_t first = r->n_vals;
        rawin_vals(r, (size_t)(2 * n));
        for (uint64_t j = 0; j < 2 * n; j++)
            if (!rawin_value(r, first + j)) return false;
        r->vals[slot].t = 8;
        r->vals[slot].n = (uint32_t)n;
        r->vals[slot].u.i = (int64_t)first;
        return true;
    }
    case 9: {
        if (!rawin_uv(r, &n) || n > r->rec_len) return false;
        r->arena = rawin_grow(r->arena, &r->arena_cap, (size_t)n * (sizeof(int64_t) + sizeof(int32_t)), 1);
        int64_t *m = (int64_t *)(void *)r->arena;
        int32_t *e = (int32_t *)(void *)(r->arena + (size_t)n * sizeof(int64_t));
        for (uint64_t j = 0; j < n; j++) { int64_t x; if (!rawin_zz(r, &x)) return false; e[j] = (int32_t)x; }
        for (uint64_t j = 0; j < n; j++) if (!rawin_zz(r, &m[j])) return false;
        rawin_remember(r, m, e, (uint32_t)n);
        rawin_float_list(r, slot, m, e, (uint32_t)n);
        return true;
    }
    case 10: {
        if (!rawin_uv(r, &u) || u == 0 || u > r->next_list || u > RAWIN_WINDOW) return false;
        RawFloats *src = &r->ring[(r->next_list - u) % RAWIN_WINDOW];
        uint32_t cnt = src->n;
        /* copy first: remembering may free the source slot */
        r->arena = rawin_grow(r->arena, &r->arena_cap, (size_t)cnt * (sizeof(int64_t) + sizeof(int32_t)), 1);
        int64_t *m = (int64_t *)(void *)r->arena;
        int32_t *e = (int32_t *)(void *)(r->arena + (size_t)cnt * sizeof(int64_t));
        memcpy(m, src->m, cnt * sizeof *m);
        memcpy(e, src->e, cnt * sizeof *e);
        rawin_remember(r, m, e, cnt);
        rawin_float_list(r, slot, m, e, cnt);
        return true;
    }
    case 16: {   /* n objects with the same nk keys, one column (a list value) per key */
        uint64_t nk;
        if (!rawin_uv(r, &n) || !rawin_uv(r, &nk) || n > r->rec_len || nk > r->rec_len) return false;
        size_t keys = r->n_vals;
        rawin_vals(r, (size_t)nk);
        for (k = 0; k < nk; k++) if (!rawin_value(r, keys + k)) return false;
        size_t cols = r->n_vals;
        rawin_vals(r, (size_t)nk);
        for (k = 0; k < nk; k++) {
            if (!rawin_value(r, cols + k)) return false;
            if (r->vals[cols + k].t != 7 || r->vals[cols + k].n != n) return false;
        }
        size_t objs = r->n_vals;
        rawin_vals(r, (size_t)n);
        size_t pairs = r->n_vals;
        rawin_vals(r, (size_t)(2 * n * nk));
        for (uint64_t i = 0; i < n; i++) {
            for (k = 0; k < nk; k++) {
                r->vals[pairs + (i * nk + k) * 2] = r->vals[keys + k];
                r->vals[pairs + (i * nk + k) * 2 + 1] = r->vals[(size_t)r->vals[cols + k].u.i + i];
            }
            r->vals[objs + i].t = 8;
            r->vals[objs + i].n = (uint32_t)nk;
            r->vals[objs + i].u.i = (int64_t)(pairs + i * nk * 2);
        }
        r->vals[slot].t = 7;
        r->vals[slot].n = (uint32_t)n;
        r->vals[slot].u.i = (int64_t)objs;
        return true;
    }
    case 17: {   /* n rows of k values, stored as k columns */
        if (!rawin_uv(r, &n) || !rawin_uv(r, &k) || n > r->rec_len || k > 64) return false;
        size_t cols = r->n_vals;
        rawin_vals(r, (size_t)k);
        for (uint64_t j = 0; j < k; j++) {
            if (!rawin_value(r, cols + j)) return false;
            if (r->vals[cols + j].t != 7 || r->vals[cols + j].n != n) return false;
        }
        size_t rows = r->n_vals;
        rawin_vals(r, (size_t)n);
        size_t cells = r->n_vals;
        rawin_vals(r, (size_t)(n * k));
        for (uint64_t i = 0; i < n; i++) {
            for (uint64_t j = 0; j < k; j++)
                r->vals[cells + i * k + j] = r->vals[(size_t)r->vals[cols + j].u.i + i];
            r->vals[rows + i].t = 7;
            r->vals[rows + i].n = (uint32_t)k;
            r->vals[rows + i].u.i = (int64_t)(cells + i * k);
        }
        r->vals[slot].t = 7;
        r->vals[slot].n = (uint32_t)n;
        r->vals[slot].u.i = (int64_t)rows;
        return true;
    }
    default:
        return false;
    }
}

/* ---- JSON text ---- */

static void rawin_write_str(RawIn *r, uint32_t off, uint32_t len) {
    rawin_putc(r, '"');
    const unsigned char *s = (const unsigned char *)r->strs + off;
    size_t from = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = s[i];
        if (c >= 0x20 && c != '"' && c != '\\') continue;
        rawin_put(r, (const char *)s + from, i - from);
        char esc[8];
        if (c == '"') rawin_put(r, "\\\"", 2);
        else if (c == '\\') rawin_put(r, "\\\\", 2);
        else if (c == '\n') rawin_put(r, "\\n", 2);
        else if (c == '\r') rawin_put(r, "\\r", 2);
        else if (c == '\t') rawin_put(r, "\\t", 2);
        else { snprintf(esc, sizeof esc, "\\u%04x", c); rawin_put(r, esc, 6); }
        from = i + 1;
    }
    rawin_put(r, (const char *)s + from, len - from);
    rawin_putc(r, '"');
}

static size_t rawin_itoa(char *out, int64_t v) {   /* decimal digits of v (faster than snprintf, the hot path) */
    char tmp[24];
    size_t n = 0, k = 0;
    uint64_t u = v < 0 ? (uint64_t)0 - (uint64_t)v : (uint64_t)v;
    do { tmp[n++] = (char)('0' + u % 10); u /= 10; } while (u);
    if (v < 0) out[k++] = '-';
    while (n) out[k++] = tmp[--n];
    return k;
}

static void rawin_write(RawIn *r, size_t idx) {
    RawVal v = r->vals[idx];
    char num[48];
    size_t k;
    switch (v.t) {
    case 0: rawin_put(r, "null", 4); break;
    case 1: rawin_put(r, "false", 5); break;
    case 2: rawin_put(r, "true", 4); break;
    case 3: rawin_put(r, num, rawin_itoa(num, v.u.i)); break;
    case 4:
        k = rawin_itoa(num, v.u.f.m);
        num[k++] = 'e';
        k += rawin_itoa(num + k, v.u.f.e);
        rawin_put(r, num, k);
        break;
    case 5: rawin_write_str(r, v.u.s.off, v.u.s.len); break;
    case 11: rawin_put(r, "NaN", 3); break;
    case 12: rawin_put(r, "Infinity", 8); break;
    case 13: rawin_put(r, "-Infinity", 9); break;
    case 14: rawin_put(r, "-0.0", 4); break;
    case 7:
        rawin_putc(r, '[');
        for (uint32_t k = 0; k < v.n; k++) {
            if (k) rawin_putc(r, ',');
            rawin_write(r, (size_t)v.u.i + k);
        }
        rawin_putc(r, ']');
        break;
    case 8:
        rawin_putc(r, '{');
        for (uint32_t k = 0; k < v.n; k++) {
            if (k) rawin_putc(r, ',');
            rawin_write(r, (size_t)v.u.i + 2 * k);
            rawin_putc(r, ':');
            rawin_write(r, (size_t)v.u.i + 2 * k + 1);
        }
        rawin_putc(r, '}');
        break;
    default: break;
    }
}

/* ---- duplicates (RAWIN_SKIP / RAWIN_NEW) ---- */

typedef struct { char **keys; size_t cap, n; bool loaded, active; FILE *add; } RawinSeen;
static RawinSeen rawin_seen;

static uint64_t rawin_hash(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 1099511628211ull;
    return h;
}

static bool rawin_seen_add(const char *s, size_t n) {   /* true when it was new */
    RawinSeen *t = &rawin_seen;
    if ((t->n + 1) * 2 > t->cap) {
        size_t cap = t->cap ? t->cap * 2 : 1 << 16;
        char **keys = calloc(cap, sizeof *keys);
        if (!keys) { fputs("rawin: out of memory\n", stderr); exit(1); }
        for (size_t i = 0; i < t->cap; i++) {
            if (!t->keys[i]) continue;
            size_t j = rawin_hash(t->keys[i], strlen(t->keys[i])) & (cap - 1);
            while (keys[j]) j = (j + 1) & (cap - 1);
            keys[j] = t->keys[i];
        }
        free(t->keys);
        t->keys = keys;
        t->cap = cap;
    }
    size_t j = rawin_hash(s, n) & (t->cap - 1);
    for (; t->keys[j]; j = (j + 1) & (t->cap - 1))
        if (strlen(t->keys[j]) == n && memcmp(t->keys[j], s, n) == 0) return false;
    char *k = malloc(n + 1);
    if (!k) { fputs("rawin: out of memory\n", stderr); exit(1); }
    memcpy(k, s, n);
    k[n] = 0;
    t->keys[j] = k;
    t->n++;
    return true;
}

static void rawin_seen_load(void) {
    RawinSeen *t = &rawin_seen;
    if (t->loaded) return;
    t->loaded = true;
    const char *skip = getenv("RAWIN_SKIP"), *add = getenv("RAWIN_NEW");
    t->active = (skip && *skip) || (add && *add);   /* off unless asked for (a tool may read a file twice) */
    if (skip && *skip) {
        FILE *f = fopen(skip, "rb");
        if (f) {
            char line[4096];
            while (fgets(line, sizeof line, f)) {
                size_t n = strcspn(line, "\r\n");
                if (n) rawin_seen_add(line, n);
            }
            fclose(f);
        }
    }
    if (add && *add) {
        t->add = fopen(add, "ab");
        if (!t->add) { fprintf(stderr, "rawin: cannot write %s\n", add); exit(1); }
    }
}

/* the record's "file" name (the root object's key "file"); false when there is none */
static bool rawin_file_name(RawIn *r, const char **s, size_t *n) {
    RawVal root = r->vals[0];
    if (root.t != 8) return false;
    for (uint32_t k = 0; k < root.n; k++) {
        RawVal key = r->vals[(size_t)root.u.i + 2 * k], val = r->vals[(size_t)root.u.i + 2 * k + 1];
        if (key.t == 5 && key.u.s.len == 4 && memcmp(r->strs + key.u.s.off, "file", 4) == 0 && val.t == 5) {
            *s = r->strs + val.u.s.off;
            *n = val.u.s.len;
            return true;
        }
    }
    return false;
}

/* ---- the reader ---- */

static RawIn *rawin_open(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    RawIn *r = calloc(1, sizeof *r);
    if (!r) { fputs("rawin: out of memory\n", stderr); exit(1); }
    r->path = malloc(strlen(path) + 1);
    if (!r->path) { fputs("rawin: out of memory\n", stderr); exit(1); }
    strcpy(r->path, path);
    char magic[6] = {0};
    size_t got = fread(magic, 1, 6, f);
    if (got == 6 && memcmp(magic, "GRPK1\n", 6) == 0) {
        r->packed = true;
        r->f = f;
        lzma_stream init = LZMA_STREAM_INIT;
        r->xz = init;
        if (lzma_stream_decoder(&r->xz, UINT64_MAX, 0) != LZMA_OK) { fclose(f); free(r); return NULL; }
        r->in = malloc(1 << 18);
        r->out = malloc(1 << 20);
        if (!r->in || !r->out) { fputs("rawin: out of memory\n", stderr); exit(1); }
        rawin_seen_load();
    } else {
        fclose(f);
        r->gz = gzopen(path, "rb");
        if (!r->gz) { free(r); return NULL; }
        gzbuffer(r->gz, 1 << 18);
    }
    return r;
}

/* the same, for a look at a file's first record that must not count as reading that game */
static RawIn *rawin_open_peek(const char *path) {
    RawIn *r = rawin_open(path);
    if (r) r->peek = true;
    return r;
}

static bool rawin_finish_text(RawIn *r, char **text, size_t *n) {
    r->text = rawin_grow(r->text, &r->text_cap, r->text_len + YYJSON_PADDING_SIZE + 1, 1);
    memset(r->text + r->text_len, 0, YYJSON_PADDING_SIZE + 1);
    *text = r->text;
    *n = r->text_len;
    return true;
}

static bool rawin_next(RawIn *r, char **text, size_t *n) {
    if (r->done) return false;
    r->text_len = 0;
    if (!r->packed) {   /* a JSON line of any length */
        for (;;) {
            r->text = rawin_grow(r->text, &r->text_cap, r->text_len + (1 << 16) + YYJSON_PADDING_SIZE + 1, 1);
            if (!gzgets(r->gz, r->text + r->text_len, 1 << 16)) break;
            r->text_len += strlen(r->text + r->text_len);
            if (r->text_len && r->text[r->text_len - 1] == '\n') break;
        }
        int err = Z_OK;
        gzerror(r->gz, &err);
        if (err != Z_OK && err != Z_STREAM_END) { r->damaged = true; r->done = true; return false; }
        while (r->text_len && (r->text[r->text_len - 1] == '\n' || r->text[r->text_len - 1] == '\r')) r->text_len--;
        if (!r->text_len) {
            if (gzeof(r->gz)) { r->done = true; return false; }
            return rawin_next(r, text, n);   /* an empty line */
        }
        return rawin_finish_text(r, text, n);
    }
    for (;;) {
        /* the record's length: a varint, read byte by byte from the stream */
        uint64_t len = 0;
        int shift = 0;
        uint8_t c;
        for (;;) {
            if (!rawin_bytes(r, &c, 1)) {
                if (shift) r->damaged = true;
                r->done = true;
                return false;
            }
            len |= (uint64_t)(c & 0x7F) << shift;
            if (c < 0x80) break;
            shift += 7;
            if (shift > 56) { r->damaged = true; r->done = true; return false; }
        }
        r->rec = rawin_grow(r->rec, &r->rec_cap, (size_t)len + 1, 1);
        if (!rawin_bytes(r, r->rec, (size_t)len)) { r->damaged = true; r->done = true; return false; }
        r->rec_len = (size_t)len;
        r->at = 0;
        r->n_vals = 0;
        rawin_vals(r, 1);
        if (!rawin_value(r, 0) || r->at != r->rec_len) { r->damaged = true; r->done = true; return false; }
        const char *name;
        size_t name_n;
        if (rawin_seen.active && !r->peek && rawin_file_name(r, &name, &name_n)) {
            if (!rawin_seen_add(name, name_n)) continue;   /* a game already read: its first copy counts */
            if (rawin_seen.add) { fwrite(name, 1, name_n, rawin_seen.add); fputc('\n', rawin_seen.add); }
        }
        r->text_len = 0;
        rawin_write(r, 0);
        return rawin_finish_text(r, text, n);
    }
}

static bool rawin_damaged(const RawIn *r) { return r->damaged; }

static void rawin_close(RawIn *r) {
    if (!r) return;
    if (r->packed) {
        lzma_end(&r->xz);
        fclose(r->f);
        for (size_t i = 0; i < RAWIN_WINDOW; i++) { free(r->ring[i].m); free(r->ring[i].e); }
    } else if (r->gz) {
        gzclose(r->gz);
    }
    if (rawin_seen.add) fflush(rawin_seen.add);
    if (!r->peek) rawin_drop_cache(r->path);   /* a peek's file is read again right after */
    free(r->path);
    free(r->in); free(r->out); free(r->rec); free(r->strs); free(r->str_off); free(r->str_len);
    free(r->vals); free(r->arena); free(r->text);
    free(r);
}

#endif
