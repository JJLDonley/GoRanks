/* analyse: per-move analysis of SGF games with KataGo's JSON analysis engine, in C (the pipeline has no Python
 * steps). A port of the earlier Python feature extractor (archived) for what the runs use: the same queries, the same
 * features CSV and the same raw records (one JSON line per game, read by src/rawin.h), field for field.
 *
 *   analyse OUT.csv SGF_DIR|FILE|@LIST... [--profiles a,b,...] [--visits 8] [--skip 40] [--sample 30]
 *           [--per-phase N] [--in-flight 8] [--raw RAW.jsonl[.gz]] [--multi]
 *
 * Per game: the human SL net's policy under each profile at every sampled turn (the played move's probability and the
 * largest one; the raw record keeps the top 24 moves plus the played move), and one search at --visits on the
 * sampled turns and the turns after them (score, win rate, candidates, ownership).
 *   default  one 1-visit query per profile plus the engine query: works with any KataGo build
 *   --multi  one query per game: the engine search and every profile at once (humanSLProfiles), for the GoRanks
 *            KataGo fork (C:\KataGo-gr, branch goranks-multi-profile); 18x less output to read
 *   --full DIR [--visit-ladder 10,50,100,250] [--moves-ownership 5]
 *            per game, DIR/<game>.jsonl.gz (written when the game is complete): its raw record line, then every
 *            engine answer kept whole, one JSON line each ({"file","visits","turn","answer"}): the candidates with
 *            their PV and PV visits, KataGo's policy, the ownership, and each of the top --moves-ownership
 *            candidates' own ownership; every number as KataGo sent it (the same double). --visit-ladder adds a search of its own at each level (on the same turns as
 *            --visits); --visits' own search is kept whole too.
 * The Python extractor's --candidates and --ladder are not ported (no run uses them now): refused.
 *
 * KataGo: GORANK_KATAGO, GORANK_CONFIG, GORANK_MODEL, GORANK_HUMAN_MODEL, GORANK_OVERRIDES (the Python
 * pipeline's defaults). A Windows katago.exe started from WSL gets Windows paths. Its log: OUT.csv.katago.log. If KataGo dies it is
 * restarted on the games not yet started; the games in flight are retried one at a time afterwards, and a game that
 * kills KataGo on its own is listed in OUT.csv.quarantine.txt.
 *
 * SGF: as the Python reader (first game tree, first variation at every fork; UTF-8, a few damaged bytes as "#<byte>",
 * otherwise GB18030; Fox ranks 10级 -> 10k, 9段 -> 9d, P9段 -> 9p; Fox komi 0.5 / 7.5 Chinese / 6.5).
 *
 * Build: make (or cc -O2 -std=c17 -I<yyjson src> -o analyse src/analyse.c <yyjson src>/yyjson.c -lz -lm) */
#define _GNU_SOURCE
#include "platform.h"   /* the OS-specific calls (first: it sets the feature macros) */
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <iconv.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

#include "yyjson.h"

typedef int32_t i32;
typedef int64_t i64;
typedef double f64;

#define RAW_TOP 24           /* human-policy moves kept per turn and profile (plus the played move) */
#define MAX_OUTSTANDING 40   /* queries sent and not yet fully answered */
#define PROFILES_MAX 64
static const char GTP_COLUMNS[] = "ABCDEFGHJKLMNOPQRST";

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) { fprintf(stderr, "analyse: out of memory\n"); exit(1); }
    return q;
}
static char *xstrdup(const char *s) { size_t n = strlen(s); char *d = xrealloc(NULL, n + 1); memcpy(d, s, n + 1); return d; }
static f64 now(void) { return plat_now(); }

/* ---- growable text ------------------------------------------------------------------------------------------------ */
typedef struct { char *s; size_t n, cap; } Text;
static void text_add(Text *t, const char *s, size_t n) {
    if (t->n + n + 1 > t->cap) { t->cap = (t->n + n + 1) * 2; t->s = xrealloc(t->s, t->cap); }
    memcpy(t->s + t->n, s, n); t->n += n; t->s[t->n] = 0;
}
static void text_put(Text *t, const char *s) { text_add(t, s, strlen(s)); }
static void text_fmt(Text *t, const char *fmt, ...) {
    char buf[512]; va_list a; va_start(a, fmt); i32 n = vsnprintf(buf, sizeof buf, fmt, a); va_end(a);
    if (n >= (i32)sizeof buf) { char *big = xrealloc(NULL, (size_t)n + 1); va_start(a, fmt); vsnprintf(big, (size_t)n + 1, fmt, a); va_end(a); text_add(t, big, (size_t)n); free(big); }
    else text_add(t, buf, (size_t)n);
}

/* ---- decoding ---------------------------------------------------------------------------------
 * Strict UTF-8 as Python decodes it; an invalid sequence is its maximal subpart (one U+FFFD each with errors="replace"). */
static size_t utf8_valid_len(const unsigned char *s, size_t n) {   /* bytes of a valid character at s, 0 if invalid */
    unsigned c = s[0];
    if (c < 0x80) return 1;
    size_t len; unsigned lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) { len = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
    else if (c >= 0xF0 && c <= 0xF4) { len = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
    else return 0;
    for (size_t k = 1; k < len; k++) {
        if (k >= n) return 0;
        unsigned d = s[k];
        if (d < (k == 1 ? lo : 0x80) || d > (k == 1 ? hi : 0xBF)) return 0;
    }
    return len;
}
static size_t utf8_bad_len(const unsigned char *s, size_t n) {   /* the maximal subpart of an invalid sequence at s */
    unsigned c = s[0];
    size_t len; unsigned lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) len = 2;
    else if (c >= 0xE0 && c <= 0xEF) { len = 3; if (c == 0xE0) lo = 0xA0; if (c == 0xED) hi = 0x9F; }
    else if (c >= 0xF0 && c <= 0xF4) { len = 4; if (c == 0xF0) lo = 0x90; if (c == 0xF4) hi = 0x8F; }
    else return 1;
    size_t k = 1;
    for (; k < len && k < n; k++) {
        unsigned d = s[k];
        if (d < (k == 1 ? lo : 0x80) || d > (k == 1 ? hi : 0xBF)) break;
    }
    return k;
}
/* UTF-8 with each byte of an invalid sequence as "#<byte>" (the "gorank_bytes" error handler) */
static char *utf8_with_byte_numbers(const unsigned char *s, size_t n) {
    Text t = {0};
    for (size_t i = 0; i < n;) {
        size_t v = utf8_valid_len(s + i, n - i);
        if (v) { text_add(&t, (const char *)s + i, v); i += v; continue; }
        size_t b = utf8_bad_len(s + i, n - i);
        for (size_t k = 0; k < b; k++) text_fmt(&t, "#%u", s[i + k]);
        i += b;
    }
    if (!t.s) text_add(&t, "", 0);
    return t.s;
}
static char *gb18030_to_utf8(const unsigned char *s, size_t n) {   /* NULL when not valid GB18030 */
    iconv_t cd = iconv_open("UTF-8", "GB18030");
    if (cd == (iconv_t)-1) return NULL;
    size_t cap = n * 4 + 16, left_in = n, left_out = cap;
    char *out = xrealloc(NULL, cap + 1), *in = (char *)s, *o = out;
    size_t r = iconv(cd, &in, &left_in, &o, &left_out);
    iconv_close(cd);
    if (r == (size_t)-1 || left_in) { free(out); return NULL; }
    *o = 0;
    return out;
}
static char *decode_sgf(const unsigned char *s, size_t n) {
    size_t damaged = 0;
    bool valid = true;
    for (size_t i = 0; i < n;) {
        size_t v = utf8_valid_len(s + i, n - i);
        if (v) {
            if (v == 3 && s[i] == 0xEF && s[i + 1] == 0xBF && s[i + 2] == 0xBD) damaged++;   /* an existing U+FFFD */
            i += v;
        } else { valid = false; damaged++; i += utf8_bad_len(s + i, n - i); }
    }
    if (valid) { char *t = xrealloc(NULL, n + 1); memcpy(t, s, n); t[n] = 0; return t; }
    if (damaged <= 8) return utf8_with_byte_numbers(s, n);
    char *g = gb18030_to_utf8(s, n);
    return g ? g : utf8_with_byte_numbers(s, n);
}

/* ---- SGF ---------------------------------------------------------------------- */
typedef struct { char key[16]; char **vals; i32 n; } Prop;
typedef struct { char color; bool pass; i32 x, y; } Move;
typedef struct {
    Prop *props; i32 n_props;   /* the root's properties (B / W excluded), values in order */
    Move *moves; i32 n_moves;
} Game;

static Prop *game_prop(Game *g, const char *key) {
    for (i32 i = 0; i < g->n_props; i++) if (!strcmp(g->props[i].key, key)) return &g->props[i];
    return NULL;
}
static void prop_add(Game *g, const char *key, char *val) {
    Prop *p = game_prop(g, key);
    if (!p) {
        g->props = xrealloc(g->props, (size_t)(g->n_props + 1) * sizeof *g->props);
        p = &g->props[g->n_props++];
        memset(p, 0, sizeof *p);
        snprintf(p->key, sizeof p->key, "%s", key);
    }
    p->vals = xrealloc(p->vals, (size_t)(p->n + 1) * sizeof *p->vals);
    p->vals[p->n++] = val;
}
static bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
static char *strip_copy(const char *s) {
    while (*s && is_space(*s)) s++;
    size_t n = strlen(s);
    while (n && is_space(s[n - 1])) n--;
    char *d = xrealloc(NULL, n + 1); memcpy(d, s, n); d[n] = 0;
    return d;
}
/* prop(key): the first value, stripped ("" when none); the text stays valid for the next 15 calls */
static const char *game_get(Game *g, const char *key) {
    static char *ring[16]; static i32 at;
    at = (at + 1) % 16;
    free(ring[at]);
    Prop *p = game_prop(g, key);
    ring[at] = strip_copy(p && p->n ? p->vals[0] : "");
    return ring[at];
}
/* point(v): (x, y) from the top left; a pass for "", one letter or "tt" */
static void sgf_point(const char *v, bool *pass, i32 *x, i32 *y) {
    char *s = strip_copy(v);
    *pass = strlen(s) < 2 || !strcmp(s, "tt");
    *x = *pass ? 0 : (unsigned char)s[0] - 97; *y = *pass ? 0 : (unsigned char)s[1] - 97;
    free(s);
}
/* one value [..] at text[i] (after optional whitespace): its end, or 0 when there is none */
static size_t sgf_value(const char *t, size_t i, size_t n, size_t *vs, size_t *ve) {
    while (i < n && is_space(t[i])) i++;
    if (i >= n || t[i] != '[') return 0;
    size_t s = ++i;
    while (i < n && t[i] != ']') { if (t[i] == '\\' && i + 1 < n) i++; i++; }
    if (i >= n) return 0;
    *vs = s; *ve = i;
    return i + 1;
}
static char *unescape(const char *t, size_t s, size_t e) {   /* x.replace("\\]", "]").replace("\\\\", "\\") */
    Text a = {0};
    for (size_t i = s; i < e; i++) {
        if (t[i] == '\\' && i + 1 < e && t[i + 1] == ']') { text_add(&a, "]", 1); i++; }
        else text_add(&a, t + i, 1);
    }
    Text b = {0};
    for (size_t i = 0; i < a.n; i++) {
        if (a.s[i] == '\\' && i + 1 < a.n && a.s[i + 1] == '\\') { text_add(&b, "\\", 1); i++; }
        else text_add(&b, a.s + i, 1);
    }
    free(a.s);
    if (!b.s) text_add(&b, "", 0);
    return b.s;
}
static void sgf_parse(const char *t, Game *g) {
    size_t n = strlen(t), pos = 0;
    i32 depth = 0, follow = 1;
    bool done[4096] = {0};   /* depths whose first variation has ended */
    bool in_node = false, first_node = true, node_is_root = false;
    while (pos < n) {
        size_t i = pos;
        while (i < n && is_space(t[i])) i++;
        if (i >= n) break;
        char c = t[i];
        if (c == '(') {
            pos = i + 1; depth++;
            if (depth == follow + 1 && depth - 1 >= 0 && depth - 1 < 4096 && !done[depth - 1]) follow = depth;
            continue;
        }
        if (c == ')') {
            pos = i + 1;
            if (depth == follow) { if (depth - 1 >= 0 && depth - 1 < 4096) done[depth - 1] = true; follow = -1; }
            depth--;
            continue;
        }
        if (c == ';') {
            pos = i + 1;
            if (depth != follow) continue;
            in_node = true;
            node_is_root = first_node;
            first_node = false;
            continue;
        }
        if (isalpha((unsigned char)c)) {
            size_t ks = i;
            while (i < n && isalpha((unsigned char)t[i])) i++;
            size_t ke = i, vs, ve, e = sgf_value(t, i, n, &vs, &ve);
            if (!e) { pos = ks + 1; continue; }   /* not a property: skip one character */
            char key[16]; size_t kl = ke - ks < 15 ? ke - ks : 15;
            for (size_t k = 0; k < kl; k++) key[k] = (char)toupper((unsigned char)t[ks + k]);
            key[kl] = 0;
            char **vals = NULL; i32 nv = 0;
            size_t at = e;
            for (;;) {
                vals = xrealloc(vals, (size_t)(nv + 1) * sizeof *vals);
                vals[nv++] = unescape(t, vs, ve);
                size_t e2 = sgf_value(t, at, n, &vs, &ve);
                if (!e2) break;
                at = e2;
            }
            pos = at;
            bool use = depth == follow && in_node;
            if (use) {
                bool move = !strcmp(key, "B") || !strcmp(key, "W");
                if (node_is_root && !move) {
                    for (i32 k = 0; k < nv; k++) prop_add(g, key, vals[k]);
                    vals = NULL;
                }
                if (move) {
                    g->moves = xrealloc(g->moves, (size_t)(g->n_moves + 1) * sizeof *g->moves);
                    Move *m = &g->moves[g->n_moves++];
                    m->color = key[0];
                    sgf_point(vals[0], &m->pass, &m->x, &m->y);
                }
            }
            if (vals) { for (i32 k = 0; k < nv; k++) free(vals[k]); free(vals); }
            continue;
        }
        pos = i + 1;   /* anything else: skip one character */
    }
}
static i32 game_size(Game *g) {
    const char *s = game_get(g, "SZ");
    if (!*s) return 19;
    char *end; long v = strtol(s, &end, 10);
    if (end == s || (*end && *end != ':')) return 19;
    return (i32)v;
}
static bool parse_float(const char *s, f64 *out) {   /* Python float(): the whole text (whitespace around) */
    char *end; errno = 0;
    while (is_space(*s)) s++;
    if (!*s) return false;
    f64 v = strtod(s, &end);
    if (end == s) return false;
    while (is_space(*end)) end++;
    if (*end) return false;
    *out = v;
    return true;
}
static i32 game_handicap(Game *g) {   /* max(0, int(float(HA or 0))), 0 when not a number */
    const char *s = game_get(g, "HA");
    if (!*s) return 0;
    f64 v;
    if (!parse_float(s, &v) || !isfinite(v)) return 0;
    v = trunc(v);
    return v > 0 ? (i32)v : 0;
}
/* fox_rank: 10级 -> 10k, 9段 -> 9d, P9段 -> 9p; NULL when the text is not one */
static char *fox_rank(const char *t) {
    const char *s = t;
    while (is_space(*s)) s++;
    bool pro = false;
    if (*s == 'P') { pro = true; s++; while (is_space(*s)) s++; }
    const char *d = s;
    while (isdigit((unsigned char)*s)) s++;
    if (s == d) return NULL;
    size_t nd = (size_t)(s - d);
    while (is_space(*s)) s++;
    char kind;
    if (!strncmp(s, "级", strlen("级"))) { kind = 'k'; s += strlen("级"); }
    else if (!strncmp(s, "段", strlen("段"))) { kind = 'd'; s += strlen("段"); }
    else return NULL;
    while (is_space(*s)) s++;
    if (*s) return NULL;
    char *out = xrealloc(NULL, nd + 2);
    memcpy(out, d, nd); out[nd] = pro ? 'p' : kind; out[nd + 1] = 0;
    return out;
}
static void game_normalise(Game *g) {
    bool fox = false;
    Prop *ap = game_prop(g, "AP");
    for (i32 i = 0; ap && i < ap->n; i++) {
        char *low = xstrdup(ap->vals[i]);
        for (char *c = low; *c; c++) *c = (char)tolower((unsigned char)*c);
        if (strstr(low, "foxwq")) fox = true;
        free(low);
    }
    for (i32 k = 0; k < 2 && !fox; k++) {
        Prop *p = game_prop(g, k ? "WR" : "BR");
        for (i32 i = 0; p && i < p->n; i++) if (strstr(p->vals[i], "级") || strstr(p->vals[i], "段")) fox = true;
    }
    for (i32 k = 0; k < 2; k++) {
        Prop *p = game_prop(g, k ? "WR" : "BR");
        if (p && p->n) {
            char *r = fox_rank(p->vals[0]);
            char *keep = r ? r : xstrdup(p->vals[0]);
            for (i32 i = 0; i < p->n; i++) free(p->vals[i]);
            p->vals[0] = keep; p->n = 1;
        }
    }
    if (fox) {
        char *low = xstrdup(game_get(g, "RU"));
        for (char *c = low; *c; c++) *c = (char)tolower((unsigned char)*c);
        const char *km = game_handicap(g) >= 1 ? "0.5" : strstr(low, "chinese") ? "7.5" : "6.5";
        free(low);
        Prop *p = game_prop(g, "KM");
        if (p) { for (i32 i = 0; i < p->n; i++) free(p->vals[i]); p->n = 0; }
        prop_add(g, "KM", xstrdup(km));
    }
}
static bool game_load(const char *path, Game *g) {
    memset(g, 0, sizeof *g);
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    Text raw = {0};
    char buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) text_add(&raw, buf, n);
    fclose(f);
    char *t = decode_sgf((const unsigned char *)(raw.s ? raw.s : ""), raw.n);
    free(raw.s);
    sgf_parse(t, g);
    free(t);
    game_normalise(g);
    return true;
}
static void game_free(Game *g) {
    for (i32 i = 0; i < g->n_props; i++) { for (i32 k = 0; k < g->props[i].n; k++) free(g->props[i].vals[k]); free(g->props[i].vals); }
    free(g->props); free(g->moves);
    memset(g, 0, sizeof *g);
}

/* ---- the games' turns ----------------------------------------------------------------------- */
static bool scoreable(const Game *g, i32 i) {
    char expect = i == 0 ? 'B' : (g->moves[i - 1].color == 'B' ? 'W' : 'B');
    return !g->moves[i].pass && g->moves[i].color == expect;
}
static i32 phase_of(i32 move_number) { return move_number <= 60 ? 0 : move_number <= 150 ? 1 : 2; }
static i32 thin(i32 *lst, i32 n, i32 keep, i32 *out) {   /* _thin: every len/keep-th one */
    if (keep <= 0 || n <= keep) { memcpy(out, lst, (size_t)n * sizeof *out); return n; }
    for (i32 k = 0; k < keep; k++) out[k] = lst[(i64)k * n / keep];
    return keep;
}
static int cmp_i32(const void *a, const void *b) { i32 x = *(const i32 *)a, y = *(const i32 *)b; return (x > y) - (x < y); }
static i32 sample_turns(const Game *g, i32 skip, i32 sample, i32 per_phase, i32 *out) {
    i32 n = g->n_moves, total = 0;
    i32 *lst = xrealloc(NULL, (size_t)(n + 1) * sizeof *lst), *tmp = xrealloc(NULL, (size_t)(n + 1) * sizeof *tmp);
    for (i32 c = 0; c < 2; c++) {
        char color = c ? 'W' : 'B';
        if (per_phase > 0) {
            for (i32 ph = 0; ph < 3; ph++) {
                i32 m = 0;
                for (i32 i = 0; i < n; i++) if (g->moves[i].color == color && scoreable(g, i) && phase_of(i + 1) == ph) lst[m++] = i;
                total += thin(lst, m, per_phase, out + total);
            }
        } else {
            i32 m = 0;
            for (i32 i = skip > 0 ? skip : 0; i < n; i++) if (g->moves[i].color == color && scoreable(g, i)) lst[m++] = i;
            total += thin(lst, m, sample, out + total);
        }
    }
    free(lst); free(tmp);
    qsort(out, (size_t)total, sizeof *out, cmp_i32);
    return total;
}

/* ---- settings ------------------------------------------------------------------------------------ */
static const char *env_or(const char *k, const char *d) { const char *v = getenv(k); return v && *v ? v : d; }
static char KATAGO[1024], CONFIG[1024], MODEL[1024], HUMAN_MODEL[1024], OVERRIDES[1024];
static void settings_load(void) {
    const char *dir = env_or("GORANK_KATAGO_DIR", "katago");
    char d[1024];
    snprintf(d, sizeof d, "%s/windows-opencl/katago.exe", dir); snprintf(KATAGO, sizeof KATAGO, "%s", env_or("GORANK_KATAGO", d));
    snprintf(d, sizeof d, "%s/windows-opencl/analysis_example.cfg", dir); snprintf(CONFIG, sizeof CONFIG, "%s", env_or("GORANK_CONFIG", d));
    snprintf(d, sizeof d, "%s/networks/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz", dir); snprintf(MODEL, sizeof MODEL, "%s", env_or("GORANK_MODEL", d));
    snprintf(d, sizeof d, "%s/networks/human/b18c384nbt-humanv0.bin.gz", dir); snprintf(HUMAN_MODEL, sizeof HUMAN_MODEL, "%s", env_or("GORANK_HUMAN_MODEL", d));
    snprintf(OVERRIDES, sizeof OVERRIDES, "%s", env_or("GORANK_OVERRIDES",
             "numAnalysisThreads=64,numSearchThreadsPerAnalysisThread=1,nnMaxBatchSize=64,reportAnalysisWinratesAs=BLACK,logToStderr=false"));
}
/* a Windows executable started from WSL needs Windows paths: /mnt/c/x -> C:/x */
static char *native(const char *path) {
    size_t n = strlen(KATAGO);
    bool exe = n > 4 && !plat_strcasecmp(KATAGO + n - 4, ".exe");
    if (exe && !strncmp(path, "/mnt/", 5) && isalpha((unsigned char)path[5]) && (path[6] == '/' || !path[6])) {
        char *out = xrealloc(NULL, strlen(path) + 4);
        sprintf(out, "%c:%s", toupper((unsigned char)path[5]), path[6] ? path + 6 : "/");
        return out;
    }
    return xstrdup(path);
}

/* ---- one game: its queries and the answers --------------------------------------------------------------------------- */
typedef struct {
    bool arrived;                    /* the engine answered for this turn */
    bool have; f64 score, winrate; i32 root_visits;
    char **cand; i32 *cand_visits; i32 n_cand;   /* the engine's moves, by order */
} Eval;
typedef struct {
    char *path; Game game; i32 size; char gid[32];
    i32 *turns, n_turns;             /* sampled turns */
    i32 *eturns, n_eturns;           /* engine turns: the sampled ones and the next */
    bool *is_turn;                   /* per turn index: sampled */
    i32 n_profiles;
    f64 *p_played, *p_max; bool *p_have;   /* [turn * n_profiles + k] */
    Eval *eval;                      /* per turn index 0..n_moves */
    yyjson_mut_doc *doc; yyjson_mut_val *human, *engine;   /* the raw record's parts */
    yyjson_mut_val **human_turn;     /* per turn index: the profiles' array (NULL until a profile arrives) */
    i32 expected, received;
    char *failed;
    Text full;                       /* --full: KataGo's answers, one line each, written when the game is complete */
} Job;

static char *PROFILES[PROFILES_MAX]; static i32 N_PROFILES;
static i32 VISITS = 8, SKIP = 40, SAMPLE = 30, PER_PHASE = 0, IN_FLIGHT = 8;
static bool MULTI;
/* --full FILE: every engine answer kept whole (candidates with their PV, the policy, the ownership, each of the top
   MOVES_OWNERSHIP candidates' ownership), at --visits and at each --visit-ladder level (searches of their own) */
#define LADDER_MAX 8
static bool FULL;
static i32 LADDER[LADDER_MAX], N_LADDER, MOVES_OWNERSHIP = 5;

static const char *rules_of(const char *ru) {
    char *r = strip_copy(ru);
    for (char *c = r; *c; c++) *c = (char)tolower((unsigned char)*c);
    const char *out = "japanese";
    if (!strcmp(r, "japanese") || !strcmp(r, "jp")) out = "japanese";
    else if (!strcmp(r, "korean")) out = "korean";
    else if (!strcmp(r, "chinese") || !strcmp(r, "cn")) out = "chinese";
    else if (!strcmp(r, "aga")) out = "aga";
    else if (!strcmp(r, "new zealand") || !strcmp(r, "nz")) out = "new-zealand";
    free(r);
    return out;
}
static f64 komi_of(const char *km) {
    f64 k;
    if (!parse_float(km, &k)) return 6.5;
    return (k > -150 && k < 150) ? k : 6.5;
}
static void gtp(const Move *m, i32 size, char out[8]) {
    if (m->pass) { strcpy(out, "pass"); return; }
    snprintf(out, 8, "%c%d", GTP_COLUMNS[m->x], size - m->y);
}
typedef struct { char color; i32 x, y; } Stone;
static i32 game_setup(Game *g, Stone *out, i32 cap) {   /* the root's AB / AW (passes dropped) */
    i32 n = 0;
    for (i32 c = 0; c < 2; c++) {
        Prop *p = game_prop(g, c ? "AW" : "AB");
        for (i32 i = 0; p && i < p->n && n < cap; i++) {
            bool pass; i32 x, y; sgf_point(p->vals[i], &pass, &x, &y);
            if (!pass) { out[n].color = c ? 'W' : 'B'; out[n].x = x; out[n].y = y; n++; }
        }
    }
    return n;
}
/* every move and setup stone on the board (the Python extractor stopped on one off it) */
static bool game_points_ok(Game *g, i32 size) {
    for (i32 i = 0; i < g->n_moves; i++) {
        const Move *m = &g->moves[i];
        if (!m->pass && (m->x < 0 || m->x >= size || m->y < 0 || m->y >= size)) return false;
    }
    Stone st[400]; i32 ns = game_setup(g, st, 400);
    for (i32 i = 0; i < ns; i++) if (st[i].x < 0 || st[i].x >= size || st[i].y < 0 || st[i].y >= size) return false;
    return true;
}

/* the queries of a game, as JSON lines */
static void job_base(Job *j, Text *q, bool with_moves) {
    Game *g = &j->game;
    text_fmt(q, "\"rules\":\"%s\",\"komi\":%.17g,\"boardXSize\":%d,\"boardYSize\":%d", rules_of(game_get(g, "RU")), komi_of(game_get(g, "KM")), j->size, j->size);
    char m[8];
    if (with_moves) {
        text_put(q, ",\"moves\":[");
        for (i32 i = 0; i < g->n_moves; i++) { gtp(&g->moves[i], j->size, m); text_fmt(q, "%s[\"%c\",\"%s\"]", i ? "," : "", g->moves[i].color, m); }
        text_put(q, "]");
    }
    Stone st[400]; i32 ns = game_setup(g, st, 400);
    if (ns) {
        text_put(q, ",\"initialStones\":[");
        for (i32 i = 0; i < ns; i++) { Move mv = {st[i].color, false, st[i].x, st[i].y}; gtp(&mv, j->size, m); text_fmt(q, "%s[\"%c\",\"%s\"]", i ? "," : "", st[i].color, m); }
        text_put(q, "]");
        if (g->n_moves) text_fmt(q, ",\"initialPlayer\":\"%c\"", g->moves[0].color);
    }
}
static void turns_json(Text *q, const i32 *t, i32 n) {
    text_put(q, "[");
    for (i32 i = 0; i < n; i++) text_fmt(q, "%s%d", i ? "," : "", t[i]);
    text_put(q, "]");
}
typedef struct { char *line; char id[48]; i32 answers; } Query;
static i32 job_queries(Job *j, Query *out) {
    i32 n = 0;
    if (!j->n_turns) return 0;
    if (MULTI) {
        Text q = {0};
        snprintf(out[n].id, sizeof out[n].id, "%s.m", j->gid);
        text_fmt(&q, "{\"id\":\"%s\",", out[n].id); job_base(j, &q, true);
        bool engine = j->n_eturns > 0;
        text_put(&q, ",\"analyzeTurns\":"); engine ? turns_json(&q, j->eturns, j->n_eturns) : turns_json(&q, j->turns, j->n_turns);
        text_fmt(&q, ",\"maxVisits\":%d%s,\"humanSLProfiles\":[", engine ? VISITS : 1, engine ? ",\"includeOwnership\":true" : "");
        for (i32 k = 0; k < N_PROFILES; k++) text_fmt(&q, "%s\"%s\"", k ? "," : "", PROFILES[k]);
        text_fmt(&q, "],\"humanSLProfilesTopK\":%d,\"overrideSettings\":{\"ignorePreRootHistory\":false}}\n", RAW_TOP);
        out[n].line = q.s; out[n].answers = engine ? j->n_eturns : j->n_turns; n++;
        return n;
    }
    for (i32 k = 0; k < N_PROFILES; k++) {
        Text q = {0};
        snprintf(out[n].id, sizeof out[n].id, "%s.f%d", j->gid, k);
        text_fmt(&q, "{\"id\":\"%s\",", out[n].id); job_base(j, &q, true);
        text_put(&q, ",\"analyzeTurns\":"); turns_json(&q, j->turns, j->n_turns);
        text_fmt(&q, ",\"maxVisits\":1,\"includePolicy\":true,\"overrideSettings\":{\"humanSLProfile\":\"%s\",\"ignorePreRootHistory\":false}}\n", PROFILES[k]);
        out[n].line = q.s; out[n].answers = j->n_turns; n++;
    }
    if (j->n_eturns) {
        Text q = {0};
        snprintf(out[n].id, sizeof out[n].id, "%s.e", j->gid);
        text_fmt(&q, "{\"id\":\"%s\",", out[n].id); job_base(j, &q, true);
        text_put(&q, ",\"analyzeTurns\":"); turns_json(&q, j->eturns, j->n_eturns);
        text_fmt(&q, ",\"maxVisits\":%d,\"includeOwnership\":true%s,\"overrideSettings\":{\"ignorePreRootHistory\":false}}\n", VISITS,
                 FULL ? ",\"includePolicy\":true,\"includeMovesOwnership\":true,\"includePVVisits\":true" : "");
        out[n].line = q.s; out[n].answers = j->n_eturns; n++;
    }
    for (i32 l = 0; l < N_LADDER && j->n_eturns; l++) {   /* the ladder: searches of their own, every engine turn */
        Text q = {0};
        snprintf(out[n].id, sizeof out[n].id, "%s.v%d", j->gid, LADDER[l]);
        text_fmt(&q, "{\"id\":\"%s\",", out[n].id); job_base(j, &q, true);
        text_put(&q, ",\"analyzeTurns\":"); turns_json(&q, j->eturns, j->n_eturns);
        text_fmt(&q, ",\"maxVisits\":%d,\"includeOwnership\":true,\"includePolicy\":true,\"includeMovesOwnership\":true,"
                     "\"includePVVisits\":true,\"overrideSettings\":{\"ignorePreRootHistory\":false}}\n", LADDER[l]);
        out[n].line = q.s; out[n].answers = j->n_eturns; n++;
    }
    return n;
}

static Job *job_new(const char *path, i32 serial) {
    Job *j = calloc(1, sizeof *j);
    j->path = xstrdup(path);
    if (!game_load(path, &j->game)) { j->failed = xstrdup("cannot read"); return j; }
    j->size = game_size(&j->game);
    snprintf(j->gid, sizeof j->gid, "g%d", serial);
    if (j->size != 19 || !j->game.n_moves) return j;   /* skipped: n_turns 0 */
    if (!game_points_ok(&j->game, j->size)) { j->failed = xstrdup("a move off the board"); return j; }
    i32 n = j->game.n_moves;
    j->turns = xrealloc(NULL, (size_t)(n + 1) * sizeof *j->turns);
    j->n_turns = sample_turns(&j->game, SKIP, SAMPLE, PER_PHASE, j->turns);
    j->is_turn = calloc((size_t)n + 2, sizeof *j->is_turn);
    for (i32 i = 0; i < j->n_turns; i++) j->is_turn[j->turns[i]] = true;
    if (VISITS > 0) {   /* sorted({t for i in turns for t in (i, i + 1)}) */
        bool *e = calloc((size_t)n + 2, sizeof *e);
        for (i32 i = 0; i < j->n_turns; i++) { e[j->turns[i]] = true; e[j->turns[i] + 1] = true; }
        j->eturns = xrealloc(NULL, (size_t)(n + 2) * sizeof *j->eturns);
        for (i32 t = 0; t <= n + 1; t++) if (e[t]) j->eturns[j->n_eturns++] = t;
        free(e);
    }
    j->n_profiles = N_PROFILES;
    size_t cells = (size_t)(n + 2) * (size_t)N_PROFILES;
    j->p_played = calloc(cells, sizeof *j->p_played); j->p_max = calloc(cells, sizeof *j->p_max); j->p_have = calloc(cells, sizeof *j->p_have);
    j->eval = calloc((size_t)n + 2, sizeof *j->eval);
    j->human_turn = calloc((size_t)n + 2, sizeof *j->human_turn);
    j->doc = yyjson_mut_doc_new(NULL);
    j->human = yyjson_mut_obj(j->doc); j->engine = yyjson_mut_obj(j->doc);
    j->expected = MULTI ? (j->n_eturns ? j->n_eturns : j->n_turns) : j->n_turns * N_PROFILES + j->n_eturns;
    j->expected += N_LADDER * j->n_eturns;
    return j;
}
static void job_free(Job *j) {
    if (!j) return;
    if (j->eval) for (i32 t = 0; t <= j->game.n_moves + 1; t++) { for (i32 k = 0; k < j->eval[t].n_cand; k++) free(j->eval[t].cand[k]); free(j->eval[t].cand); free(j->eval[t].cand_visits); }
    free(j->eval); free(j->human_turn); free(j->p_played); free(j->p_max); free(j->p_have);
    free(j->turns); free(j->eturns); free(j->is_turn); free(j->failed); free(j->path); free(j->full.s);
    if (j->doc) yyjson_mut_doc_free(j->doc);
    game_free(&j->game);
    free(j);
}

/* Python round(v, 6), as a double */
static f64 round6(f64 v) { char b[64]; snprintf(b, sizeof b, "%.6f", v); return strtod(b, NULL); }
static yyjson_mut_val *copy_or_null(yyjson_mut_doc *d, yyjson_val *v) { return v ? yyjson_val_mut_copy(d, v) : yyjson_mut_null(d); }
static yyjson_mut_val *human_slot(Job *j, i32 t) {
    if (!j->human_turn[t]) {
        yyjson_mut_val *arr = yyjson_mut_arr(j->doc);
        for (i32 k = 0; k < j->n_profiles; k++) yyjson_mut_arr_append(arr, yyjson_mut_null(j->doc));
        char key[16]; snprintf(key, sizeof key, "%d", t);
        yyjson_mut_obj_add(j->human, yyjson_mut_strcpy(j->doc, key), arr);
        j->human_turn[t] = arr;
    }
    return j->human_turn[t];
}
/* profile k's entries at turn t: [[index, round(p, 6)], ...] (top RAW_TOP then the played move) */
static void human_store(Job *j, i32 t, i32 k, const i32 *idx, const f64 *p, i32 n, f64 played_p, f64 max_p) {
    yyjson_mut_val *arr = yyjson_mut_arr(j->doc);
    for (i32 i = 0; i < n; i++) {
        yyjson_mut_val *e = yyjson_mut_arr(j->doc);
        yyjson_mut_arr_append(e, yyjson_mut_int(j->doc, idx[i]));
        yyjson_mut_arr_append(e, yyjson_mut_real(j->doc, round6(p[i])));
        yyjson_mut_arr_append(arr, e);
    }
    yyjson_mut_arr_replace(human_slot(j, t), (size_t)k, arr);
    size_t c = (size_t)t * (size_t)j->n_profiles + (size_t)k;
    j->p_played[c] = played_p > 0 ? played_p : 0.0; j->p_max[c] = max_p; j->p_have[c] = true;
}
/* a full human policy (the per-profile queries): top RAW_TOP by probability, ties by index, plus the played move */
static void human_from_array(Job *j, i32 t, i32 k, yyjson_val *hp) {
    i32 n = (i32)yyjson_arr_size(hp);
    f64 *v = xrealloc(NULL, (size_t)n * sizeof *v); i32 *order = xrealloc(NULL, (size_t)n * sizeof *order);
    f64 mx = -1e300;
    for (i32 i = 0; i < n; i++) { v[i] = yyjson_get_num(yyjson_arr_get(hp, (size_t)i)); order[i] = i; if (v[i] > mx) mx = v[i]; }
    /* stable selection of the top RAW_TOP (sorted(range(n), key=-hp) keeps index order on ties) */
    i32 keep = n < RAW_TOP ? n : RAW_TOP;
    for (i32 a = 0; a < keep; a++) {
        i32 best = a;
        for (i32 b = a + 1; b < n; b++) if (v[order[b]] > v[order[best]] || (v[order[b]] == v[order[best]] && order[b] < order[best])) best = b;
        i32 tmp = order[a]; order[a] = order[best]; order[best] = tmp;
    }
    const Move *m = &j->game.moves[t];
    i32 played = m->y * j->size + m->x, cnt = keep;
    i32 idx[RAW_TOP + 1]; f64 p[RAW_TOP + 1];
    bool have = false;
    for (i32 i = 0; i < keep; i++) { idx[i] = order[i]; p[i] = v[order[i]]; if (order[i] == played) have = true; }
    if (!have && played < n) { idx[cnt] = played; p[cnt] = v[played]; cnt++; }
    human_store(j, t, k, idx, p, cnt, played < n ? v[played] : 0.0, mx);
    free(v); free(order);
}
/* the fork's humanPolicies[profile]: already [[index, p], ...] top K plus the played move */
static bool human_from_pairs(Job *j, i32 t, i32 k, yyjson_val *pairs) {
    i32 n = (i32)yyjson_arr_size(pairs);
    if (n <= 0) return false;
    const Move *m = &j->game.moves[t];
    i32 played = m->y * j->size + m->x, cnt = 0;
    i32 idx[RAW_TOP + 2]; f64 p[RAW_TOP + 2], played_p = 0, mx = -1e300;
    yyjson_val *e; size_t i, max;
    yyjson_arr_foreach(pairs, i, max, e) {
        i32 ix = (i32)yyjson_get_num(yyjson_arr_get(e, 0)); f64 pv = yyjson_get_num(yyjson_arr_get(e, 1));
        if (pv > mx) mx = pv;
        if (ix == played) played_p = pv;
        if (cnt < RAW_TOP + 2) { idx[cnt] = ix; p[cnt] = pv; cnt++; }
    }
    human_store(j, t, k, idx, p, cnt, played_p, mx);
    return true;
}
static void engine_store(Job *j, i32 t, yyjson_val *r) {
    yyjson_mut_doc *d = j->doc;
    yyjson_val *root = yyjson_obj_get(r, "rootInfo"), *infos = yyjson_obj_get(r, "moveInfos"), *own = yyjson_obj_get(r, "ownership");
    /* moveInfos sorted by "order" */
    i32 n = (i32)yyjson_arr_size(infos);
    yyjson_val **mv = xrealloc(NULL, (size_t)(n > 0 ? n : 1) * sizeof *mv);
    for (i32 i = 0; i < n; i++) mv[i] = yyjson_arr_get(infos, (size_t)i);
    for (i32 a = 1; a < n; a++) {   /* stable insertion sort by order */
        yyjson_val *x = mv[a]; f64 ox = yyjson_get_num(yyjson_obj_get(x, "order")); i32 b = a - 1;
        while (b >= 0 && yyjson_get_num(yyjson_obj_get(mv[b], "order")) > ox) { mv[b + 1] = mv[b]; b--; }
        mv[b + 1] = x;
    }
    Eval *ev = &j->eval[t];
    for (i32 k = 0; k < ev->n_cand; k++) free(ev->cand[k]);
    free(ev->cand); free(ev->cand_visits);
    ev->arrived = true;
    yyjson_val *sl = yyjson_obj_get(root, "scoreLead"), *wr = yyjson_obj_get(root, "winrate");
    ev->have = sl && wr && yyjson_is_num(sl) && yyjson_is_num(wr);
    ev->score = yyjson_get_num(sl); ev->winrate = yyjson_get_num(wr);
    ev->root_visits = (i32)yyjson_get_num(yyjson_obj_get(root, "visits"));
    ev->cand = xrealloc(NULL, (size_t)(n > 0 ? n : 1) * sizeof *ev->cand); ev->cand_visits = xrealloc(NULL, (size_t)(n > 0 ? n : 1) * sizeof *ev->cand_visits);
    for (i32 i = 0; i < n; i++) {
        const char *s = yyjson_get_str(yyjson_obj_get(mv[i], "move"));
        ev->cand[i] = xstrdup(s ? s : ""); ev->cand_visits[i] = (i32)yyjson_get_num(yyjson_obj_get(mv[i], "visits"));
    }
    ev->n_cand = n;
    yyjson_mut_val *e = yyjson_mut_obj(d);
    if (own && yyjson_is_arr(own) && yyjson_arr_size(own)) {
        yyjson_mut_val *o = yyjson_mut_arr(d); yyjson_val *v; size_t i, max;
        yyjson_arr_foreach(own, i, max, v) yyjson_mut_arr_append(o, yyjson_mut_int(d, (int64_t)nearbyint(yyjson_get_num(v) * 100)));
        yyjson_mut_obj_add_val(d, e, "ownership", o);
    } else yyjson_mut_obj_add_val(d, e, "ownership", yyjson_mut_null(d));
    static const char *ROOT_KEYS[] = {"scoreLead", "winrate", "visits", "scoreStdev", "utility"};
    static const char *MOVE_KEYS[] = {"move", "order", "visits", "winrate", "scoreLead", "scoreStdev", "prior", "lcb", "utility"};
    yyjson_mut_val *ro = yyjson_mut_obj(d);
    for (i32 k = 0; k < 5; k++) yyjson_mut_obj_add_val(d, ro, ROOT_KEYS[k], copy_or_null(d, yyjson_obj_get(root, ROOT_KEYS[k])));
    yyjson_mut_obj_add_val(d, e, "root", ro);
    yyjson_mut_val *ms = yyjson_mut_arr(d);
    for (i32 i = 0; i < n; i++) {
        yyjson_mut_val *mo = yyjson_mut_obj(d);
        for (i32 k = 0; k < 9; k++) yyjson_mut_obj_add_val(d, mo, MOVE_KEYS[k], copy_or_null(d, yyjson_obj_get(mv[i], MOVE_KEYS[k])));
        yyjson_mut_arr_append(ms, mo);
    }
    yyjson_mut_obj_add_val(d, e, "moves", ms);
    char key[16]; snprintf(key, sizeof key, "%d", t);
    yyjson_mut_obj_put(j->engine, yyjson_mut_strcpy(d, key), e);
    free(mv);
}
/* --full: one answer whole, as {"file":F,"visits":V,"turn":T,"answer":{...}}: every field KataGo sent, every number
   the same double (yyjson writes the shortest text that reads back as the same value); only a candidate's own
   ownership is kept for just the top MOVES_OWNERSHIP by order */
static void full_store(Job *j, i32 visits, i32 t, yyjson_val *r) {
    yyjson_mut_doc *d = yyjson_mut_doc_new(NULL);
    yyjson_mut_val *a = yyjson_mut_obj(d);
    yyjson_val *k, *v; size_t i, max;
    yyjson_obj_foreach(r, i, max, k, v) {
        const char *key = yyjson_get_str(k);
        if (!strcmp(key, "id") || !strcmp(key, "isDuringSearch") || !strcmp(key, "turnNumber")) continue;
        if (!strcmp(key, "moveInfos") && yyjson_is_arr(v)) {
            yyjson_mut_val *ms = yyjson_mut_arr(d); yyjson_val *m; size_t mi, mm;
            yyjson_arr_foreach(v, mi, mm, m) {
                yyjson_mut_val *mo = yyjson_mut_obj(d);
                bool keep_own = yyjson_get_num(yyjson_obj_get(m, "order")) < MOVES_OWNERSHIP;
                yyjson_val *mk, *mv; size_t ki, km;
                yyjson_obj_foreach(m, ki, km, mk, mv) {
                    const char *name = yyjson_get_str(mk);
                    if (!strcmp(name, "ownership") && !keep_own) continue;
                    yyjson_mut_obj_add_val(d, mo, name, yyjson_val_mut_copy(d, mv));
                }
                yyjson_mut_arr_append(ms, mo);
            }
            yyjson_mut_obj_add_val(d, a, key, ms);
            continue;
        }
        yyjson_mut_obj_add_val(d, a, key, yyjson_val_mut_copy(d, v));
    }
    yyjson_mut_val *o = yyjson_mut_obj(d);
    const char *slash = strrchr(j->path, '/');
    yyjson_mut_obj_add_strcpy(d, o, "file", slash ? slash + 1 : j->path);
    yyjson_mut_obj_add_int(d, o, "visits", visits);
    yyjson_mut_obj_add_int(d, o, "turn", t);
    yyjson_mut_obj_add_val(d, o, "answer", a);
    yyjson_mut_doc_set_root(d, o);
    size_t len; char *s = yyjson_mut_write(d, YYJSON_WRITE_ALLOW_INF_AND_NAN, &len);
    if (s) { text_add(&j->full, s, len); text_add(&j->full, "\n", 1); free(s); }
    yyjson_mut_doc_free(d);
}

/* one answer (with --multi the engine and every profile come in one) */
static void job_apply(Job *j, const char *tag, yyjson_val *r) {
    if (j->failed) return;
    yyjson_val *err = yyjson_obj_get(r, "error");
    if (err) { const char *s = yyjson_get_str(err); j->failed = xstrdup(s ? s : "KataGo error"); return; }
    if (yyjson_get_bool(yyjson_obj_get(r, "isDuringSearch"))) return;
    i32 t = (i32)yyjson_get_num(yyjson_obj_get(r, "turnNumber"));
    if (t < 0 || t > j->game.n_moves) { j->received++; return; }
    if (FULL && (!strcmp(tag, "e") || !strcmp(tag, "m")) && VISITS > 0) full_store(j, VISITS, t, r);
    if (tag[0] == 'v') { full_store(j, atoi(tag + 1), t, r); j->received++; return; }
    if (!strcmp(tag, "e") || !strcmp(tag, "m")) {
        if (VISITS > 0) engine_store(j, t, r);
        if (!strcmp(tag, "m") && t < j->game.n_moves && j->is_turn[t]) {
            yyjson_val *hp = yyjson_obj_get(r, "humanPolicies");
            if (!hp) { j->failed = xstrdup("no humanPolicies (--multi needs the GoRanks KataGo fork and -human-model)"); return; }
            for (i32 k = 0; k < j->n_profiles; k++)
                if (!human_from_pairs(j, t, k, yyjson_obj_get(hp, PROFILES[k]))) { j->failed = xstrdup("humanPolicies without a profile"); return; }
        }
    } else if (tag[0] == 'f') {
        i32 k = atoi(tag + 1);
        yyjson_val *hp = yyjson_obj_get(r, "humanPolicy");
        if (!hp || !yyjson_arr_size(hp)) { j->failed = xstrdup("no humanPolicy (is -human-model loaded?)"); return; }
        if (k >= 0 && k < j->n_profiles && t < j->game.n_moves) human_from_array(j, t, k, hp);
    }
    j->received++;
}

/* ---- outputs ------------------------------------------------------------------------------------------------------ */
static void csv_field(FILE *f, const char *s) {
    if (strpbrk(s, ",\"\n\r")) {
        fputc('"', f);
        for (; *s; s++) { if (*s == '"') fputc('"', f); fputc(*s, f); }
        fputc('"', f);
    } else fputs(s, f);
}
static const char *base_name(const char *p) { const char *s = strrchr(p, '/'); return s ? s + 1 : p; }
static bool handicap_flag(Game *g) {   /* int(float(HA or 0)) >= 1 */
    const char *s = game_get(g, "HA");
    if (!*s) return false;
    f64 v;
    if (!parse_float(s, &v) || !isfinite(v)) return false;
    return trunc(v) >= 1;
}
static i32 job_rows(Job *j, FILE *out) {
    Game *g = &j->game;
    for (i32 r = 0; r < j->n_turns; r++) {
        i32 i = j->turns[r];
        const Move *m = &g->moves[i];
        bool black = m->color == 'B';
        csv_field(out, base_name(j->path)); fputc(',', out);
        char *me = xstrdup(game_get(g, black ? "PB" : "PW")); csv_field(out, me); fputc(',', out); free(me);
        char *dec = xstrdup(game_get(g, black ? "BR" : "WR")); csv_field(out, dec); fputc(',', out); free(dec);
        char *opp = xstrdup(game_get(g, black ? "WR" : "BR")); csv_field(out, opp); fputc(',', out); free(opp);
        /* DT[:10]: the first 10 characters (UTF-8 code points) */
        const char *dt = game_get(g, "DT"); i32 chars = 0; size_t b = 0;
        while (dt[b] && chars < 10) { b++; while (dt[b] && ((unsigned char)dt[b] & 0xC0) == 0x80) b++; chars++; }
        char *dts = xrealloc(NULL, b + 1); memcpy(dts, dt, b); dts[b] = 0; csv_field(out, dts); free(dts);
        fprintf(out, ",%s,%d,%c", handicap_flag(g) ? "1" : "0", i + 1, m->color);
        Eval *before = &j->eval[i], *after = &j->eval[i + 1];
        f64 sign = black ? 1.0 : -1.0;
        if (before->have) fprintf(out, ",%.2f,%.4f", sign * before->score, black ? before->winrate : 1 - before->winrate);
        else fputs(",,", out);
        if (before->have && after->have) fprintf(out, ",%.2f,%.4f", sign * (before->score - after->score), sign * (before->winrate - after->winrate));
        else fputs(",,", out);
        i32 top = -1; char share[32] = "";
        if (before->arrived) {
            char played[8]; gtp(m, j->size, played);
            for (i32 c = 0; c < before->n_cand; c++)
                if (!strcmp(before->cand[c], played)) {
                    top = c;
                    if (before->root_visits) snprintf(share, sizeof share, "%.4f", (f64)before->cand_visits[c] / before->root_visits);
                    break;
                }
        }
        fprintf(out, ",%d,%s", top, share);
        for (i32 k = 0; k < j->n_profiles; k++) { size_t c = (size_t)i * j->n_profiles + k; fprintf(out, ",%.5g", j->p_have[c] ? j->p_played[c] : 0.0); }
        for (i32 k = 0; k < j->n_profiles; k++) { size_t c = (size_t)i * j->n_profiles + k; fprintf(out, ",%.5g", j->p_have[c] ? j->p_max[c] : 0.0); }
        fputc('\n', out);
    }
    return j->n_turns;
}
/* the raw record: one JSON line */
static char *job_raw(Job *j, size_t *len) {
    yyjson_mut_doc *d = j->doc; Game *g = &j->game;
    yyjson_mut_val *o = yyjson_mut_obj(d);
    yyjson_mut_obj_add_strcpy(d, o, "file", base_name(j->path));
    {   /* the SGF's path as given, with the home folder written ~ (no tool reads it; records are shared) */
        const char *home = getenv("HOME");
        size_t h = home ? strlen(home) : 0;
        if (h > 1 && strncmp(j->path, home, h) == 0 && j->path[h] == '/') {
            char *p = malloc(strlen(j->path) - h + 2);
            if (!p) { fputs("out of memory\n", stderr); exit(1); }
            p[0] = '~';
            strcpy(p + 1, j->path + h);
            yyjson_mut_obj_add_strcpy(d, o, "path", p);
            free(p);
        } else yyjson_mut_obj_add_strcpy(d, o, "path", j->path);
    }
    yyjson_mut_obj_add_int(d, o, "size", j->size);
    yyjson_mut_val *root = yyjson_mut_obj(d);
    static const char *KEYS[] = {"PB", "PW", "BR", "WR", "DT", "HA", "KM", "RU", "RE"};
    for (i32 k = 0; k < 9; k++) yyjson_mut_obj_add_strcpy(d, root, KEYS[k], game_get(g, KEYS[k]));
    yyjson_mut_obj_add_val(d, o, "root", root);
    char m[8];
    yyjson_mut_val *moves = yyjson_mut_arr(d);
    for (i32 i = 0; i < g->n_moves; i++) {
        yyjson_mut_val *e = yyjson_mut_arr(d); char c[2] = {g->moves[i].color, 0};
        gtp(&g->moves[i], j->size, m);
        yyjson_mut_arr_append(e, yyjson_mut_strcpy(d, c)); yyjson_mut_arr_append(e, yyjson_mut_strcpy(d, m));
        yyjson_mut_arr_append(moves, e);
    }
    yyjson_mut_obj_add_val(d, o, "moves", moves);
    yyjson_mut_val *setup = yyjson_mut_arr(d);
    Stone st[400]; i32 ns = game_setup(g, st, 400);
    for (i32 i = 0; i < ns; i++) {
        yyjson_mut_val *e = yyjson_mut_arr(d); char c[2] = {st[i].color, 0}; Move mv = {st[i].color, false, st[i].x, st[i].y};
        gtp(&mv, j->size, m);
        yyjson_mut_arr_append(e, yyjson_mut_strcpy(d, c)); yyjson_mut_arr_append(e, yyjson_mut_strcpy(d, m));
        yyjson_mut_arr_append(setup, e);
    }
    yyjson_mut_obj_add_val(d, o, "setup", setup);
    yyjson_mut_val *prof = yyjson_mut_arr(d);
    for (i32 k = 0; k < j->n_profiles; k++) yyjson_mut_arr_append(prof, yyjson_mut_strcpy(d, PROFILES[k]));
    yyjson_mut_obj_add_val(d, o, "profiles", prof);
    yyjson_mut_obj_add_int(d, o, "visits", VISITS);
    yyjson_mut_val *turns = yyjson_mut_arr(d);
    for (i32 i = 0; i < j->n_turns; i++) yyjson_mut_arr_append(turns, yyjson_mut_int(d, j->turns[i]));
    yyjson_mut_obj_add_val(d, o, "turns", turns);
    yyjson_mut_obj_add_val(d, o, "human", j->human);
    yyjson_mut_obj_add_val(d, o, "engine", j->engine);
    yyjson_mut_obj_add_val(d, o, "candidates", yyjson_mut_obj(d));
    yyjson_mut_doc_set_root(d, o);
    return yyjson_mut_write(d, YYJSON_WRITE_ALLOW_INF_AND_NAN, len);
}

/* ---- KataGo ------------------------------------------------------------------------------------------------------- */
typedef PlatProc Proc;   /* KataGo: stdin / stdout piped (platform.h) */
static bool katago_start(Proc **p, const char *log_path, long *mark) {
    char *cfg = native(CONFIG), *model = native(MODEL), *human = native(HUMAN_MODEL);
    char *argv[] = {KATAGO, "analysis", "-config", cfg, "-model", model, "-human-model", human, "-override-config", OVERRIDES, NULL};
    struct stat st;
    *mark = stat(log_path, &st) == 0 ? (long)st.st_size : 0;
    *p = plat_proc_start(argv, log_path);
    free(cfg); free(model); free(human);
    return *p != NULL;
}
static bool log_has(const char *path, long mark, const char *what) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, mark, SEEK_SET);
    Text t = {0}; char buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) text_add(&t, buf, n);
    fclose(f);
    bool has = t.s && strstr(t.s, what);
    free(t.s);
    return has;
}
static bool proc_alive(Proc *p) { return plat_proc_alive(p); }
static void katago_stop(Proc *p) { plat_proc_end(p, 120000); }   /* EOF, 2 minutes to finish, then killed */

/* ---- a session: one KataGo over the games ---------------------------------------------------- */
typedef struct { i64 finished, rows, skipped, failed, serial, total; f64 started; FILE *out; gzFile raw_gz; FILE *raw; const char *full_dir; } Stats;

/* --full DIR: DIR/<game>.jsonl.gz, the raw record line then every answer line; written as .part and renamed, so a
   file that exists is complete */
static void full_write(const char *dir, Job *j, const char *raw, size_t len) {
    const char *slash = strrchr(j->path, '/');
    char path[4096], part[4200];
    snprintf(path, sizeof path, "%s/%s.jsonl.gz", dir, slash ? slash + 1 : j->path);
    snprintf(part, sizeof part, "%s.part", path);
    gzFile g = gzopen(part, "wb6");
    if (!g) { fprintf(stderr, "analyse: cannot write %s\n", part); return; }
    bool ok = gzwrite(g, raw, (unsigned)len) == (int)len && gzwrite(g, "\n", 1) == 1;
    for (size_t at = 0; ok && at < j->full.n;) {   /* gzwrite takes an unsigned length: in pieces */
        size_t n = j->full.n - at > (1u << 30) ? (1u << 30) : j->full.n - at;
        ok = gzwrite(g, j->full.s + at, (unsigned)n) == (int)n;
        at += n;
    }
    if (gzclose(g) != Z_OK || !ok || plat_rename(part, path) != 0) fprintf(stderr, "analyse: cannot write %s\n", path);
}
typedef struct { char **v; i32 n; } List;
static void list_add(List *l, const char *s) { l->v = xrealloc(l->v, (size_t)(l->n + 1) * sizeof *l->v); l->v[l->n++] = xstrdup(s); }

/* returns true when KataGo died; then inflight / rest list the games to retry */
static bool session(List *paths, i32 in_flight, Stats *stats, const char *log_path, List *inflight, List *rest) {
    Proc *p; long mark;
    if (!katago_start(&p, log_path, &mark)) { for (i32 i = 0; i < paths->n; i++) list_add(rest, paths->v[i]); return true; }
    f64 deadline = now() + 600;
    while (!log_has(log_path, mark, "ready to begin handling requests")) {
        if (!proc_alive(p) || now() > deadline) {
            fprintf(stderr, "KataGo did not start (see %s)\n", log_path);
            plat_proc_kill(p);
            for (i32 i = 0; i < paths->n; i++) list_add(rest, paths->v[i]);
            return true;
        }
        plat_sleep_ms(500);
    }
    Job **jobs = calloc((size_t)in_flight + 1, sizeof *jobs); i32 n_jobs = 0, next = 0;
    Query *pending = NULL; i32 n_pending = 0, cap_pending = 0;   /* queries not yet sent (FIFO) */
    i32 pending_head = 0;
    typedef struct { char id[48]; i32 left; } Out;
    Out *outq = NULL; i32 n_outq = 0;
    Text wbuf = {0}; size_t wpos = 0;   /* the bytes being written to KataGo */
    Text rbuf = {0};
    bool alive = true; f64 last = now(), heard = now();
    while (alive && (next < paths->n || n_jobs)) {
        while (n_jobs < in_flight && next < paths->n) {
            const char *path = paths->v[next++];
            Job *j = job_new(path, (i32)++stats->serial);
            if (j->failed) { stats->failed++; fprintf(stderr, "%s: %s\n", path, j->failed); job_free(j); continue; }
            if (j->size != 19 || !j->game.n_moves || j->expected == 0) { stats->skipped++; job_free(j); continue; }
            Query qs[PROFILES_MAX + 2 + LADDER_MAX]; i32 nq = job_queries(j, qs);
            for (i32 q = 0; q < nq; q++) {
                if (n_pending == cap_pending) { cap_pending = cap_pending ? cap_pending * 2 : 256; pending = xrealloc(pending, (size_t)cap_pending * sizeof *pending); }
                pending[n_pending++] = qs[q];
            }
            jobs[n_jobs++] = j;
        }
        /* send while the window has room */
        while (wpos >= wbuf.n && pending_head < n_pending && n_outq < MAX_OUTSTANDING) {
            Query *q = &pending[pending_head++];
            char gid[32]; snprintf(gid, sizeof gid, "%.*s", (int)(strrchr(q->id, '.') - q->id), q->id);
            bool live = false;
            for (i32 k = 0; k < n_jobs; k++) if (!strcmp(jobs[k]->gid, gid)) live = true;
            if (!live) { free(q->line); continue; }
            outq = xrealloc(outq, (size_t)(n_outq + 1) * sizeof *outq);
            snprintf(outq[n_outq].id, sizeof outq[n_outq].id, "%s", q->id); outq[n_outq].left = q->answers; n_outq++;
            wbuf.n = 0; wpos = 0; text_put(&wbuf, q->line); free(q->line);
        }
        if (pending_head == n_pending) { n_pending = pending_head = 0; }
        bool want_write = wpos < wbuf.n;
        i32 ready = plat_proc_wait(p, want_write, 1000);
        if (ready < 0) { alive = false; break; }
        if (want_write && (ready & PLAT_WRITABLE)) {
            long w = plat_proc_write(p, wbuf.s + wpos, wbuf.n - wpos);
            if (w > 0) wpos += (size_t)w;
            else if (w < 0) { alive = false; break; }
        }
        if (ready & PLAT_READABLE) {
            static char buf[1 << 16];
            long r = plat_proc_read(p, buf, sizeof buf);
            if (r <= 0) { alive = false; break; }
            heard = now();
            text_add(&rbuf, buf, (size_t)r);
            size_t start = 0;
            for (;;) {
                char *nl = memchr(rbuf.s + start, '\n', rbuf.n - start);
                if (!nl) break;
                size_t ln = (size_t)(nl - (rbuf.s + start));
                char *line = rbuf.s + start;
                start += ln + 1;
                while (ln && (line[ln - 1] == '\r' || line[ln - 1] == ' ')) ln--;
                while (ln && *line == ' ') { line++; ln--; }
                if (!ln || *line != '{') continue;
                yyjson_doc *doc = yyjson_read(line, ln, YYJSON_READ_ALLOW_INF_AND_NAN);
                if (!doc) continue;
                yyjson_val *r0 = yyjson_doc_get_root(doc);
                const char *qid = yyjson_get_str(yyjson_obj_get(r0, "id"));
                bool during = yyjson_get_bool(yyjson_obj_get(r0, "isDuringSearch"));
                bool error = yyjson_obj_get(r0, "error") != NULL;
                if (!qid) {
                    if (error) fprintf(stderr, "KataGo: %s\n", yyjson_get_str(yyjson_obj_get(r0, "error")));
                    yyjson_doc_free(doc); continue;
                }
                for (i32 k = 0; k < n_outq; k++)
                    if (!strcmp(outq[k].id, qid) && !during) {
                        if (--outq[k].left <= 0 || error) { outq[k] = outq[--n_outq]; }
                        break;
                    }
                const char *dot = strrchr(qid, '.');
                Job *j = NULL; i32 at = -1;
                if (dot) for (i32 k = 0; k < n_jobs; k++) if ((size_t)(dot - qid) == strlen(jobs[k]->gid) && !strncmp(jobs[k]->gid, qid, (size_t)(dot - qid))) { j = jobs[k]; at = k; }
                if (j) {
                    job_apply(j, dot + 1, r0);
                    if (j->failed || j->received >= j->expected) {
                        for (i32 k = 0; k < n_outq; k++)   /* drop the game's open queries */
                            if (!strncmp(outq[k].id, j->gid, strlen(j->gid)) && outq[k].id[strlen(j->gid)] == '.') { outq[k] = outq[--n_outq]; k--; }
                        stats->finished++;
                        if (j->failed) { stats->failed++; fprintf(stderr, "%s: %s\n", j->path, j->failed); }
                        else {
                            stats->rows += job_rows(j, stats->out); fflush(stats->out);
                            if (stats->raw || stats->raw_gz || stats->full_dir) {
                                size_t len; char *json = job_raw(j, &len);
                                if (json) {
                                    if (stats->raw_gz) { gzwrite(stats->raw_gz, json, (unsigned)len); gzwrite(stats->raw_gz, "\n", 1); gzflush(stats->raw_gz, Z_SYNC_FLUSH); }
                                    else if (stats->raw) { fwrite(json, 1, len, stats->raw); fputc('\n', stats->raw); fflush(stats->raw); }
                                    if (stats->full_dir) full_write(stats->full_dir, j, json, len);
                                    free(json);
                                }
                            }
                        }
                        jobs[at] = jobs[--n_jobs];
                        job_free(j);
                    }
                }
                yyjson_doc_free(doc);
            }
            memmove(rbuf.s, rbuf.s + start, rbuf.n - start); rbuf.n -= start;
        }
        if (!proc_alive(p)) { alive = false; break; }
        if (now() - heard > 600 && (n_outq || wpos < wbuf.n)) { fprintf(stderr, "KataGo silent for 10 minutes; restarting it\n"); alive = false; break; }
        if (now() - last > 30) {
            f64 el = now() - stats->started;
            printf("  %lld / %lld games, %lld moves, %.1f games/min\n", (long long)stats->finished, (long long)stats->total, (long long)stats->rows, stats->finished / el * 60);
            fflush(stdout);
            last = now();
        }
    }
    for (i32 k = pending_head; k < n_pending; k++) free(pending[k].line);
    free(pending); free(outq); free(wbuf.s); free(rbuf.s);
    if (alive) { katago_stop(p); for (i32 k = 0; k < n_jobs; k++) job_free(jobs[k]); free(jobs); return false; }
    plat_proc_kill(p);
    for (i32 k = 0; k < n_jobs; k++) { list_add(inflight, jobs[k]->path); job_free(jobs[k]); }
    for (i32 i = next; i < paths->n; i++) list_add(rest, paths->v[i]);
    free(jobs);
    return true;
}

/* ---- inputs ----------------------------------------------------------------------------------- */
static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static bool ends_sgf(const char *s) { size_t n = strlen(s); return n >= 4 && !plat_strcasecmp(s + n - 4, ".sgf"); }
static void collect_dir(const char *dir, List *out) {   /* os.walk: this folder's files sorted, then its subfolders */
    DIR *d = opendir(dir);
    if (!d) return;
    List files = {0}, dirs = {0};
    struct dirent *e;
    while ((e = readdir(d))) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char path[4096]; snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        struct stat st;
        if (stat(path, &st)) continue;
        if (S_ISDIR(st.st_mode)) list_add(&dirs, path);
        else if (ends_sgf(e->d_name)) list_add(&files, e->d_name);
    }
    closedir(d);
    qsort(files.v, (size_t)files.n, sizeof *files.v, cmp_str);
    for (i32 i = 0; i < files.n; i++) { char path[4096]; snprintf(path, sizeof path, "%s/%s", dir, files.v[i]); list_add(out, path); free(files.v[i]); }
    for (i32 i = 0; i < dirs.n; i++) { collect_dir(dirs.v[i], out); free(dirs.v[i]); }
    free(files.v); free(dirs.v);
}
static void collect(const char *a, List *out) {
    struct stat st;
    if (a[0] == '@') {
        FILE *f = fopen(a + 1, "r"); char line[4096];
        while (f && fgets(line, sizeof line, f)) { char *s = strip_copy(line); if (*s) list_add(out, s); free(s); }
        if (f) fclose(f);
    } else if (!stat(a, &st) && S_ISDIR(st.st_mode)) collect_dir(a, out);
    else if (ends_sgf(a)) list_add(out, a);
}

static const char *take(int *argc, char **argv, const char *key, const char *def) {
    for (int i = 1; i + 1 < *argc; i++)
        if (!strcmp(argv[i], key)) { const char *v = argv[i + 1]; memmove(argv + i, argv + i + 2, (size_t)(*argc - i - 1) * sizeof *argv); *argc -= 2; return v; }
    return def;
}
static bool take_flag(int *argc, char **argv, const char *key) {
    for (int i = 1; i < *argc; i++)
        if (!strcmp(argv[i], key)) { memmove(argv + i, argv + i + 1, (size_t)(*argc - i) * sizeof *argv); (*argc)--; return true; }
    return false;
}

int main(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[1], "--decode")) {   /* an SGF as analyse reads it, written as UTF-8 */
        FILE *f = fopen(argv[2], "rb");
        if (!f) { fprintf(stderr, "analyse: cannot read %s\n", argv[2]); return 1; }
        Text t = {0}; char buf[65536]; size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) text_add(&t, buf, n);
        fclose(f);
        char *s = decode_sgf((const unsigned char *)(t.s ? t.s : ""), t.n);
        FILE *o = fopen(argv[3], "wb");
        if (!o || fputs(s, o) < 0 || fclose(o) != 0) { fprintf(stderr, "analyse: cannot write %s\n", argv[3]); return 1; }
        free(s); free(t.s);
        return 0;
    }
    settings_load();
    const char *profiles = take(&argc, argv, "--profiles", "");
    VISITS = atoi(take(&argc, argv, "--visits", "8")); SKIP = atoi(take(&argc, argv, "--skip", "40"));
    SAMPLE = atoi(take(&argc, argv, "--sample", "30")); IN_FLIGHT = atoi(take(&argc, argv, "--in-flight", "8"));
    PER_PHASE = atoi(take(&argc, argv, "--per-phase", "0"));
    const char *raw_path = take(&argc, argv, "--raw", "");
    MULTI = take_flag(&argc, argv, "--multi");
    const char *full_path = take(&argc, argv, "--full", "");
    const char *ladder = take(&argc, argv, "--visit-ladder", "");
    MOVES_OWNERSHIP = atoi(take(&argc, argv, "--moves-ownership", "5"));
    FULL = *full_path != 0;
    if (*ladder) {
        if (!FULL) { fprintf(stderr, "analyse: --visit-ladder needs --full\n"); return 2; }
        char *s = xstrdup(ladder);
        for (char *tok = strtok(s, ","); tok && N_LADDER < LADDER_MAX; tok = strtok(NULL, ",")) { i32 v = atoi(tok); if (v > 0 && v != VISITS)   /* --visits' own search is kept whole too */ LADDER[N_LADDER++] = v; }
        free(s);
    }
    if (atoi(take(&argc, argv, "--candidates", "0")) != 0 || *take(&argc, argv, "--ladder", "")) {
        fprintf(stderr, "analyse: --candidates and --ladder are not supported\n"); return 2;
    }
    take(&argc, argv, "--cand-visits", "4");
    if (argc < 3) {
        fprintf(stderr, "analyse OUT.csv SGF_DIR|FILE|@LIST... [--profiles a,b] [--visits 8] [--skip 40] [--sample 30] [--per-phase N]"
                        " [--in-flight 8] [--raw RAW.jsonl[.gz]] [--multi]\n");
        return 2;
    }
    if (IN_FLIGHT < 1) IN_FLIGHT = 1;
    if (*profiles) {
        char *s = xstrdup(profiles);
        for (char *tok = strtok(s, ","); tok && N_PROFILES < PROFILES_MAX; tok = strtok(NULL, ",")) { char *p = strip_copy(tok); if (*p) PROFILES[N_PROFILES++] = p; else free(p); }
        free(s);
    }
    if (!N_PROFILES) {
        char b[16];
        for (i32 k = 20; k >= 1; k--) { snprintf(b, sizeof b, "rank_%dk", k); PROFILES[N_PROFILES++] = xstrdup(b); }
        for (i32 d = 1; d <= 9; d++) { snprintf(b, sizeof b, "rank_%dd", d); PROFILES[N_PROFILES++] = xstrdup(b); }
    }
    const char *out_path = argv[1];
    List paths = {0};
    for (int i = 2; i < argc; i++) collect(argv[i], &paths);
    char log_path[4096]; snprintf(log_path, sizeof log_path, "%s.katago.log", out_path);
    FILE *lf = fopen(log_path, "w"); if (lf) fclose(lf);
    printf("%d files, %d profiles, %d visits, ", paths.n, N_PROFILES, VISITS);
    if (PER_PHASE) printf("%d per player per phase (1-60, 61-150, 151-); ", PER_PHASE);
    else if (SAMPLE) printf("skip %d, sample %d; ", SKIP, SAMPLE);
    else printf("skip %d, sample all; ", SKIP);
    printf("KataGo: %s%s\n", KATAGO, MULTI ? " (one query per game)" : "");
    fflush(stdout);
    Stats stats = {0};
    stats.total = paths.n; stats.started = now();
    stats.out = fopen(out_path, "w");
    if (!stats.out) { fprintf(stderr, "analyse: cannot write %s\n", out_path); return 1; }
    fputs("file,player,declared,opponent,date,handicap,move,color,score_before,winrate_before,score_loss,winrate_loss,top_index,top_share", stats.out);
    for (i32 k = 0; k < N_PROFILES; k++) fprintf(stats.out, ",p_%s", PROFILES[k]);
    for (i32 k = 0; k < N_PROFILES; k++) fprintf(stats.out, ",pmax_%s", PROFILES[k]);
    fputc('\n', stats.out);
    if (*raw_path) {
        size_t n = strlen(raw_path);
        if (n > 3 && !strcmp(raw_path + n - 3, ".gz")) stats.raw_gz = gzopen(raw_path, "ab");
        else stats.raw = fopen(raw_path, "a");
        if (!stats.raw_gz && !stats.raw) { fprintf(stderr, "analyse: cannot write %s\n", raw_path); return 1; }
    }
    if (FULL) {
        struct stat st;
        if (stat(full_path, &st) || !S_ISDIR(st.st_mode)) { fprintf(stderr, "analyse: --full %s is not a folder\n", full_path); return 1; }
        stats.full_dir = full_path;
    }
    List todo = paths, suspects = {0}, quarantined = {0};
    i32 restarts = 0;
    while (todo.n) {
        List inflight = {0}, rest = {0};
        if (!session(&todo, IN_FLIGHT, &stats, log_path, &inflight, &rest)) break;
        restarts++;
        fprintf(stderr, "KataGo died (%d); %d games in flight become suspects, %d left\n", restarts, inflight.n, rest.n);
        for (i32 i = 0; i < inflight.n; i++) list_add(&suspects, inflight.v[i]);
        todo = rest;
        if (restarts > 20) { fprintf(stderr, "too many restarts; giving up\n"); for (i32 i = 0; i < todo.n; i++) list_add(&quarantined, todo.v[i]); break; }
    }
    for (i32 i = 0; i < suspects.n; i++) {
        List one = {0}, inflight = {0}, rest = {0};
        list_add(&one, suspects.v[i]);
        if (session(&one, 1, &stats, log_path, &inflight, &rest)) {
            list_add(&quarantined, suspects.v[i]);
            fprintf(stderr, "quarantined (kills KataGo on its own): %s\n", suspects.v[i]);
        }
    }
    if (quarantined.n) {
        char q[4096]; snprintf(q, sizeof q, "%s.quarantine.txt", out_path);
        FILE *f = fopen(q, "w");
        for (i32 i = 0; f && i < quarantined.n; i++) fprintf(f, "%s\n", quarantined.v[i]);
        if (f) fclose(f);
    }
    fclose(stats.out);
    if (stats.raw_gz) gzclose(stats.raw_gz);
    if (stats.raw) fclose(stats.raw);
    printf("%lld games, %lld moves -> %s; %lld skipped (not 19x19 / nothing to score), %lld failed, %d quarantined, %d KataGo restarts; %.0f s\n",
           (long long)stats.finished, (long long)stats.rows, out_path, (long long)stats.skipped, (long long)stats.failed, quarantined.n, restarts,
           now() - stats.started);
    return 0;
}
