/* rank_repeats: the per-move table under the repeated-mistake rule (rule 3 of the quality-of-play rules, docs/NAMING.md).
 *
 *   rank_repeats OUT.f32 MOVES.f32 STRIDE RAW... [--table OUT.tsv]
 *
 * MOVES.f32 is rank_moves' dump of the same games (with MOVES.f32.players.csv beside it); OUT.f32 is that table with the
 * repeated mistakes taken out or reduced, and OUT.f32.players.csv a copy of the players file. --table also writes the
 * repeats found: file, color, move, loss, new, wr, new_wr.
 *
 * The rule. Points and win rate are judged as a pair: a mistake loses 2+ points or 5 %+ win rate (lead and win rate
 * before the move minus after it). A problem is KataGo's best point when a player leaves it with such a mistake. It is
 * the same problem later (within 10 of the player's turns) when KataGo's best point is that point again, or within 3
 * lines of it while the player had not answered there (the last move 5+ lines away). Meeting the same problem again,
 * the new mistake is what the move loses against the best move elsewhere (5+ lines from the point, 2+ visits) beyond
 * what the player already lost that way on this problem: 2+ points or 5 %+ more counts, with those sizes; less of both
 * does not count, and neither does a move with no candidate elsewhere.
 * In the table: a repeat that does not count is left out, unless the side's phase would fall under 20 moves (a phase
 * that already has fewer keeps none of them); one that counts in part keeps its row with the points and the win rate
 * lost lowered to the new part. Points lost on one move are at most 8.
 *
 * The same results, to the byte, as research/scripts/pipeline/repeats2.js followed by repeats2_moves.js, which the
 * models' training tables were made with: the sizes are read back at the 2 and 4 decimals those wrote them with.
 * Build: make */
#include "platform.h"   /* the OS-specific calls (first: it sets the feature macros) */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "yyjson.h"
#include "rawin.h"

static void die(const char *what, const char *arg) {
    fprintf(stderr, "rank_repeats: %s%s%s\n", what, arg ? " " : "", arg ? arg : "");
    exit(1);
}
static void *xm(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) die("out of memory", NULL); return p; }

/* ---- a number as the scripts wrote it: f decimals, the nearest (a tie away from zero), then read back ---- */
static double fixed(double x, int f, char out[64]) {
    char b[128];
    bool neg = x < 0;
    snprintf(b, sizeof b, "%.60f", fabs(x));   /* the exact decimal expansion as far as it matters */
    char *dot = strchr(b, '.');
    bool up = dot[1 + f] >= '5';
    dot[1 + f] = 0;
    if (up) {
        char *c = dot + f;
        for (;; c--) {
            if (*c == '.') continue;
            if (*c == '9') { *c = '0'; if (c == b) { memmove(b + 1, b, strlen(b) + 1); b[0] = '1'; break; } continue; }
            (*c)++;
            break;
        }
    }
    snprintf(out, 64, "%s%s", neg ? "-" : "", b);
    return strtod(out, NULL);
}

/* ---- board points: "Q16" -> column (A..T without I, -1 unknown) and line ---- */
static bool ok(const char *p) { return p && p[0] >= 'A' && p[0] <= 'T' && p[1] >= '0' && p[1] <= '9'; }
static void xy(const char *p, int *x, int *y) {
    static const char X[] = "ABCDEFGHJKLMNOPQRST";
    const char *c = strchr(X, p[0]);
    *x = c ? (int)(c - X) : -1;
    *y = atoi(p + 1);
}
static int dist(const char *p, const char *q) {
    int a, b, c, d;
    xy(p, &a, &b); xy(q, &c, &d);
    int u = abs(a - c), v = abs(b - d);
    return u > v ? u : v;
}

/* ---- the repeats found: per side (file + color), by move number ---- */
typedef struct { double loss, nw, wl, nv; bool part, set; } Rep;
typedef struct { char *key; Rep *by_move; int cap; } SideReps;
static SideReps *G_sides;
static int G_n_sides, G_cap_sides;
static char **G_seen;
static int G_n_seen, G_cap_seen;

static SideReps *side_reps(const char *file, char color, bool add) {
    size_t n = strlen(file);
    for (int i = G_n_sides - 1; i >= 0; i--)   /* the current game's two sides are the last ones */
        if (strlen(G_sides[i].key) == n + 1 && !memcmp(G_sides[i].key, file, n) && G_sides[i].key[n] == color) return &G_sides[i];
    if (!add) return NULL;
    if (G_n_sides == G_cap_sides) {
        G_cap_sides = G_cap_sides ? G_cap_sides * 2 : 256;
        G_sides = realloc(G_sides, (size_t)G_cap_sides * sizeof *G_sides);
        if (!G_sides) die("out of memory", NULL);
    }
    SideReps *s = &G_sides[G_n_sides++];
    s->key = xm(n + 2);
    memcpy(s->key, file, n);
    s->key[n] = color;
    s->by_move = NULL;
    s->cap = 0;
    return s;
}
static void rep_set(const char *file, char color, int move, Rep r) {
    SideReps *s = side_reps(file, color, true);
    if (move >= s->cap) {
        int cap = s->cap ? s->cap : 512;
        while (cap <= move) cap *= 2;
        s->by_move = realloc(s->by_move, (size_t)cap * sizeof(Rep));
        if (!s->by_move) die("out of memory", NULL);
        memset(s->by_move + s->cap, 0, (size_t)(cap - s->cap) * sizeof(Rep));
        s->cap = cap;
    }
    r.set = true;
    s->by_move[move] = r;
}

/* ---- one game ---- */
typedef struct { char b[8]; int t; double els, elw; bool away; } Problem;
typedef struct { Problem *v; int n, cap; } Problems;
static void prob_del(Problems *P, int i) { memmove(P->v + i, P->v + i + 1, (size_t)(P->n - i - 1) * sizeof *P->v); P->n--; }
static struct { long games, mistakes, both, points, winrate, same, near, dropped, partly, noelse, bad; } N;

static double num(yyjson_val *o, const char *k) { return yyjson_get_num(yyjson_obj_get(o, k)); }

static void game(yyjson_val *j, FILE *table) {
    const char *file = yyjson_get_str(yyjson_obj_get(j, "file"));
    yyjson_val *moves = yyjson_obj_get(j, "moves"), *engine = yyjson_obj_get(j, "engine");
    if (!file) file = "undefined";
    for (int i = 0; i < G_n_seen; i++) if (!strcmp(G_seen[i], file)) return;   /* each game's first copy only */
    if (G_n_seen == G_cap_seen) {
        G_cap_seen = G_cap_seen ? G_cap_seen * 2 : 256;
        G_seen = realloc(G_seen, (size_t)G_cap_seen * sizeof *G_seen);
        if (!G_seen) die("out of memory", NULL);
    }
    G_seen[G_n_seen++] = strdup(file);
    N.games++;
    Problems prob[2] = {{0}, {0}};
    size_t n_moves = yyjson_arr_size(moves);
    char key[24];
    yyjson_val *e = NULL, *f = yyjson_obj_get(engine, "0");
    for (size_t t = 0; t < n_moves; t++) {
        e = f;
        snprintf(key, sizeof key, "%zu", t + 1);
        f = yyjson_obj_get(engine, key);
        yyjson_val *M = e ? yyjson_obj_get(e, "moves") : NULL, *froot = f ? yyjson_obj_get(f, "root") : NULL;
        if (!M || !yyjson_arr_size(M) || !froot || yyjson_is_null(froot)) continue;
        yyjson_val *mv = yyjson_arr_get(moves, t), *eroot = yyjson_obj_get(e, "root"), *M0 = yyjson_arr_get_first(M);
        const char *c = yyjson_get_str(yyjson_arr_get(mv, 0)), *p = yyjson_get_str(yyjson_arr_get(mv, 1));
        const char *b = yyjson_get_str(yyjson_obj_get(M0, "move"));
        if (!c || !ok(p) || !ok(b)) continue;
        bool black = !strcmp(c, "B");
        double s = black ? 1 : -1;
        double loss = s * (num(eroot, "scoreLead") - num(froot, "scoreLead")), wl = s * (num(eroot, "winrate") - num(froot, "winrate"));
        Problems *P = &prob[black ? 0 : 1];
        for (int i = P->n - 1; i >= 0; i--) if ((int)t - P->v[i].t > 20) prob_del(P, i);
        if ((loss < 2 && wl < .05) || !strcmp(p, b)) {   /* no mistake: a problem answered is gone */
            for (int i = P->n - 1; i >= 0; i--) if (dist(P->v[i].b, p) <= 1 || !strcmp(P->v[i].b, p)) prob_del(P, i);
            for (int i = 0; i < P->n; i++) P->v[i].away = dist(P->v[i].b, p) >= 5;
            continue;
        }
        N.mistakes++;
        if (loss >= 2 && wl >= .05) N.both++; else if (loss >= 2) N.points++; else N.winrate++;
        /* what the move loses against the best move elsewhere */
        int far = 0;
        double best_s = 0, best_w = 0;
        size_t idx, max;
        yyjson_val *m;
        yyjson_arr_foreach(M, idx, max, m) {
            const char *pt = yyjson_get_str(yyjson_obj_get(m, "move"));
            if (!ok(pt) || dist(pt, b) < 5 || !(num(m, "visits") >= 2)) continue;
            double vs = s * num(m, "scoreLead"), vw = s * num(m, "winrate");
            if (!far || vs > best_s) best_s = vs;
            if (!far || vw > best_w) best_w = vw;
            far++;
        }
        double els = NAN, elw = NAN;
        if (far) {
            els = fmax(0, loss - fmax(0, s * num(M0, "scoreLead") - best_s));
            elw = fmax(0, wl - fmax(0, s * num(M0, "winrate") - best_w));
        }
        Problem *q = NULL;
        bool same = false;
        for (int i = 0; i < P->n && !q; i++) if (!strcmp(P->v[i].b, b)) { q = &P->v[i]; same = true; }
        for (int i = 0; i < P->n && !q; i++) if (dist(P->v[i].b, b) <= 3 && P->v[i].away) q = &P->v[i];
        if (q) {
            if (same) N.same++; else N.near++;
            double nw = 0, nv = 0;
            if (far) {
                nw = fmax(0, els - q->els);
                nv = fmax(0, elw - q->elw);
                if (nw < 2 && nv < .05) nw = nv = 0;
                q->els = fmax(q->els, els);
                q->elw = fmax(q->elw, elw);
            } else N.noelse++;
            if (nw != 0 || nv != 0) N.partly++; else N.dropped++;
            char a[64], bb[64], cc[64], d[64];
            Rep r = { fixed(loss, 2, a), fixed(nw, 2, bb), fixed(wl, 4, cc), fixed(nv, 4, d), false, false };
            r.part = r.nw > 0 || r.nv > 0;
            rep_set(file, black ? 'B' : 'W', (int)t + 1, r);
            if (table) fprintf(table, "%s\t%s\t%zu\t%s\t%s\t%s\t%s\n", file, c, t + 1, a, bb, cc, d);
            snprintf(q->b, sizeof q->b, "%s", b);
            q->t = (int)t;
            q->away = dist(b, p) >= 5;
        } else {
            if (P->n == P->cap) {
                P->cap = P->cap ? P->cap * 2 : 16;
                P->v = realloc(P->v, (size_t)P->cap * sizeof *P->v);
                if (!P->v) die("out of memory", NULL);
            }
            Problem *x = &P->v[P->n++];
            snprintf(x->b, sizeof x->b, "%s", b);
            x->t = (int)t;
            x->els = far ? els : loss;
            x->elw = far ? elw : wl;
            x->away = dist(b, p) >= 5;
        }
        for (int i = 0; i < P->n; i++) if (P->v[i].t != (int)t) P->v[i].away = dist(P->v[i].b, p) >= 5;
    }
    free(prob[0].v);
    free(prob[1].v);
}

int main(int argc, char **argv) {
    const char *table_path = NULL;
    int o = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--table") && i + 1 < argc) table_path = argv[++i];
        else argv[o++] = argv[i];
    }
    argc = o;
    if (argc < 5) { fputs("usage: rank_repeats OUT.f32 MOVES.f32 STRIDE RAW... [--table OUT.tsv]\n", stderr); return 2; }
    const char *out_path = argv[1], *dump = argv[2];
    int S = atoi(argv[3]);
    if (S < 13) die("the stride is too small:", argv[3]);
    FILE *table = NULL;
    if (table_path) {
        table = fopen(table_path, "wb");
        if (!table) die("cannot write", table_path);
        fputs("file\tcolor\tmove\tloss\tnew\twr\tnew_wr\n", table);
    }

    /* ---- the repeats, from the raw analysis ---- */
    for (int a = 4; a < argc; a++) {
        RawIn *in = rawin_open(argv[a]);
        if (!in) die("cannot read", argv[a]);
        char *text;
        size_t n;
        while (rawin_next(in, &text, &n)) {
            yyjson_doc *doc = yyjson_read(text, n, 0);
            if (!doc) { N.bad++; continue; }
            yyjson_val *j = yyjson_doc_get_root(doc);
            if (yyjson_is_obj(yyjson_obj_get(j, "engine")) && yyjson_is_arr(yyjson_obj_get(j, "moves"))) game(j, table);
            yyjson_doc_free(doc);
        }
        rawin_close(in);
    }
    if (table && fclose(table)) die("cannot write", table_path);

    /* ---- the players of the dump: row index -> the side's repeats ---- */
    char path[4096], line[8192];
    snprintf(path, sizeof path, "%s.players.csv", dump);
    FILE *pf = fopen(path, "rb");
    if (!pf) die("cannot read", path);
    SideReps **who = NULL;
    int n_who = 0, cap_who = 0;
    bool head = true;
    while (fgets(line, sizeof line, pf)) {
        if (head) { head = false; continue; }
        line[strcspn(line, "\r\n")] = 0;
        if (!*line) continue;
        char *c1 = strchr(line, ','), *c2 = c1 ? strchr(c1 + 1, ',') : NULL, *c3 = c2 ? strchr(c2 + 1, ',') : NULL;
        if (!c2) die("a players row has no file and color:", path);
        *c2 = 0;
        if (c3) *c3 = 0;
        if (n_who == cap_who) {
            cap_who = cap_who ? cap_who * 2 : 256;
            who = realloc(who, (size_t)cap_who * sizeof *who);
            if (!who) die("out of memory", NULL);
        }
        who[n_who++] = strlen(c2 + 1) == 1 ? side_reps(c1 + 1, c2[1], false) : NULL;
    }
    fclose(pf);

    /* ---- the table: every row twice, first to count each side's phases ---- */
    FILE *in = fopen(dump, "rb");
    if (!in) die("cannot read", dump);
    snprintf(path, sizeof path, "%s.part", out_path);
    FILE *out = fopen(path, "wb");
    if (!out) die("cannot write", path);
    uint16_t *cnt = xm((size_t)n_who * 3 * sizeof *cnt), *drop = xm((size_t)n_who * 3 * sizeof *drop);
    float *F = xm((size_t)S * sizeof *F);
    const double CAP = getenv("NOCAP") ? 99 : log1p(8);
    long rows = 0, kept = 0, part = 0, hit = 0;
    double diff = 0;
    for (int w = 0; w < 2; w++) {
        rewind(in);
        while (fread(F, sizeof *F, (size_t)S, in) == (size_t)S) {
            int p = (int)F[0];
            if (p < 0 || p >= n_who) die("the moves table names a side the players file does not have:", dump);
            int q = p * 3 + (int)F[1], move = (int)floor((double)F[12] * 300 + 0.5) + 1;
            const Rep *r = who[p] && move >= 0 && move < who[p]->cap && who[p]->by_move[move].set ? &who[p]->by_move[move] : NULL;
            if (!w) {
                cnt[q]++;
                if (r && !r->part) drop[q]++;
                continue;
            }
            rows++;
            if (r) { hit++; diff += fabs(expm1((double)F[2]) - r->loss); }
            if (r && !r->part) {
                if (cnt[q] - drop[q] >= 20 || cnt[q] < 20) continue;
                drop[q]--;   /* kept: the phase would fall under 20 moves */
            }
            if (r && r->part) {
                if (expm1((double)F[2]) > r->nw) F[2] = (float)log1p(r->nw);
                if ((double)F[3] > r->nv) F[3] = (float)r->nv;
                part++;
            }
            if ((double)F[2] > CAP) F[2] = (float)CAP;
            if (fwrite(F, sizeof *F, (size_t)S, out) != (size_t)S) die("cannot write", path);
            kept++;
        }
    }
    fclose(in);
    if (fclose(out)) die("cannot write", path);
    remove(out_path);
    if (rename(path, out_path)) die("cannot write", out_path);

    /* the players file goes with the table */
    snprintf(path, sizeof path, "%s.players.csv", dump);
    pf = fopen(path, "rb");
    snprintf(path, sizeof path, "%s.players.csv", out_path);
    FILE *po = fopen(path, "wb");
    if (!pf || !po) die("cannot write", path);
    for (size_t n; (n = fread(line, 1, sizeof line, pf)) > 0;) if (fwrite(line, 1, n, po) != n) die("cannot write", path);
    fclose(pf);
    if (fclose(po)) die("cannot write", path);

    printf("{\"games\":%ld,\"mistakes\":%ld,\"both\":%ld,\"points\":%ld,\"winrate\":%ld,\"same\":%ld,\"near\":%ld,\"dropped\":%ld,\"partly\":%ld,"
           "\"noelse\":%ld,\"bad\":%ld}\n", N.games, N.mistakes, N.both, N.points, N.winrate, N.same, N.near, N.dropped, N.partly, N.noelse, N.bad);
    printf("moves %ld kept %ld | repeats matched %ld with a new part %ld | points lost differ from the raw analysis by %.3f\n", rows, kept, hit,
           part, hit ? diff / (double)hit : 0.0);
    return 0;
}
