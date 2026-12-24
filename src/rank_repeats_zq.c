/* rank_repeats_zq: the per-move table with the same mistake made again counted once, as Zhangqi counts it.
 *
 *   rank_repeats_zq OUT.f32 MOVES.f32 STRIDE RAW... [--table OUT.tsv] [--from IN.tsv] [--keep 20,20,10]
 *
 * MOVES.f32 is rank_moves' dump of the same games (with MOVES.f32.players.csv beside it); OUT.f32 is that table without
 * the repeated mistakes, and OUT.f32.players.csv a copy of the players file. --table also writes the repeats found:
 * file, color, move, loss, new, wr, new_wr (new and new_wr are 0: a repeat is not counted). A RAW argument that starts
 * with @ is a text file of analysis files, one a line. --from reads repeats found before (a --table file) in place of
 * searching the analysis for them: a large set is searched in parts, and the parts' repeats joined.
 *
 * The rule. A blunder is a move, not KataGo's best, that loses over 10 points or over 30 % win rate (lead and win rate
 * before the move minus after it). A repeat is a blunder on the player's very next turn after a blunder, when KataGo's
 * best point is exactly the same point as on the turn before. A run of them is one mistake: only the first counts.
 * Nothing else is a repeat: no nearby point, no later turn, no smaller mistake.
 * In the table: a repeat's row is left out, unless the side's phase would fall under the moves a phase needs to be
 * graded (a phase that already has fewer keeps none of them): 20, or --keep's three numbers for the opening, the middle
 * game and the endgame. Points lost on one move are at most 8.
 *
 * The same results, to the byte, as the scripts the first tables under this rule were made with
 * (repeats_zq_grpk.js followed by repeats2_moves.js).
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
    fprintf(stderr, "rank_repeats_zq: %s%s%s\n", what, arg ? " " : "", arg ? arg : "");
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
typedef struct { char b[16]; long t; bool blunder, set; } Last;   /* a side's move before: KataGo's best point then */
static struct { long games, moves, blunders, repeats, bad; } N;

static double num(yyjson_val *o, const char *k) { return yyjson_get_num(yyjson_obj_get(o, k)); }

static void game(yyjson_val *j, FILE *table) {
    const char *file = yyjson_get_str(yyjson_obj_get(j, "file"));
    yyjson_val *moves = yyjson_obj_get(j, "moves"), *engine = yyjson_obj_get(j, "engine");
    if (!file) file = "undefined";
    for (int i = G_n_seen - 1; i >= 0; i--) if (!strcmp(G_seen[i], file)) return;   /* each game's first copy only */
    if (G_n_seen == G_cap_seen) {
        G_cap_seen = G_cap_seen ? G_cap_seen * 2 : 256;
        G_seen = realloc(G_seen, (size_t)G_cap_seen * sizeof *G_seen);
        if (!G_seen) die("out of memory", NULL);
    }
    G_seen[G_n_seen++] = strdup(file);
    N.games++;
    Last last[2] = {{{0}, 0, false, false}, {{0}, 0, false, false}};
    size_t n_moves = yyjson_arr_size(moves);
    char key[24];
    yyjson_val *e = NULL, *f = yyjson_obj_get(engine, "0");
    for (size_t t = 0; t < n_moves; t++) {
        e = f;
        snprintf(key, sizeof key, "%zu", t + 1);
        f = yyjson_obj_get(engine, key);
        yyjson_val *M = e ? yyjson_obj_get(e, "moves") : NULL, *froot = f ? yyjson_obj_get(f, "root") : NULL;
        if (!M || !yyjson_arr_size(M) || !froot || yyjson_is_null(froot)) continue;
        yyjson_val *mv = yyjson_arr_get(moves, t), *eroot = yyjson_obj_get(e, "root");
        const char *c = yyjson_get_str(yyjson_arr_get(mv, 0)), *p = yyjson_get_str(yyjson_arr_get(mv, 1));
        const char *b = yyjson_get_str(yyjson_obj_get(yyjson_arr_get_first(M), "move"));
        if (!c) c = "";
        if (!p) p = "";
        if (!b) b = "";
        bool black = !strcmp(c, "B");
        double s = black ? 1 : -1;
        double loss = s * (num(eroot, "scoreLead") - num(froot, "scoreLead")), wl = s * (num(eroot, "winrate") - num(froot, "winrate"));
        N.moves++;
        bool blunder = strcmp(p, b) && (loss > 10 || wl > .30);
        Last *L = &last[black ? 0 : 1];   /* a color that is not B is kept apart by its name in the scripts; there is none in the files */
        if (blunder) N.blunders++;
        if (blunder && L->set && L->t == (long)t - 2 && L->blunder && !strcmp(L->b, b)) {
            N.repeats++;
            char a[64], cc[64];
            Rep r = { fixed(loss, 2, a), 0, fixed(wl, 4, cc), 0, false, false };
            rep_set(file, black ? 'B' : 'W', (int)t + 1, r);
            if (table) fprintf(table, "%s\t%s\t%zu\t%s\t0.00\t%s\t0.0000\n", file, c, t + 1, a, cc);
        }
        snprintf(L->b, sizeof L->b, "%s", b);
        L->t = (long)t;
        L->blunder = blunder;
        L->set = true;
    }
}

/* ---- the analysis files: each argument, or every line of @LIST ---- */
static void read_raw(const char *path, FILE *table) {
    RawIn *in = rawin_open(path);
    if (!in) die("cannot read", path);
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

int main(int argc, char **argv) {
    const char *table_path = NULL, *from[64];
    int keep[3] = {20, 20, 20};
    int o = 1, n_from = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--table") && i + 1 < argc) table_path = argv[++i];
        else if (!strcmp(argv[i], "--from") && i + 1 < argc && n_from < 64) from[n_from++] = argv[++i];
        else if (!strcmp(argv[i], "--keep") && i + 1 < argc) { if (sscanf(argv[++i], "%d,%d,%d", &keep[0], &keep[1], &keep[2]) != 3) die("--keep needs three numbers:", argv[i]); }
        else argv[o++] = argv[i];
    }
    argc = o;
    if (argc < 5 && !(argc == 4 && n_from)) { fputs("usage: rank_repeats_zq OUT.f32 MOVES.f32 STRIDE RAW... [--table OUT.tsv] [--from IN.tsv] [--keep 20,20,10]\n", stderr); return 2; }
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
        if (argv[a][0] != '@') { read_raw(argv[a], table); continue; }
        FILE *list = fopen(argv[a] + 1, "rb");
        if (!list) die("cannot read", argv[a] + 1);
        char one[4096];
        while (fgets(one, sizeof one, list)) {
            one[strcspn(one, "\r\n")] = 0;
            if (*one) read_raw(one, table);
        }
        fclose(list);
    }
    for (int a = 0; a < n_from; a++) {   /* repeats found before: file, color, move, loss, new, wr, new_wr */
        FILE *in = fopen(from[a], "rb");
        if (!in) die("cannot read", from[a]);
        char row[8192];
        while (fgets(row, sizeof row, in)) {
            char *c = strchr(row, '\t'), *m = c ? strchr(c + 1, '\t') : NULL, *l = m ? strchr(m + 1, '\t') : NULL;
            char *nw = l ? strchr(l + 1, '\t') : NULL, *w = nw ? strchr(nw + 1, '\t') : NULL;
            if (!w || !strncmp(row, "file\t", 5)) continue;
            *c = 0;
            Rep r = { atof(l + 1), 0, atof(w + 1), 0, false, false };
            rep_set(row, c[1], atoi(m + 1), r);
            N.repeats++;
            if (table) { *c = '\t'; fputs(row, table); }
        }
        fclose(in);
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
                int least = keep[(int)F[1] < 3 ? (int)F[1] : 2];
                if (cnt[q] - drop[q] >= least || cnt[q] < least) continue;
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

    printf("{\"games\":%ld,\"moves\":%ld,\"blunders\":%ld,\"repeats\":%ld,\"bad\":%ld}\n", N.games, N.moves, N.blunders, N.repeats, N.bad);
    printf("moves %ld kept %ld | repeats matched %ld with a new part %ld | points lost differ from the raw analysis by %.3f\n", rows, kept, hit,
           part, hit ? diff / (double)hit : 0.0);
    return 0;
}
