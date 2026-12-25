/* rank_hp: the self-learning scale MS5-S-0QW (the endgame of CB2-J-000), and MS4-S-0QW's program before it.
 * This copy differs from the program MS4-S-0QW and MS5-M-0QW were trained with in two places, both from src/phases.h:
 *   - a phase is graded from 20 of the side's moves, the endgame from 10 (it was 20 everywhere);
 *   - the overall's length curve has no endgame under 170 moves and a row at 170 (it began at 190).
 * The phase of every move is read from the per-move table (rank_phases marks it by the game's length).
 * Below: the description of the program as it was.
 *
 * rank_hp: the trial model HalfPoints. A copy of the trial NeitherFirst's rank_nf.c (private/src/rank_nf.c, unchanged there) with ONE change:
 * what the points lost tell of the level counts half as much as what the win rate lost tells (the rule: points : win rate = 0.5 : 1). The likelihood of the
 * points step enters at half weight, in the grading and in the learning alike. Below: NeitherFirst's description, then MS4's.
 *
 * rank_nf: the trial model NeitherFirst. A copy of MS4-M-0QP's rank_ms4.c (models/MS4-M-0QP/rank_ms4.c, unchanged there) with ONE change:
 * neither loss is read first. In MS4 the points lost are read first and the win rate lost is read knowing them. Here both are read from the situation
 * alone, side by side, so the order gives neither an advantage; KataGo's ranking still knows both. Everything else is MS4's, described below.
 *
 * rank_ms4: MS4, the scale with a reasoning part (docs/NAMING.md). No rank, result, server or player is read here.
 *
 * The reasoning part learns how often a player of every quality level z plays each kind of move in each situation: the lead, the win rate, the
 * move number, how obvious the position is, the gap to the second choice, the best win rate so far, the phase. A move is read in three steps, each
 * knowing the ones before it, so nothing is counted twice: the points lost (0.5 / 1.5 / 3 / 6), the win rate lost (1 / 3 / 6 / 12 / 24 %) and, last,
 * where KataGo ranks it (first, 2nd, 3rd - 5th, lower, not considered). MS4_RANKING=lost (kept in the model): the ranking is read only when the
 * move lost something, half a point or 1 %: a move KataGo ranks lower that costs nothing is a good move. Each step up in size is a yes or no, a higher level always less likely to take it.
 * How far a measure is trusted at some lead is how much those frequencies change with the level there: nothing to set by hand.
 * The 17 human profiles are one more reading: the level is a place between them (20k .. 9d).
 * A side's phase is graded at the level that explains its moves best. The lead never moves a grade by itself: it only changes what is expected.
 * Overall: the length curve (rc4.js), each phase's share times how much its moves could tell against an average move of that phase.
 *
 * Learning: one list of the games in a new random order each pass, adjusted after every game by both its sides. The level is unknown, so each
 * step draws it from what the moves allow (a normal prior fixes the scale's unit); the likelihood of the moves is what improves.
 *
 *   rank_ms4 train OUTDIR MOVES.f32 STRIDE LABELS.csv FOLDS.csv [passes]      (the labels file only says which sides are in)
 *   rank_ms4 grade MODEL.bin MOVES.f32 STRIDE OUT.csv [INFO.csv]
 * gcc -O3 -march=native -ffast-math -std=gnu17 -static -o bin74b/rank_ms4.exe src/rank_ms4.c -lm -lpthread */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <pthread.h>
typedef double f64; typedef float f32; typedef int32_t i32; typedef int64_t i64; typedef uint64_t u64;
#define Y 13   /* the yes / no steps: 4 of the points, 5 of the win rate, 4 of the place */
#define NM 3
#define KO 5
#define C 9
#define CI (C + 11)   /* the situation, and what the earlier steps showed: the points (5), the win rate (6) */
#define H 24
#define KN 9
#define PR 17
#define NZ 101
#include "phases.h"
#define MINMV(h) PHASE_MIN_MOVES[h]   /* 20, 20, 10 */
static const i32 OF[NM + 1] = {0, 4, 9, 13};
static bool only_lost;   /* MS4_RANKING=lost */
#define READ(m, w) ((w) < 2 || !only_lost || (m)->o[0] || (m)->o[1])
static const i32 PC[C - 3] = {7, 8, 9, 10, 28, 31};
#define LEADS(j) ((j) == 1 || (j) == 2 || (j) == 5)   /* the lead, the win rate, the best win rate so far: hidden in the test without the lead */
enum { W1 = 0, B1 = W1 + H * CI, W2 = B1 + H, B2 = W2 + 2 * KO * H, NET = B2 + 2 * KO, QG = NM * NET, QU = QG + Y * KN, NP = QU + 1 + KN };
typedef struct { char magic[8]; f64 p[NP], mc[C], sc[C], info[3]; i32 sees; } Model;   /* info: an average move's, per phase */
typedef struct { f32 c[C], pr[PR]; uint8_t o[NM]; f32 lead; uint8_t ph, human; } Mv;
typedef struct { char *file, color; i32 start[3], n[3], len, fold; bool in; i32 other; } Side;
static Mv *mv; static Side *sd; static i32 ns;
static void die(const char *a, const char *b) { fprintf(stderr, "rank_hp: %s %s\n", a, b ? b : ""); exit(1); }
static void *xm(size_t n) { void *p = calloc(1, n ? n : 1); if (!p) die("out of memory", NULL); return p; }
static f64 softp(f64 a) { return a > 30 ? a : log1p(exp(a)); }
static f64 sig(f64 a) { return 1 / (1 + exp(-a)); }
static f64 zat(i32 i) { return -5 + 0.1 * i; }
static u64 rnd(u64 *s) { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; return *s; }
static f64 unit(u64 *s) { return (f64)(rnd(s) >> 11) / 9007199254740992.0; }

static void load(const char *path, i32 S) {
    char q[4096], line[4096]; snprintf(q, sizeof q, "%s.players.csv", path);
    FILE *f = fopen(q, "rb"); if (!f) die("cannot read", q);
    i32 cap = 0; if (!fgets(line, sizeof line, f)) die("empty", q);
    while (fgets(line, sizeof line, f)) {
        char *a = strtok(line, ",\r\n"), *b = strtok(NULL, ",\r\n"), *c = strtok(NULL, ",\r\n"); if (!c) continue;
        i32 k = atoi(a);
        if (k >= cap) { i32 o = cap; cap = k * 2 + 1024; sd = realloc(sd, (size_t)cap * sizeof *sd); memset(sd + o, 0, (size_t)(cap - o) * sizeof *sd); }
        sd[k].file = strdup(b); sd[k].color = *c; sd[k].fold = -1; sd[k].other = -1; if (k >= ns) ns = k + 1;
    }
    fclose(f);
    if (!(f = fopen(path, "rb"))) die("cannot read", path);
    f32 *row = xm((size_t)S * 4); i64 tot = 0;
    while (fread(row, 4, (size_t)S, f) == (size_t)S) { i32 k = (i32)row[0]; sd[k].n[(i32)row[1]]++; i32 l = (i32)lround(row[12] * 300) + 1; if (l > sd[k].len) sd[k].len = l; tot++; }
    i32 at = 0; i32 (*fill)[3] = xm((size_t)ns * sizeof *fill);
    for (i32 k = 0; k < ns; k++) for (i32 g = 0; g < 3; g++) { sd[k].start[g] = at; at += sd[k].n[g]; }
    mv = xm((size_t)tot * sizeof *mv); rewind(f);
    while (fread(row, 4, (size_t)S, f) == (size_t)S) {
        i32 k = (i32)row[0], g = (i32)row[1]; Mv *m = &mv[sd[k].start[g] + fill[k][g]++]; const f32 *s = row + 2;
        { f64 pt = expm1(s[0]), wr = s[1]; i32 at = (i32)lround(s[5] * 20); m->o[2] = (uint8_t)(s[2] > 0.5f ? 0 : s[6] > 0.5f ? 4 : at <= 1 ? 1 : at <= 4 ? 2 : 3);
          m->o[0] = (uint8_t)((pt >= .5) + (pt >= 1.5) + (pt >= 3) + (pt >= 6)); m->o[1] = (uint8_t)((wr >= .01) + (wr >= .03) + (wr >= .06) + (wr >= .12) + (wr >= .24)); }
        for (i32 j = 0; j < C - 3; j++) m->c[j] = s[PC[j]];
        m->c[C - 3 + g] = 1; m->lead = s[8] * 20; m->ph = (uint8_t)g; m->human = s[29] > 0.5f;
        for (i32 j = 0; j < PR; j++) m->pr[j] = (f32)exp(9.210340371976182 * s[11 + j]);
    }
    fclose(f); free(fill); free(row);
    /* the two sides of a game: neighbours by file name through a small hash */
    i32 hs = 1; while (hs < ns * 2) hs *= 2; i32 *h = xm((size_t)hs * 4); memset(h, -1, (size_t)hs * 4);
    for (i32 k = 0; k < ns; k++) { if (!sd[k].file) continue; u64 x = 1469598103934665603ULL; for (char *c = sd[k].file; *c; c++) x = (x ^ (u64)(unsigned char)*c) * 1099511628211ULL;
        for (i32 i = (i32)(x & (u64)(hs - 1));; i = (i + 1) & (hs - 1)) { if (h[i] < 0) { h[i] = k; break; } if (!strcmp(sd[h[i]].file, sd[k].file)) { i32 o = h[i]; sd[o].other = k; sd[k].other = o; i32 l = sd[o].len > sd[k].len ? sd[o].len : sd[k].len; sd[o].len = sd[k].len = l; break; } } }
    free(h); fprintf(stderr, "%d sides, %lld moves, %.0f MB\n", ns, (long long)tot, (f64)tot * sizeof *mv / 1e6);
}
static void standardise(Model *M, bool fit) {
    i64 n = 0; i32 T = 0; for (i32 k = 0; k < ns; k++) for (i32 g = 0; g < 3; g++) T += sd[k].n[g];
    if (fit) {
        f64 a[2][C] = {{0}};
        for (i32 k = 0; k < ns; k++) if (sd[k].in) for (i32 g = 0; g < 3; g++) for (i32 i = 0; i < sd[k].n[g]; i++) { const Mv *m = &mv[sd[k].start[g] + i]; n++; for (i32 j = 0; j < C; j++) { a[0][j] += m->c[j]; a[1][j] += m->c[j] * m->c[j]; } }
        for (i32 j = 0; j < C; j++) { f64 m = a[0][j] / (f64)n, v = a[1][j] / (f64)n - m * m, s = v > 1e-12 ? sqrt(v) : 1; M->mc[j] = j < C - 3 ? m : 0; M->sc[j] = j < C - 3 ? s : 1; }
    }
    for (i32 i = 0; i < T; i++) for (i32 j = 0; j < C; j++) { f64 v = (mv[i].c[j] - M->mc[j]) / M->sc[j]; mv[i].c[j] = (f32)(v > 5 ? 5 : v < -5 ? -5 : v); }
}
/* the level's curves at every grid point, read once a step */
typedef struct { f64 G[NZ][Y], u[NZ]; i32 ul[NZ]; f64 uf[NZ]; f32 Gt[Y][NZ]; } Cur;
static void curves(const f64 *p, Cur *q) {
    f64 sg[Y][KN], su[KN]; for (i32 j = 0; j < Y; j++) for (i32 g = 0; g < KN; g++) sg[j][g] = softp(p[QG + j * KN + g]);
    for (i32 g = 0; g < KN; g++) su[g] = softp(p[QU + 1 + g]);
    static _Thread_local f64 th[NZ][KN]; static _Thread_local bool done;
    if (!done) { for (i32 i = 0; i < NZ; i++) for (i32 g = 0; g < KN; g++) th[i][g] = tanh(zat(i) - (g - 4)); done = true; }
    for (i32 i = 0; i < NZ; i++) {
        for (i32 j = 0; j < Y; j++) { f64 a = 0; for (i32 g = 0; g < KN; g++) a += sg[j][g] * th[i][g]; q->G[i][j] = a; q->Gt[j][i] = (f32)a; }
        f64 v = p[QU]; for (i32 g = 0; g < KN; g++) v += su[g] * th[i][g];
        f64 u = (PR - 1) * sig(v); i32 l = (i32)u; if (l > PR - 2) l = PR - 2; q->u[i] = u; q->ul[i] = l; q->uf[i] = u - l;
    }
}
typedef struct { f64 x[NM][CI], h[NM][H], a[NM][2 * KO]; } Sit;   /* a step's log odds of going no further: a + softplus(b) G(z) */
static void situation(const f64 *p, const Mv *m, Sit *t, bool sees) {
    for (i32 w = 0; w < NM; w++) { const f64 *P = p + w * NET; f64 *x = t->x[w]; memset(x, 0, CI * sizeof *x); for (i32 i = 0; i < C; i++) x[i] = sees || !LEADS(i) ? m->c[i] : 0;
        if (w > 1) { x[C + m->o[0]] = 1; x[C + 5 + m->o[1]] = 1; }   /* the points (step 0) and the win rate (step 1) see neither */
        for (i32 j = 0; j < H; j++) { f64 a = P[B1 + j]; for (i32 i = 0; i < CI; i++) a += P[W1 + j * CI + i] * x[i]; t->h[w][j] = tanh(a); }
        for (i32 j = 0; j < 2 * (OF[w + 1] - OF[w]); j++) { f64 a = P[B2 + j]; for (i32 i = 0; i < H; i++) a += P[W2 + j * H + i] * t->h[w][i]; t->a[w][j] = a; } }
}
#define STOP(t, w, i) ((t)->a[w][2 * (i)])
#define SLOPE(t, w, i) softp((t)->a[w][2 * (i) + 1])
/* mul *= 1 / (1 + exp(-sign (a + s G))) over the grid: a short exponential the compiler can vectorise (relative error under 1e-6) */
static void times(f32 *restrict mul, const f32 *restrict G, f32 a, f32 s, f32 sign) {
    for (i32 i = 0; i < NZ; i++) { f32 v = -sign * (a + s * G[i]); v = v > 40 ? 40 : v < -40 ? -40 : v; f32 k = __builtin_floorf(v * 1.44269504f + 0.5f), r = v - k * 0.693145752f - k * 1.42860677e-6f;
        f32 e = 1 + r * (1 + r * (0.5f + r * (0.166666667f + r * (0.0416666667f + r * (0.00833333333f + r * 0.00138888889f))))); union { i32 i; f32 f; } u; u.i = ((i32)k + 127) << 23; mul[i] *= 1 / (1 + e * u.f); }
}
/* the log likelihood of the moves (which: 0 all, 1 the odd ones, 2 the even ones) at every grid point */
static void levels(const f64 *p, const Cur *q, const Mv *m, i32 n, i32 which, bool sees, Sit *keep, f64 *ll) {
    f32 mul[NZ]; for (i32 i = 0; i < NZ; i++) ll[i] = 0;
    for (i32 x = 0; x < n; x++) {
        if (which && (x & 1) != which - 1) continue;
        Sit one, *t = keep ? &keep[x] : &one; situation(p, &m[x], t, sees); for (i32 i = 0; i < NZ; i++) mul[i] = 1;
        f32 mp[NZ]; for (i32 i = 0; i < NZ; i++) mp[i] = 1;
        for (i32 w = 0; w < NM; w++) if (READ(&m[x], w)) for (i32 i = 0; i < OF[w + 1] - OF[w] && i <= m[x].o[w]; i++) times(w ? mul : mp, q->Gt[OF[w] + i], (f32)STOP(t, w, i), (f32)SLOPE(t, w, i), i == m[x].o[w] ? 1 : -1);
        for (i32 i = 0; i < NZ; i++) mul[i] *= __builtin_sqrtf(mp[i]);   /* the points: half weight */
        if (m[x].human) { const f32 *P = m[x].pr; for (i32 i = 0; i < NZ; i++) mul[i] *= (f32)((1 - q->uf[i]) * P[q->ul[i]] + q->uf[i] * P[q->ul[i] + 1]); }
        for (i32 i = 0; i < NZ; i++) ll[i] += log(mul[i] + 1e-37f);
    }
}
static f64 lse(const f64 *a, f64 prior) { f64 m = -INFINITY, s = 0; for (i32 i = 0; i < NZ; i++) { f64 v = a[i] - 0.5 * prior * zat(i) * zat(i); if (v > m) m = v; } for (i32 i = 0; i < NZ; i++) s += exp(a[i] - 0.5 * prior * zat(i) * zat(i) - m); return m + log(s); }
static f64 mean_of(const f64 *a, f64 prior, f64 *sdv) { f64 t = lse(a, prior), m = 0, v = 0; for (i32 i = 0; i < NZ; i++) m += zat(i) * exp(a[i] - 0.5 * prior * zat(i) * zat(i) - t); if (sdv) { for (i32 i = 0; i < NZ; i++) v += (zat(i) - m) * (zat(i) - m) * exp(a[i] - 0.5 * prior * zat(i) * zat(i) - t); *sdv = sqrt(v); } return m; }
/* how much one move can tell of the level around the middle of the scale (a step's chance of being reached x p (1 - p) x its slope^2), from its situation alone, never from what was played; each: per measure */
static f64 tells(const f64 *p, const Cur *q, const Mv *m, bool sees, f64 *each) { f64 s = 0, lost = 1; Sit T, Z, *t = &T; Mv c = *m; c.o[0] = c.o[1] = 1; situation(p, &c, t, sees);
    if (only_lost) { (void)Z; lost = 1 - sig(STOP(t, 0, 0) + SLOPE(t, 0, 0) * q->G[50][0]) * sig(STOP(t, 1, 0) + SLOPE(t, 1, 0) * q->G[50][4]); }   /* the chance that the ranking is read at all */
    for (i32 w = 0; w < NM; w++) { f64 reach = 1, e = 0; for (i32 i = 0; i < OF[w + 1] - OF[w]; i++) { i32 y = OF[w] + i; f64 b = SLOPE(t, w, i), P = sig(STOP(t, w, i) + b * q->G[50][y]), g = b * (q->G[60][y] - q->G[40][y]) / 2; e += reach * P * (1 - P) * g * g; reach *= 1 - P; } if (w == 2) e *= lost; if (w == 0) e *= 0.5; if (each) each[w] = e; s += e; }
    return s; }
/* the moves' gradient at one level (grid point z) */
static void learn(const f64 *p, const Cur *q, const Mv *m, i32 n, const Sit *T, i32 z, bool sees, f64 *g) {
    const f64 *G = q->G[z]; f64 gG[Y] = {0}, gu = 0; (void)sees;
    for (i32 x = 0; x < n; x++) {
        const Sit *t = &T[x];
        for (i32 w = 0; w < NM; w++) if (READ(&m[x], w)) { const f64 *P = p + w * NET; f64 *D = g + w * NET, gh[H] = {0}; i32 top = 0;
            for (i32 i = 0; i < OF[w + 1] - OF[w] && i <= m[x].o[w]; i++, top++) { i32 y = OF[w] + i; f64 b = SLOPE(t, w, i), d = (w ? 1.0 : 0.5) * (sig(STOP(t, w, i) + b * G[y]) - (i == m[x].o[w])), e[2] = {d, d * G[y] * sig(t->a[w][2 * i + 1])}; gG[y] += d * b;
                for (i32 c = 0; c < 2; c++) { D[B2 + 2 * i + c] += e[c]; for (i32 j = 0; j < H; j++) { D[W2 + (2 * i + c) * H + j] += e[c] * t->h[w][j]; gh[j] += e[c] * P[W2 + (2 * i + c) * H + j]; } } }
            if (top) for (i32 j = 0; j < H; j++) { f64 d = gh[j] * (1 - t->h[w][j] * t->h[w][j]); D[B1 + j] += d; for (i32 i = 0; i < CI; i++) D[W1 + j * CI + i] += d * t->x[w][i]; } }
        if (m[x].human) { f64 lo = m[x].pr[q->ul[z]], hi = m[x].pr[q->ul[z] + 1]; gu -= (hi - lo) / ((1 - q->uf[z]) * lo + q->uf[z] * hi); }
    }
    f64 us = q->u[z] / (PR - 1), du = gu * (PR - 1) * us * (1 - us); g[QU] += du;
    for (i32 k = 0; k < KN; k++) { f64 th = tanh(zat(z) - (k - 4)); g[QU + 1 + k] += du * th * sig(p[QU + 1 + k]); for (i32 j = 0; j < Y; j++) g[QG + j * KN + k] += gG[j] * th * sig(p[QG + j * KN + k]); }
}
/* plain double precision, one level: for the gradient check only */
static f64 one_level(const f64 *p, const Cur *q, const Mv *m, i32 n, i32 z) { f64 s = 0; Sit t; for (i32 x = 0; x < n; x++) { situation(p, &m[x], &t, true); for (i32 w = 0; w < NM; w++) if (READ(&m[x], w)) for (i32 i = 0; i < OF[w + 1] - OF[w] && i <= m[x].o[w]; i++) { f64 l = STOP(&t, w, i) + SLOPE(&t, w, i) * q->G[z][OF[w] + i]; s += (w ? 1.0 : 0.5) * log(sig(i == m[x].o[w] ? l : -l)); }
    if (m[x].human) s += log((1 - q->uf[z]) * m[x].pr[q->ul[z]] + q->uf[z] * m[x].pr[q->ul[z] + 1]); } return s; }
static void check(void) {   /* the hand-written gradient against finite differences */
    u64 s = 99; f64 p[NP], g[NP] = {0}, ll[NZ], worst = 0; for (i32 j = 0; j < NP; j++) p[j] = 0.4 * (2 * unit(&s) - 1);
    i32 k = 0; while (!sd[k].in || sd[k].n[2] < 20) k++; const Mv *m = &mv[sd[k].start[2]]; i32 n = sd[k].n[2]; Sit *T = xm((size_t)n * sizeof *T); Cur q; i32 z = 63;
    curves(p, &q); levels(p, &q, m, n, 0, true, T, ll); learn(p, &q, m, n, T, z, true, g); printf("fast and plain likelihood: %.5f %.5f\n", ll[z], one_level(p, &q, m, n, z));
    for (i32 j = 0; j < NP; j++) { f64 o = p[j], a, b; p[j] = o + 1e-5; curves(p, &q); a = -one_level(p, &q, m, n, z); p[j] = o - 1e-5; curves(p, &q); b = -one_level(p, &q, m, n, z); p[j] = o;
        f64 d = (a - b) / 2e-5, w = fabs(d - g[j]) / fmax(1e-2, fabs(d) + fabs(g[j])); if (w > worst) worst = w; }
    printf("gradient check: %d numbers, worst relative difference %.1e\n", NP, worst); free(T); if (worst > 1e-3) die("the gradient is wrong", NULL);
}
typedef struct { const char *name; bool sees; i32 hold; u64 seed; Model M; i32 passes; } Job;
static void *train(void *arg) {
    Job *J = arg; f64 *p = J->M.p; u64 s = 0x9E3779B97F4A7C15ULL * J->seed | 1; for (i32 i = 0; i < 9; i++) rnd(&s);
    i32 *L = xm((size_t)ns * 4), n = 0; for (i32 k = 0; k < ns; k++) if (sd[k].in && sd[k].fold != J->hold && !(sd[k].other >= 0 && sd[sd[k].other].in && (sd[sd[k].other].fold == J->hold || k > sd[k].other))) L[n++] = k;
    for (i32 j = 0; j < NP; j++) p[j] = 0; for (i32 w = 0; w < NM; w++) { for (i32 j = W1; j < B1; j++) p[w * NET + j] = (2 * unit(&s) - 1) * sqrt(6.0 / (CI + H)); for (i32 j = W2; j < B2; j++) p[w * NET + j] = (2 * unit(&s) - 1) * 0.1; } for (i32 j = QG; j < QU; j++) p[j] = -2;
    static _Thread_local f64 g[NP], a1[NP], a2[NP]; Sit *T = xm(400 * sizeof *T); Cur q; i64 steps = (i64)n * J->passes, step = 0;
    for (i32 e = 0; e < J->passes; e++) {
        for (i32 i = n - 1; i > 0; i--) { i32 j = (i32)(unit(&s) * (i + 1)), t = L[i]; L[i] = L[j]; L[j] = t; }
        f64 sum = 0; i64 cnt = 0;
        for (i32 i = 0; i < n; i++) {
            memset(g, 0, sizeof g); curves(p, &q); i32 o = sd[L[i]].other, two[2] = {L[i], o >= 0 && sd[o].in ? o : -1};
            for (i32 t = 0; t < 2; t++) if (two[t] >= 0) for (i32 h = 0; h < 3; h++) { const Side *S = &sd[two[t]]; i32 c = S->n[h] > 400 ? 400 : S->n[h]; if (c < 5) continue;
                f64 ll[NZ]; levels(p, &q, &mv[S->start[h]], c, 0, J->sees, T, ll); f64 tot = lse(ll, 1), u = unit(&s), acc = 0; i32 z = 0; for (; z < NZ - 1; z++) { acc += exp(ll[z] - 0.5 * zat(z) * zat(z) - tot); if (acc >= u) break; }
                sum += tot; cnt += c; learn(p, &q, &mv[S->start[h]], c, T, z, J->sees, g); }
            step++; f64 rate = 0.002 * 0.5 * (1 + cos(M_PI * (f64)step / (f64)(steps + 1))), f1 = 1 - pow(0.9, (f64)step), f2 = 1 - pow(0.999, (f64)step);
            for (i32 j = 0; j < NP; j++) { a1[j] = 0.9 * a1[j] + 0.1 * g[j]; a2[j] = 0.999 * a2[j] + 0.001 * g[j] * g[j]; p[j] -= rate * (a1[j] / f1) / (sqrt(a2[j] / f2) + 1e-8); }
        }
        fprintf(stderr, "[%s] pass %d of %d: %d games, log likelihood a move %.4f\n", J->name, e + 1, J->passes, n, sum / (f64)cnt);
    }
    curves(p, &q); f64 in[3] = {0}; i64 c[3] = {0}; for (i32 k = 0; k < ns; k++) if (sd[k].in) for (i32 h = 0; h < 3; h++) for (i32 x = 0; x < sd[k].n[h]; x++) { in[h] += tells(p, &q, &mv[sd[k].start[h] + x], J->sees, NULL); c[h]++; }
    for (i32 h = 0; h < 3; h++) J->M.info[h] = in[h] / (f64)c[h]; memcpy(J->M.magic, "MS4-H", 6); J->M.sees = J->sees + 2 * only_lost; free(T); free(L); return NULL;
}
/* held-out games: one half of a phase's moves places the side, the other half is predicted; the gain over knowing nothing of the side, and how well the halves agree */
static void test(const Job *J) {
    const f64 *p = J->M.p; Cur q; curves(p, &q); static const char *const N[5] = {"opening", "middle", "endgame", "endgame, 10+ points all along", "endgame, close (under 10) all along"};
    for (i32 w = 0; w < 5; w++) { i32 h = w > 2 ? 2 : w, c = 0; f64 gain = 0, raw = 0, sx = 0, sy = 0, xx = 0, yy = 0, xy = 0; i64 m = 0;
        for (i32 k = 0; k < ns; k++) { const Side *S = &sd[k]; if (!S->in || S->fold != J->hold || S->n[h] < MINMV(h)) continue; const Mv *M = &mv[S->start[h]];
            if (w > 2) { i32 d = 0; for (i32 x = 0; x < S->n[h]; x++) d += fabsf(M[x].lead) >= 10; if (w == 3 ? d < S->n[h] : d > 0) continue; }
            f64 a[NZ], b[NZ], t[NZ]; levels(p, &q, M, S->n[h], 1, J->sees, NULL, a); levels(p, &q, M, S->n[h], 2, J->sees, NULL, b); for (i32 i = 0; i < NZ; i++) t[i] = a[i] + b[i];
            f64 n0[NZ] = {0}, P0 = lse(n0, 1), all = lse(t, 1), A = lse(a, 1), B = lse(b, 1); gain += all - A - B + P0; raw += (all - A) + (all - B); m += S->n[h];
            f64 x = mean_of(a, 1, NULL), y = mean_of(b, 1, NULL); sx += x; sy += y; xx += x * x; yy += y * y; xy += x * y; c++; }
        f64 r = (xy / c - sx * sy / c / c) / sqrt((xx / c - sx * sx / c / c) * (yy / c - sy * sy / c / c)); printf("[%s] held out, %-36s %5d sides | the other half, log likelihood a move %.4f | gain from knowing the level, a side %.3f | halves agree %.3f\n", J->name, N[w], c, raw / (f64)m, gain / c, r); }
}
static const f64 CV[8][4] = {{102, .48, .52, 0}, {137, .30, .70, 0}, {169, .30, .70, 0}, {170, 60 / 170., 90 / 170., 20 / 170.}, {190, 60 / 190., 90 / 190., 40 / 190.}, {215, 60 / 215., 90 / 215., 65 / 215.}, {245, .23, .44, .33}, {295, .18, .55, .27}};
static void share(i32 len, bool end, f64 *w) { i32 a = end ? 3 : 0, b = end ? 7 : 2, i = a; while (i < b && len > CV[i + 1][0]) i++; f64 u = i >= b || len <= CV[i][0] ? 0 : (len - CV[i][0]) / (CV[i + 1][0] - CV[i][0]); for (i32 h = 0; h < 3; h++) w[h] = CV[i][h + 1] + (u > 0 ? u * (CV[i + 1][h + 1] - CV[i][h + 1]) : 0); }
/* prior: at grading the pull to the middle is a tenth of the training's, so that a phase that says little is not read as an average one */
static void grade(const Model *M, const char *out, const char *inf) {
    const f64 *p = M->p; Cur q; curves(p, &q); FILE *f = fopen(out, "wb"), *g = inf ? fopen(inf, "wb") : NULL; if (!f || (inf && !g)) die("cannot write", out);
    fputs("file,color,overall,opening,middle,end\n", f); if (g) fputs("file,color,share_opening,share_middle,share_end,trust_opening,trust_middle,trust_end,sd_opening,sd_middle,sd_end\n", g); Sit *T = xm(1000 * sizeof *T);
    for (i32 k = 0; k < ns; k++) { const Side *S = &sd[k]; if (!S->file || !(S->n[0] + S->n[1] + S->n[2])) continue; f64 w[3], z[3], sdv[3], tr[3], o = 0, t = 0; share(S->len, S->n[2] >= MINMV(2), w);
        for (i32 h = 0; h < 3; h++) { z[h] = sdv[h] = tr[h] = NAN; if (S->n[h] < MINMV(h) || S->n[h] > 1000) { w[h] = 0; continue; }
            f64 ll[NZ], s = 0; levels(p, &q, &mv[S->start[h]], S->n[h], 0, M->sees & 1, T, ll); z[h] = mean_of(ll, 0.1, &sdv[h]); for (i32 x = 0; x < S->n[h]; x++) s += tells(p, &q, &mv[S->start[h] + x], M->sees & 1, NULL); tr[h] = s / S->n[h] / M->info[h]; w[h] *= tr[h]; o += w[h] * z[h]; t += w[h]; }
        fprintf(f, "%s,%c,", S->file, S->color); if (S->n[0] >= MINMV(0) && S->n[1] >= MINMV(1)) fprintf(f, "%.4f", o / t);
        for (i32 h = 0; h < 3; h++) { fputc(',', f); if (S->n[h] >= MINMV(h)) fprintf(f, "%.4f", z[h]); } fputc('\n', f);
        if (g) { fprintf(g, "%s,%c", S->file, S->color); for (i32 h = 0; h < 3; h++) fprintf(g, ",%.3f", w[h] / t); for (i32 h = 0; h < 3; h++) fprintf(g, ",%.3f", tr[h]); for (i32 h = 0; h < 3; h++) fprintf(g, ",%.3f", sdv[h]); fputc('\n', g); } }
    fclose(f); if (g) fclose(g); free(T);
}
static void by_lead(const Model *M, const char *path) {
    static const f64 E[8] = {-30, -20, -10, -3, 3, 10, 20, 30}; static f64 s[3][9][NM + 1]; static i64 n[3][9]; Cur q; curves(M->p, &q);
    for (i32 k = 0; k < ns; k++) if (sd[k].in) for (i32 h = 0; h < 3; h++) for (i32 x = 0; x < sd[k].n[h]; x++) { const Mv *m = &mv[sd[k].start[h] + x]; i32 b = 0; while (b < 8 && m->lead > E[b]) b++; f64 e[NM]; s[h][b][NM] += tells(M->p, &q, m, M->sees & 1, e); for (i32 j = 0; j < NM; j++) s[h][b][j] += e[j]; n[h][b]++; }
    FILE *f = fopen(path, "wb"); fputs("phase,lead_from,moves,all", f); fputs(",points,winrate,place", f); fputc('\n', f);
    for (i32 h = 0; h < 3; h++) for (i32 b = 0; b < 9; b++) { fprintf(f, "%d,%g,%lld,%.5f", h, b ? E[b - 1] : -99, (long long)n[h][b], n[h][b] ? s[h][b][NM] / (f64)n[h][b] : 0); for (i32 j = 0; j < NM; j++) fprintf(f, ",%.5f", n[h][b] ? s[h][b][j] / (f64)n[h][b] : 0); fputc('\n', f); } fclose(f);
}
/* every move's log likelihood per reading (points, win rate, ranking, profiles) at a few levels */
static void explain(const Model *M, const char *out) { const f64 *p = M->p; Cur q; curves(p, &q); FILE *f = fopen(out, "wb"); if (!f) die("cannot write", out); Sit t; fputs("file,color,phase,i,lead,number,o_points,o_winrate,o_place,reading", f); for (i32 z = 30; z <= 90; z += 2) fprintf(f, ",%.1f", zat(z)); fputc('\n', f);
    for (i32 k = 0; k < ns; k++) for (i32 h = 0; h < 3; h++) for (i32 x = 0; x < sd[k].n[h]; x++) { const Mv *m = &mv[sd[k].start[h] + x]; situation(p, m, &t, M->sees & 1);
        for (i32 w = 0; w < 4; w++) { fprintf(f, "%s,%c,%d,%d,%.1f,%.0f,%d,%d,%d,%d", sd[k].file, sd[k].color, h, x, m->lead, (m->c[3] * M->sc[3] + M->mc[3]) * 300 + 1, m->o[0], m->o[1], m->o[2], w);
            for (i32 z = 30; z <= 90; z += 2) { f64 s = 0; if (w < 3) { if (READ(m, w)) for (i32 i = 0; i < OF[w + 1] - OF[w] && i <= m->o[w]; i++) { f64 l = STOP(&t, w, i) + SLOPE(&t, w, i) * q.G[z][OF[w] + i]; s += log(sig(i == m->o[w] ? l : -l)); } } else if (m->human) s = log((1 - q.uf[z]) * m->pr[q.ul[z]] + q.uf[z] * m->pr[q.ul[z] + 1]); fprintf(f, ",%.4f", s); } fputc('\n', f); } }
    fclose(f); }
int main(int c, char **v) {
    if (c >= 6 && !strcmp(v[1], "grade")) { static Model M; FILE *f = fopen(v[2], "rb"); if (!f || fread(&M, sizeof M, 1, f) != 1 || strcmp(M.magic, "MS4-H")) die("not an MS4 model", v[2]); fclose(f); only_lost = M.sees & 2; load(v[3], atoi(v[4])); standardise(&M, false); grade(&M, v[5], c > 6 ? v[6] : NULL); if (c > 7) explain(&M, v[7]); return 0; }
    if (c < 7 || strcmp(v[1], "train")) die("usage: train OUTDIR MOVES STRIDE LABELS FOLDS [passes] | grade MODEL MOVES STRIDE OUT [INFO]", NULL);
    only_lost = getenv("MS4_RANKING") && !strcmp(getenv("MS4_RANKING"), "lost"); load(v[3], atoi(v[4])); char line[4096], path[4096];
    i32 hs = 1; while (hs < ns * 4) hs *= 2; i32 *h = xm((size_t)hs * 4); memset(h, -1, (size_t)hs * 4);
    #define HASH(F, K) u64 x_ = 1469598103934665603ULL; for (const char *c_ = F; *c_; c_++) x_ = (x_ ^ (u64)(unsigned char)*c_) * 1099511628211ULL; x_ = (x_ ^ (u64)(K)) * 1099511628211ULL; i32 i_ = (i32)(x_ >> 20 & (u64)(hs - 1));
    for (i32 k = 0; k < ns; k++) if (sd[k].file) { HASH(sd[k].file, sd[k].color) while (h[i_] >= 0) i_ = (i_ + 1) & (hs - 1); h[i_] = k; }
    for (i32 w = 0; w < 2; w++) { FILE *f = fopen(v[5 + w], "rb"); if (!f) die("cannot read", v[5 + w]); i32 n = 0;
        while (fgets(line, sizeof line, f)) { char *a = strtok(line, ",\r\n"), *b = strtok(NULL, ",\r\n"), *d = strtok(NULL, ",\r\n"); if (!b || !d || (*b != 'B' && *b != 'W')) continue;
            HASH(a, *b) while (h[i_] >= 0 && (strcmp(sd[h[i_]].file, a) || sd[h[i_]].color != *b)) i_ = (i_ + 1) & (hs - 1); if (h[i_] < 0) continue; Side *S = &sd[h[i_]]; n++;
            if (!w) S->in = true; else { u64 y = 14695981039346656037ULL; for (char *z = d; *z; z++) y = (y ^ (u64)(unsigned char)*z) * 1099511628211ULL; S->fold = (i32)((y >> 33) % 5); } }
        fclose(f); fprintf(stderr, "%s: %d sides\n", w ? "players (the held-out test only)" : "in the training", n); }
    static Job J[4]; i32 P = c > 7 ? atoi(v[7]) : 12; standardise(&J[0].M, true); check(); for (i32 i = 1; i < 4; i++) J[i].M = J[0].M;
    J[0].name = "final"; J[0].sees = true; J[0].hold = -9; J[0].seed = 1; J[1].name = "second"; J[1].sees = true; J[1].hold = -9; J[1].seed = 2; J[2].name = "test"; J[2].sees = true; J[2].hold = 0; J[2].seed = 3; J[3].name = "test without the lead"; J[3].hold = 0; J[3].seed = 3;
    pthread_t th[4]; for (i32 i = 0; i < 4; i++) { J[i].passes = P; pthread_create(&th[i], NULL, train, &J[i]); } for (i32 i = 0; i < 4; i++) pthread_join(th[i], NULL);
    test(&J[2]); test(&J[3]); static const char *const fn[4] = {"model.bin", "second.bin", "test.bin", "test_plain.bin"};
    for (i32 i = 0; i < 4; i++) { snprintf(path, sizeof path, "%s/%s", v[2], fn[i]); FILE *f = fopen(path, "wb"); if (!f || fwrite(&J[i].M, sizeof(Model), 1, f) != 1 || fclose(f)) die("cannot write", path); }
    snprintf(path, sizeof path, "%s/by_lead.csv", v[2]); by_lead(&J[0].M, path); snprintf(path, sizeof path, "%s/grades.csv", v[2]); char p2[4096]; snprintf(p2, sizeof p2, "%s/shares.csv", v[2]); grade(&J[0].M, path, p2); snprintf(path, sizeof path, "%s/second.csv", v[2]); grade(&J[1].M, path, NULL); return 0;
}
