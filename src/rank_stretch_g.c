/* rank_stretch_g.c: rank_stretch.c (MS7-S-0QP, frozen: its file is not changed) with two more commands, for grading a
 * run of moves the way a phase is graded: from every stretch inside it (2026-12-24). Nothing of the model is changed.
 *   rank_stretch_g group MODEL MOVES STRIDE STRETCHES.csv OUT.csv        each listed run (file,color,from,to) graded from every
 *                                                                        stretch inside it: file,color,from,to,moves,phase,place
 *   rank_stretch_g groupbars MODEL MOVES STRIDE LABELS.csv OUT.csv K OF  for the bars of such runs: from every listed side, one run
 *                                                                        of each length (5 to 80 moves) around each phase:
 *                                                                        declared,phase,moves,place. K OF: this share of the sides
 * The phase of a run is that of its middle move.
 *
 * rank_stretch.c: rank_marks.c (MS6-S-0QP) made to learn and to grade by stretches (2026-12-24).
 *
 * A stretch is a run of one side's moves in a row, of any length: from one move to all of them, at every place.
 * Learning: every lesson is one stretch drawn from all the stretches of a side's moves (every start, every length, each as
 * likely as another), whose place has to tell the marks of that side's other moves in the same game. Five moves at least are
 * left to tell, so the longest lesson is all of a side's moves but five.
 * Grading: every stretch of the moves is placed: N of one move, N-1 of two, ... one of all N. For each length, a move's value is
 * the average place of the stretches of that length it lies in, and the length's grade is the average over the moves: every
 * move counts the same. The grade is the average over the lengths. A phase is graded from its own moves. The overall is the
 * phases by the curve of the game's length; an endgame under 20 moves has no grade of its own, and its moves are read
 * together with the middle game's for the overall only.
 *   rank_stretch train OUT MOVES STRIDE LABELS PASSES | grade MODEL GAMES STRIDE CSV
 *   rank_stretch whole MODEL GAMES STRIDE CSV                     every stretch of all of a side's moves, no phases: file,color,moves,place
 *   rank_stretch cuts MODEL GAMES STRIDE CSV                      every stretch behind the overall: file,color,from,to,moves,place
 *   rank_stretch stretch MODEL MOVES STRIDE STRETCHES.csv OUT.csv any run of moves (file,color,from,to) placed as one stretch
 *
 * The model is three trainings from different starts, averaged (two trainings alone read the kyu range a little differently:
 * the steadiness rule broke at 0.54 to 0.59 ranks in the endgame). The second grades are three other trainings.
 *
 * The marks and the model are those of rank_marks.c:
 *
 * No rank, result, name or server is read. Every move of a side is marked: blue (KataGo's first choice), best (as good:
 * at most 0.1 points lost), or one of three other choices; and, when not best, one of six sizes of points lost
 * (0.5 / 1.5 / 3 / 6 / 12) and one of six sizes of win rate lost (1 / 3 / 6 / 12 / 24 %): Hawk Eye's sizes.
 *
 * A group of moves (a phase, a stretch, half a game) is placed on one scale, z, from
 *   - every move's own grade, which depends on its marks and on the position it was played in (phase, win rate, lead,
 *     turn, how obvious the move is), averaged with a weight that depends on the position alone;
 *   - the group's totals: the shares of every mark, the losses, the largest losses, the mistake pairs, the hard and the
 *     obvious positions, read through a part that can only go up when a total gets better;
 *   - what the group was like (its length, how much of it was undecided, the human profiles), which the losses cannot change.
 * So a group in which a loss is made smaller or taken away is never placed lower: by construction, not by a check.
 *
 * Self-learning: z of one part of a side's moves has to predict the marks of that side's other moves in the same game
 * (given their positions). Nothing else is taught.
 *
 *   rank_marks train OUT MOVES STRIDE LABELS PASSES    LABELS only lists the sides (file,color); its rank column is not read
 *   rank_marks grade MODEL GAMES STRIDE CSV            file,color,overall,opening,middle,endgame
 *   rank_marks halves MODEL GAMES STRIDE CSV           the overall from every other move, twice: how far one game's grade is known
 *   rank_marks gradcheck MOVES STRIDE
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <pthread.h>
typedef double f64; typedef float f32; typedef int32_t i32; typedef uint64_t u64;
#define NS 11
#define H1 16
#define NO 16
#define NF 25
#define NC 11
#define HC 8
#define NJ 8
#define HD 32
#define ND 41
#define NT 48
enum { oW1 = 0, oB1 = oW1 + H1 * NS, oW2 = oB1 + H1, oB2 = oW2 + NO * H1, oQ = oB2 + NO, oP = oQ + NJ * NF, oU = oP + NJ, oUB = oU + HC * NC, oV = oUB + HC, oVB = oV + NJ * HC,
       oGW = oVB + NJ, oGB = oGW + HC, oD1 = oGB + 1, oDB1 = oD1 + HD * (NS + 1), oD2 = oDB1 + HD, oDB2 = oD2 + ND * HD, NP = oDB2 + ND };
typedef struct { f32 sit[NS], ep, ew, vis, place, hum, h9; int16_t turn; uint8_t ch, pc, wc, open, hard, obv, ph; } Mv;
#define NK 3
/* the model: NK trainings from different starts, averaged. Each start's places are first put on a common footing: less its mean, over its spread, both taken over the training sides (every side's moves as one stretch) */
typedef struct { char magic[8]; f64 mu[NK], sd[NK], p[NK][NP]; } Model;
static void die(const char *a, const char *b) { fprintf(stderr, "%s %s\n", a, b); exit(1); }
static _Thread_local u64 rs; static u64 rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static f64 ru(void) { return (f64)(rnd() >> 11) * (1.0 / 9007199254740992.0); }
static f64 rn(void) { f64 a = ru(), b = ru(); return sqrt(-2 * log(a + 1e-300)) * cos(6.283185307179586 * b); }
static f64 sp(f64 x) { return x > 30 ? x : log1p(exp(x)); }
static f64 sg(f64 x) { return 1 / (1 + exp(-x)); }
/* ---- a map from text to a number */
typedef struct { char **k; i32 *v; i32 cap; } Map;
static u64 fnv(const char *s) { u64 h = 1469598103934665603ULL; while (*s) { h ^= (unsigned char)*s++; h *= 1099511628211ULL; } return h; }
static void map_init(Map *m, i32 n) { m->cap = 1; while (m->cap < n * 2 + 16) m->cap <<= 1; m->k = calloc(m->cap, sizeof(char *)); m->v = calloc(m->cap, sizeof(i32)); }
static i32 *map_at(Map *m, const char *s, bool add) { u64 i = fnv(s) & (u64)(m->cap - 1); while (m->k[i]) { if (!strcmp(m->k[i], s)) return &m->v[i]; i = (i + 1) & (u64)(m->cap - 1); } if (!add) return NULL; m->k[i] = strdup(s); return &m->v[i]; }
/* ---- the moves */
static const f64 PT[5] = {.5, 1.5, 3, 6, 12}, WT[5] = {.01, .03, .06, .12, .24};
static f32 fin(f32 x) { return isfinite(x) ? x : 0; }
static void conv(const f32 *a, Mv *m) {
    f64 pts = expm1(fin(a[2])), wr = fin(a[3]), w = fin(a[11]), ld = fin(a[10]), p9 = fin(a[30]); if (ld > 1.5) ld = 1.5; if (ld < -1.5) ld = -1.5; if (w < 0) w = 0; if (w > 1) w = 1;
    i32 ph = (i32)a[1]; if (ph < 0 || ph > 2) ph = 1; bool blue = a[4] > .5, best = !blue && pts <= .1, hp = a[31] > .5, no = a[8] > .5;
    m->ph = (uint8_t)ph; f32 *s = m->sit; s[0] = ph == 0; s[1] = ph == 1; s[2] = ph == 2; s[3] = (f32)w; s[4] = (f32)fabs(2 * w - 1); s[5] = (f32)ld; s[6] = (f32)fabs(ld); s[7] = fin(a[12]); s[8] = (f32)p9; s[9] = fin(a[9]) / 3; s[10] = hp;
    m->ch = blue ? 0 : best ? 1 : no ? 4 : fin(a[7]) * 20 < 5.5 ? 2 : 3; m->ep = blue || best ? 0 : (f32)pts; m->ew = blue || best ? 0 : (f32)(wr > 0 ? wr : 0);
    m->pc = m->wc = 0; if (m->ch >= 2) { m->pc = m->wc = 1; for (i32 k = 0; k < 5; k++) { if (m->ep >= PT[k]) m->pc++; if (m->ew >= WT[k]) m->wc++; } }
    m->open = w >= .1 && w <= .9; m->hard = hp && p9 < .5; m->obv = hp && p9 >= .8; m->vis = fin(a[6]); m->place = no ? 1 : fin(a[7]); m->hum = hp ? fin(a[29]) - fin(a[13]) : 0; m->h9 = hp ? fin(a[29]) : 0; m->turn = (int16_t)(lround(fin(a[12]) * 300) + 1);
}
typedef struct { i32 np, maxn; char **file; char *col; i32 *off, *cnt, *len; Mv *mv; } Tab;
static int byturn(const void *a, const void *b) { return ((const Mv *)a)->turn - ((const Mv *)b)->turn; }
static void load(const char *path, i32 st, Tab *T) {
    char q[4096], line[8192]; snprintf(q, sizeof q, "%s.players.csv", path); FILE *f = fopen(q, "rb"); if (!f) die("cannot read", q);
    i32 cap = 1024; T->np = 0; T->file = calloc(cap, sizeof(char *)); T->col = calloc(cap, 1); if (!fgets(line, sizeof line, f)) die("empty", q);
    while (fgets(line, sizeof line, f)) { char *a = strchr(line, ','); if (!a) continue; *a++ = 0; char *b = strchr(a, ','); if (!b) continue; *b++ = 0; i32 i = atoi(line); if (i < 0) continue;
        while (i >= cap) { T->file = realloc(T->file, 2 * cap * sizeof(char *)); T->col = realloc(T->col, 2 * cap); memset(T->file + cap, 0, cap * sizeof(char *)); memset(T->col + cap, 0, cap); cap *= 2; }
        T->file[i] = strdup(a); T->col[i] = *b; if (i >= T->np) T->np = i + 1; }
    fclose(f); i32 np = T->np; T->off = calloc(np + 1, sizeof(i32)); T->cnt = calloc(np, sizeof(i32)); T->len = calloc(np, sizeof(i32)); i32 *fill = calloc(np, sizeof(i32));
    if (!(f = fopen(path, "rb"))) die("cannot read", path); size_t n, CH = 16384; f32 *buf = malloc(CH * st * sizeof(f32)); u64 rows = 0;
    while ((n = fread(buf, st * sizeof(f32), CH, f)) > 0) for (size_t r = 0; r < n; r++) { i32 p = (i32)buf[r * st]; if (p >= 0 && p < np) { T->cnt[p]++; rows++; } }
    for (i32 p = 0; p < np; p++) { T->off[p + 1] = T->off[p] + T->cnt[p]; if (T->cnt[p] > T->maxn) T->maxn = T->cnt[p]; }
    T->mv = malloc((rows + 1) * sizeof(Mv)); if (!T->mv) die("no memory for", path); rewind(f);
    while ((n = fread(buf, st * sizeof(f32), CH, f)) > 0) for (size_t r = 0; r < n; r++) { i32 p = (i32)buf[r * st]; if (p >= 0 && p < np) conv(buf + r * st, T->mv + T->off[p] + fill[p]++); }
    fclose(f); free(buf); free(fill); Map G; map_init(&G, np);
    for (i32 p = 0; p < np; p++) { Mv *m = T->mv + T->off[p]; i32 c = T->cnt[p]; bool ok = true; for (i32 i = 1; i < c; i++) if (m[i].turn < m[i - 1].turn) ok = false; if (!ok) qsort(m, c, sizeof(Mv), byturn);
        if (T->file[p] && c) { i32 *v = map_at(&G, T->file[p], true); if (m[c - 1].turn > *v) *v = m[c - 1].turn; } }
    for (i32 p = 0; p < np; p++) if (T->file[p] && T->cnt[p]) T->len[p] = *map_at(&G, T->file[p], false);
}
/* ---- a group of moves -> its place z */
typedef struct { f64 *h, *o, *s, *w; f64 D, zm, F[NF], C[NC], hc[HC], t[NJ], z; } Enc;
static void enc_new(Enc *E, i32 n) { E->h = malloc(sizeof(f64) * n * H1); E->o = malloc(sizeof(f64) * n * NO); E->s = malloc(sizeof(f64) * n); E->w = malloc(sizeof(f64) * n); }
static void enc_fwd(const f64 *p, const Mv **A, i32 n, Enc *E) {
    f64 N = 0, D = 0, blue = 0, bb = 0, ge[5] = {0}, we[5] = {0}, sep = 0, sew = 0, mep = 0, mew = 0, pr[3] = {0}, clean = 0, hblue = 0, hbest = 0, obest = 0, opbest = 0, opep = 0, vis = 0, pl = 0, hum = 0, h9 = 0, phc[3] = {0}; i32 no = 0, nh = 0, nv = 0;
    for (i32 m = 0; m < n; m++) { const Mv *v = A[m]; f64 *h = E->h + m * H1, *o = E->o + m * NO;
        for (i32 i = 0; i < H1; i++) { f64 a = p[oB1 + i]; const f64 *w = p + oW1 + i * NS; for (i32 k = 0; k < NS; k++) a += w[k] * v->sit[k]; h[i] = tanh(a); }
        for (i32 i = 0; i < NO; i++) { f64 a = p[oB2 + i]; const f64 *w = p + oW2 + i * H1; for (i32 k = 0; k < H1; k++) a += w[k] * h[k]; o[i] = a; }
        f64 s; if (v->ch == 0) s = o[0]; else if (v->ch == 1) s = o[1]; else { s = o[1] - sp(o[v->ch]); for (i32 k = 2; k <= v->pc; k++) s -= sp(o[3 + k]); for (i32 k = 2; k <= v->wc; k++) s -= sp(o[8 + k]); }
        f64 w = sp(o[15]) + .05; E->s[m] = s; E->w[m] = w; N += w * s; D += w;
        bool b = v->ch < 2; f64 ep = v->ep, ew = v->ew, e8 = ep < 8 ? ep : 8; blue += v->ch == 0; bb += b; for (i32 k = 0; k < 5; k++) { ge[k] += ep >= PT[k]; if (v->open) we[k] += ew >= WT[k]; }
        sep += e8; if (ep > mep) mep = ep; if (ew > mew) mew = ew; pr[0] += ep >= .5 && ew >= .01; pr[1] += ep >= 1.5 && ew >= .03; pr[2] += ep >= 3 && ew >= .06; clean += ep < .5 && ew < .01;
        if (v->open) { no++; sew += ew; opbest += b; opep += e8; } if (v->hard) { nh++; hblue += v->ch == 0; hbest += b; } if (v->obv) { nv++; obest += b; }
        vis += v->vis; pl += v->place; hum += v->hum; h9 += v->h9; phc[v->ph]++; }
    f64 *F = E->F, *C = E->C, q = 1.0 / n, qo = 1.0 / (no + 5), qh = 1.0 / (nh + 5), qv = 1.0 / (nv + 5); E->D = D; E->zm = N / D;
    F[0] = 3 * blue * q; F[1] = 3 * bb * q; for (i32 k = 0; k < 5; k++) { F[2 + k] = -3 * ge[k] * q; F[7 + k] = -3 * we[k] * qo; } F[12] = -sep * q; F[13] = -20 * sew * qo; F[14] = -(mep < 30 ? mep : 30) / 10; F[15] = -2 * mew;
    for (i32 k = 0; k < 3; k++) F[16 + k] = -3 * pr[k] * q; F[19] = 3 * clean * q; F[20] = 3 * hblue * qh; F[21] = 3 * hbest * qh; F[22] = 3 * obest * qv; F[23] = 3 * opbest * qo; F[24] = -opep * qo;
    C[0] = log((f64)n) / 5; C[1] = no * q; C[2] = nh * q; C[3] = nv * q; C[4] = vis * q; C[5] = pl * q; C[6] = hum * q; C[7] = h9 * q; C[8] = phc[0] * q; C[9] = phc[1] * q; C[10] = phc[2] * q;
    f64 T = 0, g = p[oGB]; for (i32 i = 0; i < HC; i++) { f64 a = p[oUB + i]; for (i32 k = 0; k < NC; k++) a += p[oU + i * NC + k] * C[k]; E->hc[i] = tanh(a); g += p[oGW + i] * E->hc[i]; }
    for (i32 j = 0; j < NJ; j++) { f64 u = p[oVB + j]; for (i32 i = 0; i < HC; i++) u += p[oV + j * HC + i] * E->hc[i]; for (i32 k = 0; k < NF; k++) u += sp(p[oQ + j * NF + k]) * F[k]; E->t[j] = tanh(u); T += sp(p[oP + j]) * E->t[j]; }
    E->z = E->zm + T + g;
}
static void enc_bwd(const f64 *p, const Mv **A, i32 n, const Enc *E, f64 dz, f64 *g) {
    f64 dhc[HC]; for (i32 i = 0; i < HC; i++) { dhc[i] = dz * p[oGW + i]; g[oGW + i] += dz * E->hc[i]; } g[oGB] += dz;
    for (i32 j = 0; j < NJ; j++) { g[oP + j] += dz * sg(p[oP + j]) * E->t[j]; f64 du = dz * sp(p[oP + j]) * (1 - E->t[j] * E->t[j]); g[oVB + j] += du;
        for (i32 k = 0; k < NF; k++) g[oQ + j * NF + k] += du * sg(p[oQ + j * NF + k]) * E->F[k]; for (i32 i = 0; i < HC; i++) { g[oV + j * HC + i] += du * E->hc[i]; dhc[i] += du * p[oV + j * HC + i]; } }
    for (i32 i = 0; i < HC; i++) { f64 d = dhc[i] * (1 - E->hc[i] * E->hc[i]); g[oUB + i] += d; for (i32 k = 0; k < NC; k++) g[oU + i * NC + k] += d * E->C[k]; }
    for (i32 m = 0; m < n; m++) { const Mv *v = A[m]; const f64 *h = E->h + m * H1, *o = E->o + m * NO; f64 ds = dz * E->w[m] / E->D, dw = dz * (E->s[m] - E->zm) / E->D, d[NO] = {0};
        if (v->ch == 0) d[0] = ds; else { d[1] = ds; if (v->ch >= 2) { d[v->ch] = -ds * sg(o[v->ch]); for (i32 k = 2; k <= v->pc; k++) d[3 + k] = -ds * sg(o[3 + k]); for (i32 k = 2; k <= v->wc; k++) d[8 + k] = -ds * sg(o[8 + k]); } }
        d[15] = dw * sg(o[15]); f64 dh[H1] = {0};
        for (i32 i = 0; i < NO; i++) if (d[i] != 0) { g[oB2 + i] += d[i]; for (i32 k = 0; k < H1; k++) { g[oW2 + i * H1 + k] += d[i] * h[k]; dh[k] += d[i] * p[oW2 + i * H1 + k]; } }
        for (i32 i = 0; i < H1; i++) { f64 e = dh[i] * (1 - h[i] * h[i]); g[oB1 + i] += e; for (i32 k = 0; k < NS; k++) g[oW1 + i * NS + k] += e * v->sit[k]; } }
}
/* ---- how well z tells the marks of other moves: the loss, and its slope when g is given */
static f64 lse(const f64 *x, i32 n) { f64 m = x[0]; for (i32 i = 1; i < n; i++) if (x[i] > m) m = x[i]; f64 s = 0; for (i32 i = 0; i < n; i++) s += exp(x[i] - m); return m + log(s); }
static f64 dec(const f64 *p, f64 z, const Mv **B, i32 nb, f64 *g, f64 *dzo) {
    f64 L = 0, dz = 0, sc = 1.0 / nb;
    for (i32 t = 0; t < nb; t++) { const Mv *m = B[t]; f64 in[NS + 1], hd[HD], lg[ND], dl[ND] = {0}; in[0] = z; for (i32 k = 0; k < NS; k++) in[k + 1] = m->sit[k];
        for (i32 h = 0; h < HD; h++) { f64 a = p[oDB1 + h]; const f64 *w = p + oD1 + h * (NS + 1); for (i32 k = 0; k <= NS; k++) a += w[k] * in[k]; hd[h] = tanh(a); }
        for (i32 o = 0; o < ND; o++) { f64 a = p[oDB2 + o]; const f64 *w = p + oD2 + o * HD; for (i32 h = 0; h < HD; h++) a += w[h] * hd[h]; lg[o] = a; }
        f64 l1 = lse(lg, 5); L += l1 - lg[m->ch]; for (i32 i = 0; i < 5; i++) dl[i] = exp(lg[i] - l1) - (i == m->ch);
        if (m->ch >= 2) { i32 y = 5 + (m->pc - 1) * 6 + (m->wc - 1); f64 l2 = lse(lg + 5, 36); L += l2 - lg[y]; for (i32 i = 5; i < ND; i++) dl[i] = exp(lg[i] - l2) - (i == y); }
        if (g) { f64 dh[HD] = {0}; for (i32 o = 0; o < ND; o++) if (dl[o] != 0) { g[oDB2 + o] += sc * dl[o]; for (i32 h = 0; h < HD; h++) { g[oD2 + o * HD + h] += sc * dl[o] * hd[h]; dh[h] += dl[o] * p[oD2 + o * HD + h]; } }
            for (i32 h = 0; h < HD; h++) { f64 d = sc * dh[h] * (1 - hd[h] * hd[h]); g[oDB1 + h] += d; for (i32 k = 0; k <= NS; k++) g[oD1 + h * (NS + 1) + k] += d * in[k]; dz += d * p[oD1 + h * (NS + 1)]; } } }
    if (dzo) *dzo = dz; return L * sc;
}
static f64 lossgrad(const f64 *p, const Mv **A, i32 na, const Mv **B, i32 nb, f64 *g, Enc *E) { enc_fwd(p, A, na, E); f64 dz, L = dec(p, E->z, B, nb, g, &dz); if (g) enc_bwd(p, A, na, E, dz, g); return L; }
/* ---- one lesson: one of all the stretches of a side's moves, and others of its moves to tell */
static bool pick(const Tab *T, i32 pl, const Mv **A, i32 *na, const Mv **B, i32 *nb) {
    const Mv *m = T->mv + T->off[pl]; i32 n = T->cnt[pl], L = 1; *na = *nb = 0; if (n < 10) return false;
    int64_t u = (int64_t)(rnd() % (u64)((int64_t)n * (n + 1) / 2)); while (L < n && u >= n - L + 1) { u -= n - L + 1; L++; } if (L > n - 5) L = n - 5;
    i32 a = (i32)(rnd() % (u64)(n - L + 1)); for (i32 i = 0; i < n; i++) if (i >= a && i < a + L) A[(*na)++] = m + i; else B[(*nb)++] = m + i;
    if (*nb > NT) { for (i32 i = 0; i < NT; i++) { i32 j = i + (i32)(rnd() % (u64)(*nb - i)); const Mv *x = B[i]; B[i] = B[j]; B[j] = x; } *nb = NT; }
    return *nb >= 5;
}
static void start(f64 *p, u64 seed) {
    rs = 0x9E3779B97F4A7C15ULL ^ (seed * 0xD1B54A32D192ED03ULL); for (i32 i = 0; i < 20; i++) rnd(); memset(p, 0, sizeof(f64) * NP);
    for (i32 i = 0; i < H1 * NS; i++) p[oW1 + i] = .3 * rn(); for (i32 i = 0; i < NO * H1; i++) p[oW2 + i] = .2 * rn(); p[oB2] = p[oB2 + 1] = .5; for (i32 i = 2; i < 15; i++) p[oB2 + i] = -1;
    for (i32 i = 0; i < NJ * NF; i++) p[oQ + i] = -1 + .3 * rn(); for (i32 i = 0; i < NJ; i++) p[oP + i] = -1; for (i32 i = 0; i < HC * NC; i++) p[oU + i] = .3 * rn(); for (i32 i = 0; i < NJ * HC; i++) p[oV + i] = .3 * rn();
    for (i32 i = 0; i < HC; i++) p[oGW + i] = .1 * rn(); for (i32 i = 0; i < HD * (NS + 1); i++) p[oD1 + i] = .2 * rn(); for (i32 i = 0; i < ND * HD; i++) p[oD2 + i] = .2 * rn();
}
static void fit(const Tab *T, const char *use, const char *held, i32 passes, u64 seed, f64 *p) {
    start(p, seed); i32 ns = 0, *ord = malloc(sizeof(i32) * T->np); for (i32 i = 0; i < T->np; i++) if (use[i] && !held[i]) ord[ns++] = i; if (!ns) die("no side to learn from", "");
    const Mv **A = malloc(sizeof(Mv *) * T->maxn), **B = malloc(sizeof(Mv *) * T->maxn); Enc E; enc_new(&E, T->maxn);
    f64 *pa = calloc(NP, sizeof(f64)); u64 nav = 0; /* the model is the average of its numbers over the last three tenths of the steps: less of one start's chance in it */
    f64 *g = calloc(NP, sizeof(f64)), *am = calloc(NP, sizeof(f64)), *av = calloc(NP, sizeof(f64)); u64 steps = ((u64)ns * passes + 31) / 32, step = 0; i32 inb = 0;
    for (i32 e = 0; e < passes; e++) { for (i32 i = ns - 1; i > 0; i--) { i32 j = (i32)(rnd() % (u64)(i + 1)), x = ord[i]; ord[i] = ord[j]; ord[j] = x; } f64 tot = 0; i32 c = 0;
        for (i32 k = 0; k < ns; k++) { i32 na, nb; if (pick(T, ord[k], A, &na, B, &nb)) { tot += lossgrad(p, A, na, B, nb, g, &E); c++; inb++; }
            if (inb == 32 || (k == ns - 1 && inb)) { f64 nn = 0; for (i32 i = 0; i < NP; i++) { g[i] /= inb; nn += g[i] * g[i]; } nn = sqrt(nn); f64 cl = nn > 5 ? 5 / nn : 1; step++;
                f64 lr = 2e-3 * (1 - .98 * (f64)step / (f64)(steps + 1)), c1 = 1 - pow(.9, (f64)step), c2 = 1 - pow(.999, (f64)step);
                for (i32 i = 0; i < NP; i++) { f64 x = g[i] * cl; am[i] = .9 * am[i] + .1 * x; av[i] = .999 * av[i] + .001 * x * x; p[i] -= lr * (am[i] / c1) / (sqrt(av[i] / c2) + 1e-8); g[i] = 0; } inb = 0; if (step * 10 > steps * 7) { nav++; for (i32 i = 0; i < NP; i++) pa[i] += (p[i] - pa[i]) / (f64)nav; } } }
        printf("[start %d] pass %d of %d: %d lessons, loss a move %.4f\n", (int)seed, e + 1, passes, c, c ? tot / c : 0); fflush(stdout); }
    if (nav) memcpy(p, pa, sizeof(f64) * NP); free(pa);
    /* the sides kept out: the side's moves cut into stretches of 10; one stretch tells the rest, and every other stretch against the others */
    f64 la = 0, l0 = 0, sx = 0, sy = 0, xx = 0, yy = 0, xy = 0, sz = 0; i32 c = 0, cz = 0;
    for (i32 round = 0; round < 2; round++) { f64 mz = cz ? sz / cz : 0; for (i32 pl = 0; pl < T->np; pl++) if (use[pl] && held[pl]) { const Mv *m = T->mv + T->off[pl]; i32 n = T->cnt[pl], k = n / 10; if (k < 4) continue; f64 e[2] = {0, 0}; i32 ne[2] = {0, 0};
            for (i32 j = 0; j < k; j++) { i32 a = (i32)((int64_t)j * n / k), b = (i32)((int64_t)(j + 1) * n / k), na = 0, nb = 0; for (i32 i = 0; i < n; i++) if (i >= a && i < b) A[na++] = m + i; else if (j == k / 2) B[nb++] = m + i;
                if (round == 0) { enc_fwd(p, A, na, &E); e[j & 1] += E.z; ne[j & 1]++; sz += E.z; cz++; if (j == k / 2) la += dec(p, E.z, B, nb, NULL, NULL); } else if (j == k / 2) l0 += dec(p, mz, B, nb, NULL, NULL); }
            if (round == 0) { f64 x = e[0] / ne[0], y = e[1] / ne[1]; sx += x; sy += y; xx += x * x; yy += y * y; xy += x * y; c++; } } }
    if (c > 2) { f64 vx = xx / c - sx * sx / c / c, vy = yy / c - sy * sy / c / c, cv = xy / c - sx * sy / c / c;
        printf("[start %d] kept out, %d sides: loss a move %.4f knowing one stretch's place, %.4f not knowing it | every other stretch against the others agree %.3f | spread of a side's average %.3f, half the stretches known to %.3f\n", (int)seed, c, la / c, l0 / c, cv / sqrt(vx * vy), sqrt(vx), sqrt((vx + vy - 2 * cv) / 2)); }
    free(ord); free(g); free(am); free(av); fflush(stdout);
}
/* ---- grades. The overall: the phases weighted by the length of the game (the curve of 2026-12-17) */
static const f64 CV[7][4] = {{102, .48, .52, 0}, {137, .30, .70, 0}, {189, .30, .70, 0}, {190, 60 / 190., 90 / 190., 40 / 190.}, {215, 60 / 215., 90 / 215., 65 / 215.}, {245, .23, .44, .33}, {295, .18, .55, .27}};
static void share(i32 len, bool end, f64 *w) { i32 a = end ? 3 : 0, b = end ? 6 : 2, i = a; while (i < b && len > CV[i + 1][0]) i++; f64 u = i >= b || len <= CV[i][0] ? 0 : (len - CV[i][0]) / (CV[i + 1][0] - CV[i][0]); for (i32 h = 0; h < 3; h++) w[h] = CV[i][h + 1] + (u > 0 ? u * (CV[i + 1][h + 1] - CV[i][h + 1]) : 0); }
/* one stretch placed by the model: the trainings' places, each on the common footing, averaged */
static f64 place(const Model *M, const Mv **L, i32 n, Enc *E) { f64 s = 0; for (i32 k = 0; k < NK; k++) { enc_fwd(M->p[k], L, n, E); s += (E->z - M->mu[k]) / M->sd[k]; } return s / NK; }
/* a list of a side's moves in a row cut into stretches of 10 to 19: written out, to show a game's spread */
static void tile(const Model *M, const Mv **L, i32 n, Enc *E, FILE *o, const char *file, char col) {
    i32 k = n >= 10 ? n / 10 : 1; for (i32 j = 0; j < k; j++) { i32 a = (i32)((int64_t)j * n / k), b = (i32)((int64_t)(j + 1) * n / k); fprintf(o, "%s,%c,%d,%d,%d,%.5f\n", file, col, L[a]->turn, L[b - 1]->turn, b - a, place(M, L + a, b - a, E)); }
}
/* every stretch of a list of moves: Z[a * n + b] is the place of the moves a..b. The sums of enc_fwd, carried from one end to the next */
typedef struct { f64 *Z, *s, *w, *pre, spQ[NJ * NF], spP[NJ]; } All;
static void all_new(All *W, const f64 *p, i32 n) { W->Z = malloc(sizeof(f64) * n * n); W->s = malloc(sizeof(f64) * n); W->w = malloc(sizeof(f64) * n); W->pre = malloc(sizeof(f64) * (n + 1)); for (i32 i = 0; i < NJ * NF; i++) W->spQ[i] = sp(p[oQ + i]); for (i32 j = 0; j < NJ; j++) W->spP[j] = sp(p[oP + j]); }
static void sweep(const f64 *p, const Mv **L, i32 n, Enc *E, All *W) {
    for (i32 m = 0; m < n; m++) { enc_fwd(p, L + m, 1, E); W->s[m] = E->s[0]; W->w[m] = E->w[0]; }
    for (i32 a = 0; a < n; a++) { f64 N = 0, D = 0, blue = 0, bb = 0, ge[5] = {0}, we[5] = {0}, sep = 0, sew = 0, mep = 0, mew = 0, pr[3] = {0}, clean = 0, hblue = 0, hbest = 0, obest = 0, opbest = 0, opep = 0, vis = 0, pl = 0, hum = 0, h9 = 0, phc[3] = {0}; i32 no = 0, nh = 0, nv = 0;
        for (i32 e = a; e < n; e++) { const Mv *v = L[e]; N += W->w[e] * W->s[e]; D += W->w[e];
            bool b = v->ch < 2; f64 ep = v->ep, ew = v->ew, e8 = ep < 8 ? ep : 8; blue += v->ch == 0; bb += b; for (i32 k = 0; k < 5; k++) { ge[k] += ep >= PT[k]; if (v->open) we[k] += ew >= WT[k]; }
            sep += e8; if (ep > mep) mep = ep; if (ew > mew) mew = ew; pr[0] += ep >= .5 && ew >= .01; pr[1] += ep >= 1.5 && ew >= .03; pr[2] += ep >= 3 && ew >= .06; clean += ep < .5 && ew < .01;
            if (v->open) { no++; sew += ew; opbest += b; opep += e8; } if (v->hard) { nh++; hblue += v->ch == 0; hbest += b; } if (v->obv) { nv++; obest += b; }
            vis += v->vis; pl += v->place; hum += v->hum; h9 += v->h9; phc[v->ph]++;
            i32 c = e - a + 1; f64 F[NF], C[NC], hc[HC], q = 1.0 / c, qo = 1.0 / (no + 5), qh = 1.0 / (nh + 5), qv = 1.0 / (nv + 5);
            F[0] = 3 * blue * q; F[1] = 3 * bb * q; for (i32 k = 0; k < 5; k++) { F[2 + k] = -3 * ge[k] * q; F[7 + k] = -3 * we[k] * qo; } F[12] = -sep * q; F[13] = -20 * sew * qo; F[14] = -(mep < 30 ? mep : 30) / 10; F[15] = -2 * mew;
            for (i32 k = 0; k < 3; k++) F[16 + k] = -3 * pr[k] * q;
            F[19] = 3 * clean * q; F[20] = 3 * hblue * qh; F[21] = 3 * hbest * qh; F[22] = 3 * obest * qv; F[23] = 3 * opbest * qo; F[24] = -opep * qo;
            C[0] = log((f64)c) / 5; C[1] = no * q; C[2] = nh * q; C[3] = nv * q; C[4] = vis * q; C[5] = pl * q; C[6] = hum * q; C[7] = h9 * q; C[8] = phc[0] * q; C[9] = phc[1] * q; C[10] = phc[2] * q;
            f64 T = 0, g = p[oGB]; for (i32 i = 0; i < HC; i++) { f64 x = p[oUB + i]; for (i32 k = 0; k < NC; k++) x += p[oU + i * NC + k] * C[k]; hc[i] = tanh(x); g += p[oGW + i] * hc[i]; }
            for (i32 j = 0; j < NJ; j++) { f64 u = p[oVB + j]; for (i32 i = 0; i < HC; i++) u += p[oV + j * HC + i] * hc[i]; for (i32 k = 0; k < NF; k++) u += W->spQ[j * NF + k] * F[k]; T += W->spP[j] * tanh(u); }
            W->Z[a * n + e] = N / D + T + g; } }
}
/* the grade of a list of moves from all its stretches: for each length every move counts the same, and the lengths count the same */
static f64 all1(const f64 *p, const Mv **L, i32 n, Enc *E, All *W) {
    sweep(p, L, n, E, W); f64 tot = 0;
    for (i32 len = 1; len <= n; len++) { i32 k = n - len + 1; W->pre[0] = 0; for (i32 s = 0; s < k; s++) W->pre[s + 1] = W->pre[s] + W->Z[s * n + s + len - 1]; f64 g = 0;
        for (i32 i = 0; i < n; i++) { i32 lo = i - len + 1 > 0 ? i - len + 1 : 0, hi = i < k - 1 ? i : k - 1; g += (W->pre[hi + 1] - W->pre[lo]) / (hi - lo + 1); } tot += g / n; }
    return tot / n;
}
static f64 all(const Model *M, const Mv **L, i32 n, Enc *E, All *W) { f64 s = 0; for (i32 k = 0; k < NK; k++) s += (all1(M->p[k], L, n, E, W + k) - M->mu[k]) / M->sd[k]; return s / NK; }
static All *alls(const Model *M, i32 n) { All *W = malloc(sizeof(All) * NK); for (i32 k = 0; k < NK; k++) all_new(W + k, M->p[k], n); return W; }
/* out: overall, opening, middle, endgame; has: which exist. o: the stretches of 10 to 19 moves are also written */
static void side(const Model *M, const Tab *T, i32 pl, const Mv **A, Enc *E, All *W, f64 *out, bool *has, FILE *o) {
    const Mv *m = T->mv + T->off[pl]; i32 n = T->cnt[pl], c[3] = {0}; for (i32 i = 0; i < n; i++) c[m[i].ph]++; bool e = c[2] >= 20, join = !e && c[2] > 0; f64 mid = 0; const char *f = T->file[pl]; char col = T->col[pl];
    for (i32 h = 0; h < 3; h++) { has[h + 1] = c[h] >= 20; if (!has[h + 1]) continue; i32 na = 0; for (i32 i = 0; i < n; i++) if (m[i].ph == h) A[na++] = m + i; out[h + 1] = all(M, A, na, E, W); if (o && !(h == 1 && join)) tile(M, A, na, E, o, f, col);
        if (h == 1) { mid = out[2]; if (join) { for (i32 i = 0; i < n; i++) if (m[i].ph == 2) A[na++] = m + i; mid = all(M, A, na, E, W); if (o) tile(M, A, na, E, o, f, col); } } }
    has[0] = has[1] && has[2]; if (has[0]) { f64 w[3]; share(T->len[pl], e, w); out[0] = w[0] * out[1] + w[1] * mid + (e ? w[2] * out[3] : 0); }
}
static void grades(const Model *M, const Tab *T, const char *use, const char *out, bool cuts) {
    FILE *f = fopen(out, "wb"); if (!f) die("cannot write", out); fputs(cuts ? "file,color,from,to,moves,place\n" : "file,color,overall,opening,middle,endgame\n", f); const Mv **A = malloc(sizeof(Mv *) * (T->maxn + 1)); Enc E; enc_new(&E, T->maxn + 1); All *W = alls(M, T->maxn + 1);
    for (i32 pl = 0; pl < T->np; pl++) { if (!T->file[pl] || !T->cnt[pl] || (use && !use[pl])) continue; f64 a[4]; bool ha[4]; side(M, T, pl, A, &E, W, a, ha, cuts ? f : NULL); if (cuts) continue;
        fprintf(f, "%s,%c", T->file[pl], T->col[pl]); for (i32 q = 0; q < 4; q++) if (ha[q]) fprintf(f, ",%.5f", a[q]); else fputc(',', f); fputc('\n', f); }
    if (fclose(f)) die("cannot write", out);
}
static void stretch(const Model *M, const Tab *T, const char *in, const char *out) {
    Map P; map_init(&P, T->np); char line[8192], key[8192]; for (i32 pl = 0; pl < T->np; pl++) if (T->file[pl]) { snprintf(key, sizeof key, "%s,%c", T->file[pl], T->col[pl]); *map_at(&P, key, true) = pl + 1; }
    FILE *f = fopen(in, "rb"), *o = fopen(out, "wb"); if (!f || !o) die("cannot open", in); const Mv **A = malloc(sizeof(Mv *) * (T->maxn + 1)); Enc E; enc_new(&E, T->maxn + 1); fputs("file,color,from,to,moves,place\n", o);
    if (!fgets(line, sizeof line, f)) die("empty", in);
    while (fgets(line, sizeof line, f)) { char *a = strchr(line, ','); if (!a || !a[1] || a[2] != ',') continue; i32 from = 0, to = 0; if (sscanf(a + 3, "%d,%d", &from, &to) != 2) continue; a[2] = 0; i32 *v = map_at(&P, line, false); if (!v) continue;
        i32 pl = *v - 1, n = 0; const Mv *m = T->mv + T->off[pl]; for (i32 i = 0; i < T->cnt[pl]; i++) if (m[i].turn >= from && m[i].turn <= to) A[n++] = m + i; fprintf(o, "%s,%d,%d,%d,", line, from, to, n); if (n) fprintf(o, "%.5f", place(M, A, n, &E)); fputc('\n', o); }
    fclose(f); if (fclose(o)) die("cannot write", out);
}
static void model(Model *M, const char *path) { FILE *f = fopen(path, "rb"); if (!f || fread(M, sizeof *M, 1, f) != 1 || strcmp(M->magic, "MS7-B")) die("not a model of rank_stretch:", path); fclose(f); }
typedef struct { const Tab *T; const char *use, *held; i32 passes; u64 seed; f64 *p, *mu, *sd; } Job;
static void *job(void *x) { Job *j = x; const Tab *T = j->T; fit(T, j->use, j->held, j->passes, j->seed, j->p); const Mv **A = malloc(sizeof(Mv *) * (T->maxn + 1)); Enc E; enc_new(&E, T->maxn + 1); f64 s = 0, ss = 0; i32 c = 0;
    for (i32 pl = 0; pl < T->np; pl++) if (j->use[pl]) { i32 n = T->cnt[pl]; for (i32 i = 0; i < n; i++) A[i] = T->mv + T->off[pl] + i; enc_fwd(j->p, A, n, &E); s += E.z; ss += E.z * E.z; c++; }
    *j->mu = s / c; f64 v = ss / c - (s / c) * (s / c); *j->sd = v > 1e-12 ? sqrt(v) : 1; return NULL; }
static void group(const Model *M, const Tab *T, const char *in, const char *out) {
    Map P; map_init(&P, T->np); char line[8192], key[8192]; for (i32 pl = 0; pl < T->np; pl++) if (T->file[pl]) { snprintf(key, sizeof key, "%s,%c", T->file[pl], T->col[pl]); *map_at(&P, key, true) = pl + 1; }
    FILE *f = fopen(in, "rb"), *o = fopen(out, "wb"); if (!f || !o) die("cannot open", in); const Mv **A = malloc(sizeof(Mv *) * (T->maxn + 1)); Enc E; enc_new(&E, T->maxn + 1); All *W = alls(M, T->maxn + 1); fputs("file,color,from,to,moves,phase,place\n", o);
    if (!fgets(line, sizeof line, f)) die("empty", in);
    while (fgets(line, sizeof line, f)) { char *a = strchr(line, ','); if (!a || !a[1] || a[2] != ',') continue; i32 from = 0, to = 0; if (sscanf(a + 3, "%d,%d", &from, &to) != 2) continue; a[2] = 0; i32 *v = map_at(&P, line, false); if (!v) continue;
        i32 pl = *v - 1, n = 0; const Mv *m = T->mv + T->off[pl]; for (i32 i = 0; i < T->cnt[pl]; i++) if (m[i].turn >= from && m[i].turn <= to) A[n++] = m + i; fprintf(o, "%s,%d,%d,%d,", line, from, to, n); if (n) fprintf(o, "%d,%.5f", (int)A[n / 2]->ph, all(M, A, n, &E, W)); else fputc(',', o); fputc('\n', o); }
    fclose(f); if (fclose(o)) die("cannot write", out);
}
static const i32 GN[] = {5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 50, 60, 80};
static void groupbars(const Model *M, const Tab *T, const char *labels, const char *out, i32 part, i32 parts) {
    char line[8192]; Map L; FILE *f = fopen(labels, "rb"); if (!f) die("cannot read", labels); i32 nl = 0; while (fgets(line, sizeof line, f)) nl++; rewind(f); map_init(&L, nl);
    if (!fgets(line, sizeof line, f)) die("empty", labels); while (fgets(line, sizeof line, f)) { char *a = strchr(line, ','); if (!a || !a[1] || a[2] != ',') continue; i32 d = atoi(a + 3); a[2] = 0; *map_at(&L, line, true) = d + 100; } fclose(f);
    FILE *o = fopen(out, "wb"); if (!o) die("cannot write", out); fputs("declared,phase,moves,place\n", o); const Mv **A = malloc(sizeof(Mv *) * (T->maxn + 1)); Enc E; enc_new(&E, T->maxn + 1); All *W = alls(M, T->maxn + 1);
    for (i32 pl = 0; pl < T->np; pl++) { if (!T->file[pl]) continue; u64 h = fnv(T->file[pl]); if ((i32)((h >> 8) % (u64)parts) != part) continue; snprintf(line, sizeof line, "%s,%c", T->file[pl], T->col[pl]); i32 *v = map_at(&L, line, false); if (!v) continue;
        const Mv *m = T->mv + T->off[pl]; i32 n = T->cnt[pl];
        for (i32 g = 0; g < (i32)(sizeof GN / sizeof *GN) && GN[g] <= n; g++) { i32 len = GN[g];
            for (i32 p = 0; p < 3; p++) { i32 lo = -1, hi = -1; for (i32 s = 0; s + len <= n; s++) if (m[s + len / 2].ph == p) { if (lo < 0) lo = s; hi = s; } if (lo < 0) continue;
                i32 s = lo + (i32)((h * 31 + (u64)len * 7 + (u64)p + (u64)T->col[pl]) % (u64)(hi - lo + 1)); for (i32 i = 0; i < len; i++) A[i] = m + s + i; fprintf(o, "%d,%d,%d,%.5f\n", *v - 100, p, len, all(M, A, len, &E, W)); } } }
    if (fclose(o)) die("cannot write", out);
}
int main(int c, char **v) {
    setvbuf(stdout, NULL, _IOLBF, 0); static Tab T; static Model M, M2;
    if (c == 6 && (!strcmp(v[1], "grade") || !strcmp(v[1], "cuts"))) { model(&M, v[2]); load(v[3], atoi(v[4]), &T); grades(&M, &T, NULL, v[5], v[1][0] == 'c'); return 0; }
    if (c == 6 && !strcmp(v[1], "whole")) { model(&M, v[2]); load(v[3], atoi(v[4]), &T); const Mv **A = malloc(sizeof(Mv *) * (T.maxn + 1)); Enc E; enc_new(&E, T.maxn + 1); All *W = alls(&M, T.maxn + 1); FILE *f = fopen(v[5], "wb"); if (!f) die("cannot write", v[5]); fputs("file,color,moves,place\n", f);
        for (i32 pl = 0; pl < T.np; pl++) { i32 n = T.cnt[pl]; if (!T.file[pl] || n < 40) continue; for (i32 i = 0; i < n; i++) A[i] = T.mv + T.off[pl] + i; fprintf(f, "%s,%c,%d,%.5f\n", T.file[pl], T.col[pl], n, all(&M, A, n, &E, W)); }
        if (fclose(f)) die("cannot write", v[5]); return 0; }
    if (c == 5 && !strcmp(v[1], "selftest")) { model(&M, v[2]); load(v[3], atoi(v[4]), &T); const Mv **A = malloc(sizeof(Mv *) * (T.maxn + 1)); Enc E; enc_new(&E, T.maxn + 1); All *W = alls(&M, T.maxn + 1); f64 worst = 0; i32 k = 0;
        for (i32 pl = 0; pl < T.np && pl < 6; pl++) { i32 n = T.cnt[pl]; if (!n) continue; for (i32 i = 0; i < n; i++) A[i] = T.mv + T.off[pl] + i; for (i32 q = 0; q < NK; q++) { sweep(M.p[q], A, n, &E, W + q); for (i32 a = 0; a < n; a += 3) for (i32 b = a; b < n; b += 4) { enc_fwd(M.p[q], A + a, b - a + 1, &E); f64 d = fabs(E.z - W[q].Z[a * n + b]); if (d > worst) worst = d; k++; } } }
        printf("%d stretches placed both ways: largest difference %.2e | footing of the %d trainings: mean %.3f %.3f %.3f, spread %.3f %.3f %.3f\n", k, worst, NK, M.mu[0], M.mu[1], M.mu[2], M.sd[0], M.sd[1], M.sd[2]); return 0; }
    if (c == 7 && !strcmp(v[1], "group")) { model(&M, v[2]); load(v[3], atoi(v[4]), &T); group(&M, &T, v[5], v[6]); return 0; }
    if (c == 9 && !strcmp(v[1], "groupbars")) { model(&M, v[2]); load(v[3], atoi(v[4]), &T); groupbars(&M, &T, v[5], v[6], atoi(v[7]), atoi(v[8])); return 0; }
    if (c == 7 && !strcmp(v[1], "stretch")) { model(&M, v[2]); load(v[3], atoi(v[4]), &T); stretch(&M, &T, v[5], v[6]); return 0; }
    if (c == 7 && !strcmp(v[1], "train")) { load(v[3], atoi(v[4]), &T); i32 passes = atoi(v[6]); char line[8192], *use = calloc(T.np, 1), *held = calloc(T.np, 1); Map L; FILE *f = fopen(v[5], "rb"); if (!f) die("cannot read", v[5]); i32 nl = 0; while (fgets(line, sizeof line, f)) nl++; rewind(f); map_init(&L, nl);
        if (!fgets(line, sizeof line, f)) die("empty", v[5]); while (fgets(line, sizeof line, f)) { char *a = strchr(line, ','); if (!a || !a[1]) continue; a[2] = 0; *map_at(&L, line, true) = 1; } fclose(f); i32 n = 0, nh = 0;
        for (i32 pl = 0; pl < T.np; pl++) { if (!T.file[pl]) continue; snprintf(line, sizeof line, "%s,%c", T.file[pl], T.col[pl]); if (map_at(&L, line, false) && T.cnt[pl] >= 40) { use[pl] = 1; n++; if (fnv(T.file[pl]) % 20 == 0) { held[pl] = 1; nh++; } } }
        printf("%d sides to learn from, %d of them kept out to look at afterwards; %d numbers to learn, %d trainings in the model and %d more for the second grades\n", n - nh, nh, (int)NP, NK, NK); char path[4096];
        memset(&M, 0, sizeof M); memset(&M2, 0, sizeof M2); strcpy(M.magic, "MS7-B"); strcpy(M2.magic, "MS7-B"); Job J[2 * NK]; pthread_t th[2 * NK];
        for (i32 k = 0; k < 2 * NK; k++) { Model *m = k < NK ? &M : &M2; i32 q = k % NK; J[k] = (Job){&T, use, held, passes, (u64)(k + 1), m->p[q], &m->mu[q], &m->sd[q]}; if (pthread_create(&th[k], NULL, job, &J[k])) die("cannot start a training", ""); }
        for (i32 k = 0; k < 2 * NK; k++) pthread_join(th[k], NULL);
        snprintf(path, sizeof path, "%s/model.bin", v[2]); f = fopen(path, "wb"); if (!f || fwrite(&M, sizeof M, 1, f) != 1 || fclose(f)) die("cannot write", path);
        snprintf(path, sizeof path, "%s/grades.csv", v[2]); grades(&M, &T, use, path, false); snprintf(path, sizeof path, "%s/second.csv", v[2]); grades(&M2, &T, use, path, false);
        return 0; }
    die("rank_stretch train OUT MOVES STRIDE LABELS PASSES | grade MODEL GAMES STRIDE CSV | cuts MODEL GAMES STRIDE CSV | whole MODEL GAMES STRIDE CSV | stretch MODEL MOVES STRIDE STRETCHES.csv OUT.csv", ""); return 1;
}
