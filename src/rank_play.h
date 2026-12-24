/* rank_play.h: the learned scale from the play alone (LS2, design "play"; included by rank_mm.c).
 * The network gives each side one position (overall, and one per phase). Nothing tells it where a side belongs: no
 * declared rank, no result, no comparison of two sides, no splitting of a side's moves. The position has to explain the
 * side's own moves, and the scale is adjusted after every game, by both its sides:
 *   KataGo's verdict on each move (the 9 signals PK: points and win rate lost, KataGo's move or not, its visits and
 *     place, a flip, a blown win) is expected from the situation (PC: the lead, the win rate, the move number, how
 *     obvious the position, the second choice's gap, the best win rate so far, the phase) and the position. A higher
 *     position always expects the better verdict. How far each signal is trusted (the residuals' precision, with what the
 *     signals share taken out) is learned.
 *   the human profiles: the position reads as a place between the 17 profiles (20k .. 9d), rising; the move's
 *     likelihood is the mix of the two profiles around it.
 * O_PHASES: the overall position is 20 % opening + 40 % middle + 40 % endgame, and the whole game's moves count in the same shares.
 * O_CONF: a game with few hard, close moves is held nearer the middle (confidence, rank_mm.c).
 * The first game sits in the middle (positions start at 0, with a standard normal prior). Feed: every round one game of
 * each declared rank, the pool growing from 10 % to all the games by half the epochs: the ranks choose which games are
 * fed, never where a side goes. The ranks are read afterwards, on the frozen scale (train_mm's conversion). */
#define PKN 9
#define PCN 9
#define PH 16
#define PG 7
#define PPROF 17
static const i32 PK[PKN] = {0, 1, 2, 3, 4, 5, 6, 30, 32};
static const f64 PK_SIGN[PKN] = {-1, -1, 1, 1, 1, -1, -1, -1, -1};   /* turned so that higher is better */
static const i32 PC[PCN - 3] = {7, 8, 9, 10, 28, 31};
enum {
    Q_W1 = 0, Q_B1 = Q_W1 + PH * PCN, Q_W2 = Q_B1 + PH, Q_B2 = Q_W2 + 2 * PKN * PH,   /* situation -> per signal: its level, its slope */
    Q_G = Q_B2 + 2 * PKN,                /* per signal: how the position bends it (PG rising steps) */
    Q_L = Q_G + PKN * PG,                /* the residuals' precision (lower triangle, log diagonal) */
    Q_U = Q_L + PKN * PKN, NP = Q_U + 1 + PG   /* the position's place between the profiles */
};
#define PL_CAP 1.5
#define PL_INFO 4.2   /* what an average move tells of the position (the loss's curvature): O_CONF's pull to the middle */
/* RANK_PLAY_NORANK=1: no rank anywhere in the training. The scale comes from KataGo's verdict on the moves alone: the human profiles'
 * ladder (20k .. 9d, an order of ranks) is out of the loss, and the games are fed in random order, never sorted or balanced by declared rank. */
static bool play_norank;
/* RANK_PLAY_PROFILES=1 with the rank-free feed: the 17 human profiles, grouped as one parameter, count in the loss again. No game's declared rank is read. */
static bool play_profiles;
static f64 play_pw = 1;   /* RANK_PLAY_PROFILES=w: the weight of that one parameter against the verdict (1 = one reading a move). Grading needs the same w. */
static f64 pl_soft(f64 a) { return a > 30 ? a : log1p(exp(a)); }
static f64 pl_dsoft(f64 a) { return 1 / (1 + exp(-a)); }
static f64 pl_knot(i32 k) { return -3 + k; }

/* side k's moves (phase q - 1, or all for q 0) given the position z: the mean loss a move; *dz and gp += its gradients x scale */
static f64 play_loss(const f64 *p, i32 k, i32 q, f64 z, f64 *dz, f64 *gp, f64 scale) {
    i32 n = mv_count[k], cnt = q ? ph_count[k][q - 1] : n;
    f64 th[PG], dth[PG], G[PKN], dG[PKN], sh[NQ], mw[3] = {1, 1, 1};
    if (!q && BY_PHASE) { phase_share(k, sh); for (i32 g = 0; g < 3; g++) if (ph_count[k][g]) mw[g] = sh[g + 1] * n / ph_count[k][g]; }   /* the whole game's moves count 20 / 40 / 40 % too */
    for (i32 g = 0; g < PG; g++) { th[g] = tanh(z - pl_knot(g)); dth[g] = 1 - th[g] * th[g]; }
    for (i32 j = 0; j < PKN; j++) { G[j] = dG[j] = 0; for (i32 g = 0; g < PG; g++) { f64 s = pl_soft(p[Q_G + j * PG + g]); G[j] += s * th[g]; dG[j] += s * dth[g]; } }
    f64 uv = p[Q_U], duv = 0;
    for (i32 g = 0; g < PG; g++) { f64 s = pl_soft(p[Q_U + 1 + g]); uv += s * th[g]; duv += s * dth[g]; }
    f64 us = 1 / (1 + exp(-uv)), u = (PPROF - 1) * us, du_duv = (PPROF - 1) * us * (1 - us);
    i32 ul = (i32)u; if (ul > PPROF - 2) ul = PPROF - 2;
    f64 uf = u - ul, w = scale / cnt, loss = 0, gz = 0, gu = 0, gG[PKN] = {0};
    for (i32 m = 0; m < n; m++) {
        size_t at = (size_t)mv_start[k] + m;
        if (q && mv_phase[at] != q - 1) continue;
        const int16_t *xq = mv + at * MF;
        f64 c[PCN] = {0}, h[PH], a[2 * PKN], r[PKN], e[PKN];
        for (i32 i = 0; i < PCN - 3; i++) { f64 v = xq[PC[i]] / QSCALE; c[i] = v > 5 ? 5 : v < -5 ? -5 : v; }
        c[PCN - 3 + mv_phase[at]] = 1;
        for (i32 j = 0; j < PH; j++) { f64 s = p[Q_B1 + j]; for (i32 i = 0; i < PCN; i++) s += p[Q_W1 + j * PCN + i] * c[i]; h[j] = tanh(s); }
        for (i32 j = 0; j < 2 * PKN; j++) { a[j] = p[Q_B2 + j]; for (i32 i = 0; i < PH; i++) a[j] += p[Q_W2 + j * PH + i] * h[i]; }
        for (i32 j = 0; j < PKN; j++) {
            f64 y = PK_SIGN[j] * xq[PK[j]] / QSCALE; y = y > 5 ? 5 : y < -5 ? -5 : y;
            r[j] = y - a[j] - pl_soft(a[PKN + j]) * G[j];
        }
        f64 gr[PKN] = {0}, W = mw[mv_phase[at]];
        for (i32 i = 0; i < PKN; i++) {
            f64 l = p[Q_L + i * PKN + i], d = exp(l < PL_CAP ? l : PL_CAP);
            e[i] = d * r[i];
            for (i32 j = 0; j < i; j++) e[i] += p[Q_L + i * PKN + j] * r[j];
            loss += W * (0.5 * e[i] * e[i] - (l < PL_CAP ? l : PL_CAP));
            gr[i] += e[i] * d;
            for (i32 j = 0; j < i; j++) gr[j] += e[i] * p[Q_L + i * PKN + j];
            if (gp) {
                if (l < PL_CAP) gp[Q_L + i * PKN + i] += w * W * (e[i] * d * r[i] - 1);
                for (i32 j = 0; j < i; j++) gp[Q_L + i * PKN + j] += w * W * e[i] * r[j];
            }
        }
        for (i32 j = 0; j < PKN; j++) gr[j] *= W;
        f64 ga[2 * PKN];
        for (i32 j = 0; j < PKN; j++) {
            f64 s = pl_soft(a[PKN + j]);
            ga[j] = -gr[j]; ga[PKN + j] = -gr[j] * G[j] * pl_dsoft(a[PKN + j]);
            gG[j] -= gr[j] * s; gz -= gr[j] * s * dG[j];
        }
        if (gp) {
            f64 gh[PH] = {0};
            for (i32 j = 0; j < 2 * PKN; j++) { gp[Q_B2 + j] += w * ga[j]; for (i32 i = 0; i < PH; i++) { gp[Q_W2 + j * PH + i] += w * ga[j] * h[i]; gh[i] += ga[j] * p[Q_W2 + j * PH + i]; } }
            for (i32 j = 0; j < PH; j++) { f64 d = w * gh[j] * (1 - h[j] * h[j]); gp[Q_B1 + j] += d; for (i32 i = 0; i < PCN; i++) gp[Q_W1 + j * PCN + i] += d * c[i]; }
        }
        if (play_norank && !play_profiles) continue;
        /* the profiles: signal = log10(P + 1e-4) / 4 */
        f64 lo = exp(9.210340371976182 * (xq[11 + ul] / QSCALE * move_spread[11 + ul] + move_mean[11 + ul]));
        f64 hi = exp(9.210340371976182 * (xq[12 + ul] / QSCALE * move_spread[12 + ul] + move_mean[12 + ul]));
        f64 mix = (1 - uf) * lo + uf * hi;
        loss -= play_pw * W * log(mix);
        gu -= play_pw * W * (hi - lo) / mix;
    }
    gz += gu * du_duv * duv;
    if (gp) {
        for (i32 j = 0; j < PKN; j++) for (i32 g = 0; g < PG; g++) gp[Q_G + j * PG + g] += w * gG[j] * th[g] * pl_dsoft(p[Q_G + j * PG + g]);
        gp[Q_U] += w * gu * du_duv;
        for (i32 g = 0; g < PG; g++) gp[Q_U + 1 + g] += w * gu * du_duv * th[g] * pl_dsoft(p[Q_U + 1 + g]);
    }
    f64 pull = 1;   /* the prior; with O_CONF in step with confidence(k) */
    if (cur_opts & O_CONF) { confidence(k); pull = cnt * PL_INFO * CONF / hard_close[k]; }
    if (dz) *dz = w * (gz + pull * z);
    return (loss + 0.5 * pull * z * z) / cnt;
}

static void finish_grad(const Net *net, f64 *grad);

static void play_check(const f64 *p0, const i32 *rows, i32 n) {   /* RANK_PLAY_CHECK: the hand-written gradient against finite differences */
    static _Thread_local f64 p[NP], g[NP];
    f64 worst = 0;
    for (i32 j = 0; j < NP; j++) p[j] = p0[j] + 0.3 * (2 * random_unit() - 1);
    for (i32 t = 0; t < 6; t++) {
        i32 k = rows[(i32)(random_unit() * n)], q = t % 2 ? 2 : 0;
        if (!phase_graded(k, q)) { t--; continue; }
        f64 z = 3 * random_unit() - 1.5, dz, h = 1e-5;
        memset(g, 0, sizeof g);
        play_loss(p, k, q, z, &dz, g, 1);
        f64 num = (play_loss(p, k, q, z + h, NULL, NULL, 1) - play_loss(p, k, q, z - h, NULL, NULL, 1)) / (2 * h), d = fabs(num - dz) / fmax(1e-4, fabs(num) + fabs(dz));
        if (d > worst) worst = d;
        for (i32 j = 0; j < NP; j++) {
            f64 keep = p[j], a, b;
            p[j] = keep + h; a = play_loss(p, k, q, z, NULL, NULL, 1); p[j] = keep - h; b = play_loss(p, k, q, z, NULL, NULL, 1); p[j] = keep;
            num = (a - b) / (2 * h); d = fabs(num - g[j]) / fmax(1e-4, fabs(num) + fabs(g[j]));
            if (d > worst) worst = d;
        }
    }
    fprintf(stderr, "play gradient check: %d weights x 6 sides, worst relative difference %.2e\n", NP, worst);
}

typedef struct { i32 a, b; } PGame;

/* RANK_PLAY_SHARED=N (the multi-server model, MS2): N games of each rank of each server an epoch, a smaller rank starting over. The order
 * depends on the server, the rank and the epoch only, so scales trained side by side see the same games in the same steps:
 * a step is one rank, and the scale of all servers gets the games the single servers' scales had in it, one of each.
 * The professional and AI games belong to every server and come once a step. */
#define PSERV 4
static i32 play_server(i32 k, i32 b) {
    if (b >= 30) return 0;
    const char *s = server_names[players[k].p[0].server];
    return *s == 'o' ? 1 : *s == 'k' ? 2 : *s == 'f' ? 3 : 0;
}
/* play_norank's feed: one list of all the games, every game once a pass, in a new random order each pass. A game's place comes from its
 * file name and the pass alone, so scales trained side by side go through the games they share in the same order. */
typedef struct { u64 key; PGame g; } PTurn;
static u64 play_key(const char *file, u64 salt) {
    u64 h = 0xCBF29CE484222325ULL ^ (salt * 0x9E3779B97F4A7C15ULL);
    for (; *file; file++) h = (h ^ (u64)(unsigned char)*file) * 0x100000001B3ULL;
    h ^= h >> 30; h *= 0xBF58476D1CE4E5B9ULL; h ^= h >> 27; h *= 0x94D049BB133111EBULL;
    return h ^ h >> 31;
}
static int play_turn_cmp(const void *a, const void *b) {
    const PTurn *x = a, *y = b;
    return x->key < y->key ? -1 : x->key > y->key ? 1 : strcmp(players[x->g.a].file, players[y->g.a].file);
}
static void play_shuffle(PGame *g, i32 n, i32 bin, i32 epoch) {
    u64 keep = random_state;
    random_state = 0x9E3779B97F4A7C15ULL * (u64)(bin * 1000 + epoch + 2) | 1;
    for (i32 r = 0; r < 8; r++) random_unit();
    for (i32 r = n - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)); PGame t = g[r]; g[r] = g[j]; g[j] = t; }
    random_state = keep;
}

static void play_train(Net *net, const i32 *rows, i32 n, i32 epochs, const bool *decays) {
    play_norank = getenv("RANK_PLAY_NORANK") && atoi(getenv("RANK_PLAY_NORANK"));
    play_profiles = getenv("RANK_PLAY_PROFILES") && atof(getenv("RANK_PLAY_PROFILES")) > 0;
    if (play_profiles) play_pw = atof(getenv("RANK_PLAY_PROFILES"));
    /* the games, by declared rank (the feed only); play_norank: one list, the rank never read */
    i32 shared = getenv("RANK_PLAY_SHARED") ? atoi(getenv("RANK_PLAY_SHARED")) : 0;
    PGame *bin[PSERV * CAL_MAX] = {0};
    i32 nb[PSERV * CAL_MAX] = {0}, least = 0, ranks = 0, total = 0;
    bool *in = xrealloc(NULL, (size_t)n_players * sizeof *in);
    memset(in, 0, (size_t)n_players * sizeof *in);
    for (i32 r = 0; r < n; r++) in[rows[r]] = true;
    for (i32 r = 0; r < n; r++) {
        i32 k = rows[r], o = find_player(players[k].file, players[k].color == 'B' ? 'W' : 'B', false), b = play_norank ? 0 : (i32)lround(players[k].p[0].declared) + 20;
        if (o >= 0 && !in[o]) o = -1;
        if (o >= 0 && players[k].color == 'W') continue;   /* listed with Black */
        if (b < 0 || b >= CAL_MAX) continue;
        if (shared && !play_norank) b += play_server(k, b) * CAL_MAX;
        bin[b] = xrealloc(bin[b], (size_t)(nb[b] + 1) * sizeof **bin);
        bin[b][nb[b]++] = (PGame){k, o};
        total++;
    }
    free(in);
    for (i32 b = 0; b < PSERV * CAL_MAX; b++) if (nb[b]) {
        ranks++;
        if (nb[b] >= FEED_MIN / 2 && (!least || nb[b] < least)) least = nb[b];
        if (play_norank) continue;
        if (shared) { if (nb[b] < 20) { nb[b] = 0; ranks--; continue; } play_shuffle(bin[b], nb[b], b, -1); continue; }   /* a stray game is not a rank */
        for (i32 r = nb[b] - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)); PGame t = bin[b][r]; bin[b][r] = bin[b][j]; bin[b][j] = t; }
    }
    if (shared) least = shared;
    PTurn *turns = NULL;
    if (play_norank) { least = nb[0]; turns = xrealloc(NULL, (size_t)nb[0] * sizeof *turns); }
    fprintf(stderr, "%splay scale: %d games, %d ranks, up to %d games of each rank an epoch; adjusted after every game%s\n", cur_tag, total, ranks, least, play_norank ? " (no rank in the training: one list in random order, every game once a pass)" : "");
    f64 p[NP];
    for (i32 j = 0; j < NP; j++) p[j] = 0;
    for (i32 j = Q_W1; j < Q_B1; j++) p[j] = (2 * random_unit() - 1) * sqrt(6.0 / (PCN + PH));
    for (i32 j = Q_W2; j < Q_B2; j++) p[j] = (2 * random_unit() - 1) * 0.1;
    for (i32 j = Q_G; j < Q_L; j++) p[j] = -2;
    if (getenv("RANK_PLAY_CHECK")) play_check(p, rows, n);
    /* the first game in the middle: every position starts close to 0 */
    for (i32 j = 0; j < OH2; j++) net->w[W_O3 + j] *= 0.05;
    for (i32 q = 0; q < 3; q++) for (i32 j = 0; j < PH2; j++) net->w[PHEAD + q * PHEAD_SIZE + P_W3 + j] *= 0.05;
    static _Thread_local f64 grad[NW], m1[NW], m2[NW];
    f64 gp[NP], p1[NP] = {0}, p2[NP] = {0};
    memset(m1, 0, sizeof m1); memset(m2, 0, sizeof m2);
    i64 steps = 0, step = 0;
    if (play_norank) {
        for (i32 e = 0; e < epochs; e++) { f64 f = fmin(1, epochs < 2 ? 1 : 0.1 + 0.9 * e / fmax(1, epochs / 2.0 - 1)); for (i32 i = 0; i < nb[0]; i++) steps += f >= 1 || (f64)(play_key(players[bin[0][i].a].file, 0) >> 11) / 9007199254740992.0 < f; }
    } else for (i32 e = 0; e < epochs; e++) steps += (i64)ceil(fmin(1, epochs < 2 ? 1 : 0.1 + 0.9 * e / fmax(1, epochs / 2.0 - 1)) * least) * ranks;
    Scratch sc = {0};
    sc.mask = cur_mask;
    for (i32 e = 0; e < epochs; e++) {
        f64 f = fmin(1, epochs < 2 ? 1 : 0.1 + 0.9 * e / fmax(1, epochs / 2.0 - 1)), sum = 0, nsum = 0;
        if (shared) random_state = 0xD1B54A32D192ED03ULL * (u64)(e + 1) | 1;   /* the ranks in the same order in every scale */
        i32 rounds = (i32)ceil(f * least), order[CAL_MAX], no = 0;
        if (play_norank) {   /* this pass: the pool (a random share of the games, all of them from the middle of the training), each game once */
            i32 c = 0;
            for (i32 i = 0; i < nb[0]; i++) {
                const char *file = players[bin[0][i].a].file;
                if (f >= 1 || (f64)(play_key(file, 0) >> 11) / 9007199254740992.0 < f) turns[c++] = (PTurn){play_key(file, (u64)e + 1), bin[0][i]};
            }
            qsort(turns, (size_t)c, sizeof *turns, play_turn_cmp);
            rounds = c; order[no++] = 0;
        } else if (shared) for (i32 b = 0; b < CAL_MAX; b++) order[no++] = b;
        for (i32 b = 0; b < PSERV * CAL_MAX; b++) if (nb[b] && !play_norank) {
            i32 pool = (i32)ceil(f * nb[b]);   /* this epoch's games of the rank: the pool in a new order */
            if (shared) { play_shuffle(bin[b], pool, b, e); continue; }
            order[no++] = b;
            for (i32 r = pool - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)); PGame t = bin[b][r]; bin[b][r] = bin[b][j]; bin[b][j] = t; }
        }
        for (i32 i = 0; i < rounds; i++) {
            for (i32 r = no - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)), t = order[r]; order[r] = order[j]; order[j] = t; }
            for (i32 o = 0; o < no * (shared && !play_norank ? PSERV : 1); o++) {
                i32 b = shared && !play_norank ? order[o / PSERV] + o % PSERV * CAL_MAX : order[o];
                if (!nb[b]) continue;
                step++;
                i32 pool = (i32)ceil(f * nb[b]);
                if (!shared && !play_norank && i >= pool) continue;
                PGame gm = play_norank ? turns[i].g : bin[b][i % pool];
                if (e == epochs - 1 && (play_norank || (shared && !i)) && getenv("RANK_PLAY_TRACE")) fprintf(stderr, "%strace %s\n", cur_tag, players[gm.a].file);
                i32 side[2] = {gm.a, gm.b}, ns = gm.b >= 0 ? 2 : 1;
                memset(grad, 0, sizeof grad); memset(gp, 0, sizeof gp);
                for (i32 t = 0; t < ns; t++) {   /* the side's position, how well it explains the side's moves, the adjustment */
                    f64 out[NQ], dq[NQ] = {0};
                    sc.dq = NULL; run(net, side[t], out, 0, NULL, &sc);
                    for (i32 q = 0; q < NQ; q++) if (!isnan(out[q])) {
                        f64 l = play_loss(p, side[t], q, out[q], &dq[q], gp, 1.0 / ns);
                        if (!q) { sum += l; nsum++; }
                    }
                    if (BY_PHASE) {   /* the overall position is the phases': its adjustment goes to them */
                        f64 sh[NQ];
                        phase_share(side[t], sh);
                        for (i32 q = 1; q < NQ; q++) dq[q] += dq[0] * sh[q];
                    }
                    sc.dq = dq; run(net, side[t], out, 0, grad, &sc);
                }
                finish_grad(net, grad);
                f64 rate = 0.0005 * 0.5 * (1 + cos(3.14159265358979323846 * (f64)step / (f64)(steps + 1)));
                f64 fix1 = 1 - pow(0.9, (f64)step), fix2 = 1 - pow(0.999, (f64)step);
                for (i32 j = 0; j < NW; j++) {
                    f64 g = grad[j] + (decays[j] ? 1e-4 * net->w[j] : 0);
                    m1[j] = 0.9 * m1[j] + 0.1 * g; m2[j] = 0.999 * m2[j] + 0.001 * g * g;
                    net->w[j] -= rate * (j >= W_G && WN ? 10 : 1) * (m1[j] / fix1) / (sqrt(m2[j] / fix2) + 1e-8);
                }
                for (i32 j = 0; j < NP; j++) {
                    p1[j] = 0.9 * p1[j] + 0.1 * gp[j]; p2[j] = 0.999 * p2[j] + 0.001 * gp[j] * gp[j];
                    p[j] -= 2 * rate * (p1[j] / fix1) / (sqrt(p2[j] / fix2) + 1e-8);
                }
            }
        }
        if (e < 3 || e % 5 == 4 || e == epochs - 1) fprintf(stderr, "%splay scale epoch %d: %d games of each rank, loss a move %.4f\n", cur_tag, e + 1, rounds, sum / fmax(1, nsum));
    }
    if (!play_norank || play_profiles) {
    fprintf(stderr, "%splay scale: position -> place between the profiles (0 = 20k .. 16 = 9d):", cur_tag);
    for (f64 z = -3; z <= 3.01; z += 0.5) { f64 v = p[Q_U]; for (i32 g = 0; g < PG; g++) v += pl_soft(p[Q_U + 1 + g]) * tanh(z - pl_knot(g)); fprintf(stderr, " %.1f:%.1f", z, 16 / (1 + exp(-v))); }
    fputc('\n', stderr);
    }
    free(turns);
    for (i32 b = 0; b < PSERV * CAL_MAX; b++) free(bin[b]);
    free(sc.h1); free(sc.h2); free(sc.sc);
}
