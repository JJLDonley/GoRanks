/* rank_nn: GoRanks V4, a small neural network that reads a player's game measures (from the
 * formatted analysis) and gives a rank (V3 is the rank curves of rank_train.c).
 *
 *   rank_nn OUT.json --report REP.csv... --engine ER.csv... --extra VOL.csv... --levels LV.csv...
 *                    [--grade PERF.csv] [--folds 5] [--epochs 60] [--train-servers fox]
 *
 * Input per player-game (46 numbers): the 22 whole-game measures (the seven of the Performance Rank, Game
 * Difficulty, score volatility, the point-loss and win-rate-loss classes) and, for the opening, middle game and
 * endgame, the seven measures and Game Difficulty again. Each is standardised on the training games; a missing value
 * counts as average. Network: 46 -> 48 -> 24 -> 1, tanh, trained on the declared rank (squared error, Adam, weight
 * decay), from a fixed seed, so a rebuild on the same tables gives the same weights.
 * Training games: as V3 (server kgs / ogs / fox, players at most 2 ranks apart, 15k .. Top pro).
 * With --folds, both V3 and V4 are first measured on games they were not trained on (the same folds, by game file).
 * OUT.json: the features, their means and spreads, and the weights. --grade: V4's rank for every player.
 *
 * The tables are loaded by rank_train.c's code, included here whole (one loader for both models).
 * Build: cc -O2 -std=c17 -o rank_nn rank_nn.c -lm
 */
#pragma GCC diagnostic ignored "-Wunused-function"
#define main rank_train_main
#include "rank_train.c"
#undef main
/* the folds in parallel (main): forked children where the platform can fork (platform.h), else one after another in
   this process, each passing its results through a temporary file */

/* Another model can reuse this network, its training and its folds with its own inputs: it defines
 * RANK_NN_CUSTOM_FEATURES, INPUTS, features(), feature_name(), MODEL_TITLE, MODEL_KIND, CUSTOM_OPTION and
 * custom_load(), then includes this file.
 * Or it keeps V4's inputs and appends its own: it defines EXTRA_INPUTS, MODEL_TITLE, MODEL_KIND, CUSTOM_OPTION,
 * extra_features(), extra_feature_name() and custom_load(). */
#ifndef RANK_NN_CUSTOM_FEATURES
#define PHASE_MEASURES 8                                  /* the seven + Game Difficulty, per phase */
#ifndef EXTRA_INPUTS
#define EXTRA_INPUTS 0
#endif
#define V4_INPUTS (MEASURES + (PHASES - 1) * PHASE_MEASURES)
#define INPUTS (V4_INPUTS + EXTRA_INPUTS)
#ifndef MODEL_TITLE
#define MODEL_TITLE "V4nn neural network"
#define MODEL_KIND "goranks_rank_nn"
#endif
#if EXTRA_INPUTS
static void extra_features(const Player *p, f64 *x);   /* fills x[0 .. EXTRA_INPUTS) */
static void extra_feature_name(i32 at, char *out, size_t size);
static void custom_load(const char *path);
#endif
#endif
#define HIDDEN1 48
#define HIDDEN2 24
#define WEIGHTS (HIDDEN1 * INPUTS + HIDDEN1 + HIDDEN2 * HIDDEN1 + HIDDEN2 + HIDDEN2 + 1)
#define BATCH 64

typedef struct {
    f64 mean[INPUTS], spread[INPUTS];   /* standardisation, from the training games */
    f64 rank_mean, rank_spread;
    f64 w[WEIGHTS];                     /* layer 1 (weights, biases), layer 2, output */
} Network;

#ifndef RANK_NN_CUSTOM_FEATURES
#define PL_FIRST 12   /* KEYS[12..21]: pl_0..pl_4, wl_0..wl_4 */
/* RANK_BLIND (a blind model): critical_top1 (KEYS[4]) is left out. Its key moments are picked with the player's written
   rank (ai_scores: a human of that rank loses points there), so it would tell the model the rank. */
#ifdef RANK_BLIND
#define KEY_USED(key) ((key) < input_keys && (key) != 4)
#else
#define KEY_USED(key) ((key) < input_keys)
#endif
static void features(const Player *p, f64 *x) {   /* NONE where the game has no value */
    /* --inputs N: only the first N measures (7: the quality measures; 8: and Game Difficulty); the rest NONE, which
       standardises to 0: no information */
    /* --monotone: the quality measures turned so that higher is better (Avg Point Loss negated) */
    i32 n = 0;
    for (i32 key = 0; key < MEASURES; key++) x[n++] = KEY_USED(key) ? value_of(p, 0, key) : NONE;
    for (i32 ph = 1; ph < PHASES; ph++)
        for (i32 key = 0; key < PHASE_MEASURES; key++)
            x[n++] = KEY_USED(key) && (p->p[ph].has || key == CORE - 1) ? value_of(p, ph, key) : NONE;
    /* --loss-shares: the loss counts (pl_0..pl_4 by points, wl_0..wl_4 by win rate; overall only) as shares of the
       player's positions, so a longer game has no more of them; the smallest bucket good, the others bad */
    if (loss_shares)
        for (i32 key = PL_FIRST; key < PL_FIRST + 10; key++) {
            f64 pos = p->p[0].positions;
            x[key] = pos > 0 && !isnan(x[key]) ? x[key] / pos : NONE;
            if (mono_net && key != PL_FIRST && key != PL_FIRST + 5) x[key] = -x[key];
        }
    if (mono_net)
        for (i32 k = 0; k < V4_INPUTS; k++) {
            i32 key = k < MEASURES ? k : (k - MEASURES) % PHASE_MEASURES;
            if (key < CORE && SIGNS[key] < 0) x[k] = -x[k];
        }
#if EXTRA_INPUTS
    extra_features(p, x + V4_INPUTS);
#endif
}

/* --monotone: the inputs the grade may only rise with: the seven quality measures and Game Difficulty (the same play
   in a harder game is better play), overall and per phase; with --loss-shares the loss shares too. The rest (score
   swing, lead changes, steadiness, biggest loss) stay free. */
static bool mono_input(i32 k) {
    if (k >= V4_INPUTS) return false;   /* appended inputs stay free */
    if (k < MEASURES && loss_shares && k >= PL_FIRST && k < PL_FIRST + 10) return true;
    i32 key = k < MEASURES ? k : (k - MEASURES) % PHASE_MEASURES;
    return key <= CORE;
}

static void feature_name(i32 at, char *out, size_t size) {
#if EXTRA_INPUTS
    if (at >= V4_INPUTS) { extra_feature_name(at - V4_INPUTS, out, size); return; }
#endif
    if (at < MEASURES) snprintf(out, size, "%s", KEYS[at]);
    else snprintf(out, size, "%s_%s", PHASE_NAMES[1 + (at - MEASURES) / PHASE_MEASURES], KEYS[(at - MEASURES) % PHASE_MEASURES]);
}
#else
static bool mono_input(i32 k) { (void)k; return false; }
static void features(const Player *p, f64 *x);
static void feature_name(i32 at, char *out, size_t size);
static void custom_load(const char *path);
#endif

/* A model may train and grade only some players (src/rank_phase.c: those with a row for its phase). */
#ifndef player_used
#define player_used(p) true
#endif

static _Thread_local u64 random_state;   /* per thread: rank_mm trains several models at once (--multi) */

static f64 random_unit(void) {   /* xorshift64*: the same numbers on every machine */
    random_state ^= random_state >> 12;
    random_state ^= random_state << 25;
    random_state ^= random_state >> 27;
    return (f64)((random_state * 2685821657736338717ULL) >> 11) / 9007199254740992.0;
}

/* The network on one standardised input; with `grad`, adds d(squared error)/d(weights) for the target. */
static f64 forward(const Network *net, const f64 *x, f64 target, f64 *grad) {
    const f64 *w1 = net->w, *b1 = w1 + HIDDEN1 * INPUTS, *w2 = b1 + HIDDEN1, *b2 = w2 + HIDDEN2 * HIDDEN1;
    const f64 *w3 = b2 + HIDDEN2, *b3 = w3 + HIDDEN2;
    f64 h1[HIDDEN1], h2[HIDDEN2], out = *b3;
    for (i32 j = 0; j < HIDDEN1; j++) {
        f64 s = b1[j];
        for (i32 k = 0; k < INPUTS; k++) s += w1[j * INPUTS + k] * x[k];
        h1[j] = tanh(s);
    }
    for (i32 j = 0; j < HIDDEN2; j++) {
        f64 s = b2[j];
        for (i32 k = 0; k < HIDDEN1; k++) s += w2[j * HIDDEN1 + k] * h1[k];
        h2[j] = tanh(s);
        out += w3[j] * h2[j];
    }
    if (!grad) return out;
    f64 *g1 = grad, *gb1 = g1 + HIDDEN1 * INPUTS, *g2 = gb1 + HIDDEN1, *gb2 = g2 + HIDDEN2 * HIDDEN1;
    f64 *g3 = gb2 + HIDDEN2, *gb3 = g3 + HIDDEN2, d_out = out - target, d1[HIDDEN1] = {0};
    *gb3 += d_out;
    for (i32 j = 0; j < HIDDEN2; j++) {
        g3[j] += d_out * h2[j];
        f64 d = d_out * w3[j] * (1 - h2[j] * h2[j]);
        gb2[j] += d;
        for (i32 k = 0; k < HIDDEN1; k++) { g2[j * HIDDEN1 + k] += d * h1[k]; d1[k] += d * w2[j * HIDDEN1 + k]; }
    }
    for (i32 j = 0; j < HIDDEN1; j++) {
        f64 d = d1[j] * (1 - h1[j] * h1[j]);
        gb1[j] += d;
        for (i32 k = 0; k < INPUTS; k++) g1[j * INPUTS + k] += d * x[k];
    }
    return out;
}

static void standardise(const Network *net, f64 *x) {
    for (i32 k = 0; k < INPUTS; k++) x[k] = isnan(x[k]) ? 0.0 : (x[k] - net->mean[k]) / net->spread[k];
}

static f64 predict(const Network *net, const Player *p) {
    f64 x[INPUTS];
    features(p, x);
    standardise(net, x);
    f64 rank = forward(net, x, 0, NULL) * net->rank_spread + net->rank_mean;
    return rank < -20.0 ? -20.0 : rank > AI_LEVEL ? AI_LEVEL : rank;
}

/* Trains on the eligible games outside the held-out fold (holdout -1: on all of them). */
static void train(Network *net, i32 epochs, u64 seed) {
    i32 n = 0, *rows = xrealloc(NULL, (size_t)(phase_rows[0] + 1) * sizeof *rows);
    for (i32 k = 0; k < phase_rows[0]; k++)
        if (trains(&players[order[0][k]], order[0][k], 0) && player_used(&players[order[0][k]])) rows[n++] = order[0][k];
    if (n < 100) die("too few training games for the network", NULL);
    f64 *x = xrealloc(NULL, (size_t)n * INPUTS * sizeof *x), *y = xrealloc(NULL, (size_t)n * sizeof *y);
    f64 rank_sum = 0, rank_sq = 0;
    for (i32 k = 0; k < n; k++) {
        features(&players[rows[k]], x + (size_t)k * INPUTS);
        y[k] = players[rows[k]].p[0].declared;
        rank_sum += y[k];
    }
    net->rank_mean = rank_sum / n;
    for (i32 k = 0; k < n; k++) rank_sq += (y[k] - net->rank_mean) * (y[k] - net->rank_mean);
    net->rank_spread = sqrt(rank_sq / n);
    for (i32 f = 0; f < INPUTS; f++) {   /* each input's mean and spread over the games that have it */
        f64 sum = 0, sq = 0;
        i32 have = 0;
        for (i32 k = 0; k < n; k++)
            if (!isnan(x[(size_t)k * INPUTS + f])) { sum += x[(size_t)k * INPUTS + f]; have++; }
        net->mean[f] = have ? sum / have : 0.0;
        for (i32 k = 0; k < n; k++)
            if (!isnan(x[(size_t)k * INPUTS + f])) sq += pow(x[(size_t)k * INPUTS + f] - net->mean[f], 2);
        net->spread[f] = have && sq > 0 ? sqrt(sq / have) : 1.0;
    }
    for (i32 k = 0; k < n; k++) {
        standardise(net, x + (size_t)k * INPUTS);
        y[k] = (y[k] - net->rank_mean) / net->rank_spread;
    }
    random_state = seed * 0x9E3779B97F4A7C15ULL + 0x1234567;
    const i32 fan_in[3] = {INPUTS, HIDDEN1, HIDDEN2}, fan_out[3] = {HIDDEN1, HIDDEN2, 1};
    const i32 n_weights[3] = {HIDDEN1 * INPUTS, HIDDEN2 * HIDDEN1, HIDDEN2}, n_biases[3] = {HIDDEN1, HIDDEN2, 1};
    static bool decays[WEIGHTS];   /* weight decay on the weights, not the biases */
    for (i32 layer = 0, at = 0; layer < 3; layer++) {
        f64 limit = sqrt(6.0 / (fan_in[layer] + fan_out[layer]));
        for (i32 k = 0; k < n_weights[layer]; k++, at++) { net->w[at] = (2 * random_unit() - 1) * limit; decays[at] = true; }
        for (i32 k = 0; k < n_biases[layer]; k++, at++) { net->w[at] = 0; decays[at] = false; }
    }
    /* --monotone (monotonic network, Sill 1998; Daniels & Velikova 2010): weights >= 0 from the quality inputs, and
       between the layers and to the output; tanh rises, so the grade never falls as a quality input rises, whatever
       the free inputs are. Constrained weights start positive and are clipped at 0 after every step. */
    static bool keep_positive[WEIGHTS];
    memset(keep_positive, 0, sizeof keep_positive);
    if (mono_net) {
        for (i32 j = 0; j < HIDDEN1; j++)
            for (i32 k = 0; k < INPUTS; k++) keep_positive[j * INPUTS + k] = mono_input(k);
        i32 w2 = HIDDEN1 * INPUTS + HIDDEN1, w3 = w2 + HIDDEN2 * HIDDEN1 + HIDDEN2;
        for (i32 k = 0; k < HIDDEN2 * HIDDEN1; k++) keep_positive[w2 + k] = true;
        for (i32 k = 0; k < HIDDEN2; k++) keep_positive[w3 + k] = true;
        for (i32 k = 0; k < WEIGHTS; k++) if (keep_positive[k]) net->w[k] = fabs(net->w[k]);
    }
    static f64 grad[WEIGHTS], m[WEIGHTS], v[WEIGHTS];
    memset(m, 0, sizeof m);
    memset(v, 0, sizeof v);
    /* --ai-weight W: each AI game (declared 12) seen W times an epoch (few next to the human games) */
    i32 n_ai = 0, n_all = n;
    for (i32 k = 0; k < n; k++) n_ai += players[rows[k]].p[0].declared >= AI_LEVEL;
    if (ai_weight > 1) n_all += (ai_weight - 1) * n_ai;
    i32 *pick = xrealloc(NULL, (size_t)n_all * sizeof *pick);
    for (i32 k = 0, at = n; k < n; k++) {
        pick[k] = k;
        if (players[rows[k]].p[0].declared >= AI_LEVEL)
            for (i32 r = 1; r < ai_weight; r++) pick[at++] = k;
    }
    n = n_all;   /* from here, the epoch's draws */
    i64 step = 0, steps = (i64)epochs * ((n + BATCH - 1) / BATCH);
    for (i32 epoch = 0; epoch < epochs; epoch++) {
        for (i32 k = n - 1; k > 0; k--) {   /* a new order every epoch */
            i32 j = (i32)(random_unit() * (k + 1)), t = pick[k];
            pick[k] = pick[j];
            pick[j] = t;
        }
        for (i32 from = 0; from < n; from += BATCH) {
            i32 to = from + BATCH < n ? from + BATCH : n;
            memset(grad, 0, sizeof grad);
            for (i32 k = from; k < to; k++) forward(net, x + (size_t)pick[k] * INPUTS, y[pick[k]], grad);
            step++;
            f64 rate = 0.002 * 0.5 * (1 + cos(3.14159265358979323846 * (f64)step / (f64)steps));   /* fades to 0 */
            f64 fix1 = 1 - pow(0.9, (f64)step), fix2 = 1 - pow(0.999, (f64)step);
            for (i32 k = 0; k < WEIGHTS; k++) {   /* Adam */
                f64 g = grad[k] / (to - from) + (decays[k] ? 1e-4 * net->w[k] : 0.0);
                m[k] = 0.9 * m[k] + 0.1 * g;
                v[k] = 0.999 * v[k] + 0.001 * g * g;
                net->w[k] -= rate * (m[k] / fix1) / (sqrt(v[k] / fix2) + 1e-8);
                if (keep_positive[k] && net->w[k] < 0) net->w[k] = 0;
            }
        }
    }
    free(rows); free(x); free(y); free(pick);
}

static void write_network(const Network *net, const char *path, i32 games, f64 cv_rmse) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    char created[32], name[64];
    time_t now = time(NULL);
    strftime(created, sizeof created, "%Y-%m-%d %H:%M", localtime(&now));
    fprintf(f, "{\n \"kind\": \"%s\",\n \"version\": 4,", MODEL_KIND);
    fprintf(f, "\n \"created\": \"%s\",\n \"trained_on_games\": %d,\n", created, games);
    fprintf(f, " \"layers\": [%d, %d, %d, 1],\n \"activation\": \"tanh\",\n \"cv_rmse\": ", INPUTS, HIDDEN1, HIDDEN2);
    if (isnan(cv_rmse)) fputs("null", f); else put_number(f, cv_rmse);
    fputs(",\n \"rank_mean\": ", f); put_number(f, net->rank_mean);
    fputs(",\n \"rank_spread\": ", f); put_number(f, net->rank_spread);
    fputs(",\n \"inputs\": [", f);
    for (i32 k = 0; k < INPUTS; k++) {
        feature_name(k, name, sizeof name);
        fprintf(f, "%s\n  {\"name\": \"%s\", \"mean\": ", k ? "," : "", name);
        put_number(f, net->mean[k]);
        fputs(", \"spread\": ", f);
        put_number(f, net->spread[k]);
        fputc('}', f);
    }
    fputs("\n ],\n \"weights\": [", f);   /* layer 1 rows then biases, layer 2 rows then biases, output then bias */
    for (i32 k = 0; k < WEIGHTS; k++) {
        fputs(k ? (k % 8 ? ", " : ",\n  ") : "\n  ", f);
        put_number(f, net->w[k]);
    }
    fputs("\n ]\n}\n", f);
    fclose(f);
}

#ifndef RANK_NN_NO_MAIN   /* src/rank_grade.c includes this file for its network code only */
static bool write_all(int fd, const void *p, size_t n) {
    for (const char *c = p; n; ) { ssize_t w = write(fd, c, n); if (w <= 0) return false; c += w; n -= (size_t)w; }
    return true;
}
static bool read_all(int fd, void *p, size_t n) {
    for (char *c = p; n; ) { ssize_t r = read(fd, c, n); if (r <= 0) return false; c += r; n -= (size_t)r; }
    return true;
}
static i32 *oof_at, n_oof;   /* --oof: the folds' grades of their held-out games */
static f64 *oof_rank;
/* --fold-spread: the fold networks, kept; the grade table's disagreement column = their ranks' spread (SD) for each
   player, the raw material of a ± (as Zhangqi's grades give one) */
static Network fold_nets[64];
static bool fold_spread;

static f64 spread_of(const Player *p) {
    f64 sum = 0, sq = 0;
    for (i32 k = 0; k < n_folds; k++) sum += predict(&fold_nets[k], p);
    f64 mean = sum / n_folds;
    for (i32 k = 0; k < n_folds; k++) sq += pow(predict(&fold_nets[k], p) - mean, 2);
    return sqrt(sq / (n_folds - 1));
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fputs("usage: rank_nn OUT.json --report REP.csv... --engine ER.csv... --extra VOL.csv... --levels LV.csv...\n"
              "                [--grade PERF.csv] [--oof OOF.csv] [--folds 5] [--epochs 60] [--train-servers fox]\n", stderr);
        return 2;
    }
    const char *grade_path = NULL, *oof_path = NULL, *player_folds_path = NULL;
    i32 epochs = 60;
    for (i32 pass = 0; pass < 2; pass++) {   /* reports first: the other tables attach to their players */
        const char *kind = "";
        for (i32 k = 2; k < argc; k++) {
            if (strncmp(argv[k], "--", 2) == 0) { kind = argv[k]; continue; }
            bool report = strcmp(kind, "--report") == 0;
            if (report != (pass == 0)) continue;
            if (report) load_report(argv[k]);
            else if (strcmp(kind, "--engine") == 0) load_engine(argv[k]);
            else if (strcmp(kind, "--levels") == 0) load_levels(argv[k]);
            else if (strcmp(kind, "--extra") == 0) load_extra(argv[k]);
            else if (strcmp(kind, "--grade") == 0) grade_path = argv[k];
            else if (strcmp(kind, "--oof") == 0) oof_path = argv[k];
            else if (strcmp(kind, "--train-servers") == 0) train_only = argv[k];
            else if (strcmp(kind, "--label-top") == 0) label_top = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--ai-weight") == 0) ai_weight = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--inputs") == 0) input_keys = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--monotone") == 0) mono_net = strtol(argv[k], NULL, 10) != 0;
            else if (strcmp(kind, "--loss-shares") == 0) loss_shares = strtol(argv[k], NULL, 10) != 0;
            else if (strcmp(kind, "--folds") == 0) n_folds = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--epochs") == 0) epochs = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--fold-spread") == 0) fold_spread = strtol(argv[k], NULL, 10) != 0;
            else if (strcmp(kind, "--player-folds") == 0) player_folds_path = argv[k];
#ifdef CUSTOM_OPTION
            else if (strcmp(kind, CUSTOM_OPTION) == 0) custom_load(argv[k]);
#endif
            else die("unknown option", kind);
        }
    }
    if (!phase_rows[0]) die("no game rows in the reports", NULL);
    if (n_folds > 64) die("at most 64 folds", NULL);
    if (fold_spread && n_folds < 2) die("--fold-spread needs the folds (--folds 2 or more)", NULL);
    if (player_folds_path) player_folds(player_folds_path);
    static Network net;
    f64 cv_rmse = NONE;
    bool final_done = false;   /* the whole-data model already trained (during the folds) */
    if (n_folds > 1) {
        Errors curves_errors[GROUPS] = {0}, net_errors[GROUPS] = {0};
        char title[96];
        cross_validate(true, curves_errors);
        build(true);   /* the players' order and the rank-gap flags, for the network's folds */
        /* The folds in parallel: each fold trains in a forked child
           (its own copy of the data and of train()'s buffers; the same seed as before, so the same network) and sends
           its errors back through a pipe; the errors are sums, so adding them up gives the same totals. At most
           MAX_PROCS processes at once (4, the machine's budget): the parent trains the final model meanwhile. */
        enum { MAX_PROCS = 4 };
        pid_t pid[64];
        int pipe_of[64];
        i32 started = 0, finished = 0;
        while (finished < n_folds) {
            while (started < n_folds && started - finished < MAX_PROCS - (final_done ? 0 : 1)) {
                int fd[2];
#if !PLAT_HAS_FORK
                fd[0] = -1;
                fd[1] = plat_temp_fd();
                if (fd[1] < 0) die("cannot make a temporary file", NULL);
                pid[started] = 0;   /* the "child" is this process */
#else
                if (pipe(fd) != 0) die("pipe failed", NULL);
                pid[started] = fork();
                if (pid[started] < 0) die("fork failed", NULL);
#endif
                if (pid[started] == 0) {   /* the child: one fold */
#if PLAT_HAS_FORK
                    close(fd[0]);
#endif
                    holdout = started;
                    static Network fold_net;
                    Errors e[GROUPS] = {0};
                    train(&fold_net, epochs, 1 + (u64)holdout);
                    /* the errors, then (--oof) each held-out game's grade: (player index, rank) pairs, count first */
                    i32 n_out = 0, *out_at = xrealloc(NULL, (size_t)(phase_rows[0] + 1) * sizeof *out_at);
                    f64 *out_rank = xrealloc(NULL, (size_t)(phase_rows[0] + 1) * sizeof *out_rank);
                    for (i32 k = 0; k < phase_rows[0]; k++) {
                        i32 at = order[0][k];
                        if (eligible(&players[at], at, 0) && fold_of(&players[at]) == holdout && player_used(&players[at])) {
                            f64 r = predict(&fold_net, &players[at]);
                            errors_add(e, players[at].p[0].declared, r);
                            out_at[n_out] = at;
                            out_rank[n_out++] = r;
                        }
                    }
                    bool ok = write_all(fd[1], e, sizeof e) && write_all(fd[1], &n_out, sizeof n_out)
                              && write_all(fd[1], out_at, (size_t)n_out * sizeof *out_at)
                              && write_all(fd[1], out_rank, (size_t)n_out * sizeof *out_rank)
                              && write_all(fd[1], &fold_net, sizeof fold_net);   /* --fold-spread */
#if !PLAT_HAS_FORK
                    free(out_at); free(out_rank);
                    if (!ok || lseek(fd[1], 0, SEEK_SET) != 0) die("a fold failed", NULL);
                    fd[0] = fd[1];   /* the parent reads it back from the start */
                    fd[1] = -1;
#else
                    _exit(ok ? 0 : 1);
#endif
                }
                if (fd[1] >= 0) close(fd[1]);
                pipe_of[started++] = fd[0];
            }
            if (!final_done) {   /* the whole-data model, while the first folds train */
                holdout = -1;
                train(&net, epochs, 0);
                final_done = true;
                continue;
            }
            Errors e[GROUPS];
            i32 n_out = 0;
            if (!read_all(pipe_of[finished], e, sizeof e) || !read_all(pipe_of[finished], &n_out, sizeof n_out)
                || n_out < 0 || n_out > phase_rows[0])
                die("a fold failed", NULL);
            oof_at = xrealloc(oof_at, (size_t)(n_oof + n_out + 1) * sizeof *oof_at);
            oof_rank = xrealloc(oof_rank, (size_t)(n_oof + n_out + 1) * sizeof *oof_rank);
            if (!read_all(pipe_of[finished], oof_at + n_oof, (size_t)n_out * sizeof *oof_at)
                || !read_all(pipe_of[finished], oof_rank + n_oof, (size_t)n_out * sizeof *oof_rank)
                || !read_all(pipe_of[finished], &fold_nets[finished], sizeof fold_nets[finished]))
                die("a fold failed", NULL);
            n_oof += n_out;
            close(pipe_of[finished]);
#if PLAT_HAS_FORK
            int status;
            waitpid(pid[finished], &status, 0);
#endif
            for (i32 g = 0; g < GROUPS; g++) {
                net_errors[g].n += e[g].n;
                net_errors[g].within += e[g].within;
                net_errors[g].abs_sum += e[g].abs_sum;
                net_errors[g].sq_sum += e[g].sq_sum;
                net_errors[g].sum += e[g].sum;
            }
            finished++;
        }
        holdout = -1;
        snprintf(title, sizeof title, "V3 rank curves, %d-fold cross-validation by game:", n_folds);
        errors_print(curves_errors, title);
        snprintf(title, sizeof title, "%s, the same folds:", MODEL_TITLE);
        errors_print(net_errors, title);
        cv_rmse = sqrt(net_errors[0].sq_sum / (f64)net_errors[0].n);
        if (oof_path) {   /* file,color,declared,rank: the held-out grades, for calibration */
            FILE *f = fopen(oof_path, "wb");
            if (!f) die("cannot write", oof_path);
            fputs("file,color,declared,rank\n", f);
            for (i32 k = 0; k < n_oof; k++) {
                const Player *p = &players[oof_at[k]];
                fprintf(f, "%s,%c,%.0f,%.3f\n", p->file, p->color, p->p[0].declared, oof_rank[k]);
            }
            if (fclose(f) != 0) die("cannot write", oof_path);
        }
    }
    if (oof_path && n_oof == 0) die("--oof needs the folds (--folds 2 or more)", NULL);
    if (!final_done) {
        build(true);
        train(&net, epochs, 0);
    }
    write_network(&net, argv[1], trained_games(), cv_rmse);
    printf("rank network -> %s: %d training games, %d inputs, %d weights\n", argv[1], trained_games(), INPUTS, WEIGHTS);
    if (grade_path) {
        FILE *f = fopen(grade_path, "wb");
        if (!f) die("cannot write", grade_path);
        i32 graded = 0;
        fputs("file,color,declared,performance,performance_sd,profile_rank,disagreement\r\n", f);
        for (i32 k = 0; k < phase_rows[0]; k++, graded++) {
            const Player *p = &players[order[0][k]];
            if (!player_used(p)) { graded--; continue; }
            fprintf(f, "%s,%c,", p->file, p->color);
            if (!isnan(p->p[0].declared)) fprintf(f, "%d", (i32)p->p[0].declared);
            fprintf(f, ",%.2f,", predict(&net, p));
            if (!isnan(cv_rmse)) fprintf(f, "%.2f", cv_rmse);   /* the network's error on unseen games */
            fputs(",,", f);
            if (fold_spread) fprintf(f, "%.3f", spread_of(p));
            fputs("\r\n", f);
        }
        fclose(f);
        printf("graded %d players -> %s\n", graded, grade_path);
    }
    return 0;
}
#endif
