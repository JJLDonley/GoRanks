/* rank_mmg: rank_mm.c (unchanged there) with ONE change, the move-grade network (GRMM_MOVEGRADE 1, set by rank_mg2.c): every move gets a grade of
 * its own, from its encoding alone (16 -> 24 -> 12 -> 1). A group of moves is graded by the attention-weighted average of its moves' grades: the
 * weight of a move is exp(attention score), normalised over the group. The whole game, each phase and any stretch of moves are that same sum over
 * different moves. The overall head and the phase heads of rank_mm are not used (their weights stay in the file, unread), and no whole-game or
 * per-phase measure is read: a grade comes from the moves alone. Training is rank_mm's comparison training (GRMM_RANKING 1), unchanged.
 * Things that are not the model: --seed N starts the final model from another seed (0 as before); --grade also writes each side's own score per
 * phase (z_overall .. z_end, 4 decimals; a phase needs 20+ moves, the overall the opening and the middle); a training may have as few as 4 sides (the
 * contract's small trainings); --attention's rows end with the move's own grade (score), and --cal FILE.csv writes the score -> rank points
 * (phase,score,rank), so that a stretch's grade can be read: sum(weight x score) / sum(weight) over its moves, then through the points.
 * What follows describes the program it was copied from.
 *
 * rank_mm: MM1, a merged model of per-move and per-game inputs, parallel to BL1. One network that reads both kinds of input and is trained once:
 *   - every move of the player (src/rank_moves.c's RANK_MOVES_DUMP: 30 numbers per move, engine and the 17 HumanSL
 *     profiles) through a small encoder shared by all moves: 30 -> 32 -> 16, tanh
 *   - the encodings averaged per phase (opening 1-60, middle 61-150, end 151+) and over the whole game
 *   - overall head: the four averages, the move counts and V4's 46 game-summary inputs (rank_nn.c) -> 48 -> 24 -> 1
 *   - a head per phase: that phase's average, its move count and V4's 8 inputs of that phase -> 24 -> 12 -> 1, so a
 *     phase grade sees only that phase's play; graded when the side has 20+ moves in the phase (MIN_PHASE_MOVES)
 * Trained on the declared rank, all outputs at once (squared error, Adam, weight decay, fixed seeds), on V4's training
 * games, labels, AI weighting and folds (rank_nn.c / rank_train.c: the same loader, eligibility and fold_of).
 *
 *   rank_mm OUT.bin --report REP.csv --engine ER.csv --extra VOL.csv --levels LV.csv --moves DUMP.f32
 *           [--oof OOF.csv] [--grade GRADE.csv] [--folds 5] [--epochs 30] [--train-servers fox,pro,cgos]
 *           [--label-top 12] [--ai-weight 5]
 *
 * DUMP.f32 and DUMP.f32.players.csv come from rank_moves (RANK_MOVES_DUMP=DUMP.f32). --oof: each training player's
 * grades from the fold that held it out (file,color,declared,overall,opening,middle,end); --grade: the final model's
 * grades of every player with moves (file,color,phase,grmmv1). OUT.bin: the weights and the standardisation.
 *
 *   rank_mm NET.bin --apply --report ... --moves DUMP.f32 --grade GRADE.csv
 *   rank_ls2 NET.bin --apply --report ... --moves DUMP.f32 --rechart OUT.bin   the same scale, read by the rank averages:
 *           each declared rank's average position is that rank, straight lines between (no training);
 *           --ai-level SIDES.csv (file,color): only these sides set the AI level
 * grades with a saved model, no training: every player in DUMP.f32 that the reports know (new games: score them,
 * add their rows to the reports, dump their moves with rank_moves; models/MM2-C-040/README.md). NET.bin is read, not written. */
/*
 * Memory (one process, its peak known before launch; an earlier run was reaped for memory, 2026-12-07): the
 * move features are standardised while the file streams in and kept as 16-bit integers (x 1000: 0.001 steps, range
 * +-32), about 340 MB for 5.7 million moves; the folds and the final model train one after another in this process.
 * Build: make (or cc -O3 -march=native -std=c17 -o rank_mm src/rank_mm.c -lm -lpthread) */
#define RANK_NN_NO_MAIN
#include "rank_nn.c"

#include <pthread.h>

typedef float f32;
typedef uint8_t u8;

/* MM2 (src/rank_mm2.c) defines MF 34 and GRMM_ATTENTION 1 before including this file: the dump's lead / flip /
   blown-win / result signals, and next to each average an attention-weighted one (a learned score per move,
   softmax over the moves of the phase or game: critical moves can count more, moves in decided positions less). */
#ifndef MF
#define MF 30                 /* the dump's move features (rank_moves.c MOVE_FEATURES at MM1's dump) */
#endif
#ifndef GRMM_ATTENTION
#define GRMM_ATTENTION 0
#endif
#ifndef GRMM_NAME
#define GRMM_NAME "MM1"
#endif
/* MM7 (src/rank_mm7.c) defines GRMM_RANKING 1: trained on comparisons instead of the declared rank itself. Within
   each batch, every pair of games with different declared ranks is one comparison (the higher declared rank should
   score higher; logistic loss on the score difference), so only the ranks' order is a target, not their spacing.
   After training, the scores are turned into ranks by where each declared rank's training games score (CAL_MAX).
   GRMM_RANKING 2, the learned scale (experiment): no declared rank and no result in training. Each side's moves are
   split at random into two halves (a new split every epoch); the network scores both. Within a batch, the order of
   the first halves' scores is the target for the second halves' and back (logistic loss on each pair, the other
   half's order as its sign): the network must find what is steady in a side's play, its own scale. The side's
   whole-game measures (V4 inputs) are left out, the same for both halves (they would match without the moves); blank
   the result column with GRMM_MASK. Ranks only afterwards: the scale turned the way the declared ranks rise, then
   read as GRMM_RANKING 1. */
#ifndef GRMM_RANKING
#define GRMM_RANKING 0
#endif
#ifndef GRMM_MOVEGRADE
#define GRMM_MOVEGRADE 0
#endif
#if GRMM_MOVEGRADE && (GRMM_RANKING != 1 || !GRMM_ATTENTION)
#error the move-grade network is comparison-trained and needs the attention score
#endif
#define CAL_MAX 64
#define POOLS (1 + GRMM_ATTENTION)   /* the average, and the attention-weighted average */
#ifndef DUMP_STRIDE
#define DUMP_STRIDE (2 + MF)   /* a dump row: index, phase, MF signals (and, from MM3's dump on, the cells) */
#endif
#define DUMP_COLS DUMP_STRIDE
#define E1 32
#define E2 16
#define NQ 4                  /* overall + 3 phases */
#define V4N V4_INPUTS
#define OIN (NQ * E2 * POOLS + NQ + V4N)
#define OH1 48
#define OH2 24
#define PIN (E2 * POOLS + 1 + PHASE_MEASURES)
#define PH1 24
#define PH2 12
#define MH1 24                /* the move head (GRMM_MOVEGRADE): a move's encoding -> MH1 -> MH2 -> its grade */
#define MH2 12
#define MIN_PHASE_MOVES 20
#define QSCALE 1000.0         /* the stored move features: standardised x QSCALE, as int16 */

/* the weights, one flat array: encoder, overall head, three phase heads */
enum {
    W_E1 = 0, B_E1 = W_E1 + E1 * MF, W_E2 = B_E1 + E1, B_E2 = W_E2 + E2 * E1,
    W_AT = B_E2 + E2,         /* the attention score: W_AT . encoding (GRMM_ATTENTION) */
    W_O1 = W_AT + E2 * GRMM_ATTENTION, B_O1 = W_O1 + OH1 * OIN, W_O2 = B_O1 + OH1, B_O2 = W_O2 + OH2 * OH1, W_O3 = B_O2 + OH2,
    B_O3 = W_O3 + OH2, PHEAD = B_O3 + 1,
    P_W1 = 0, P_B1 = P_W1 + PH1 * PIN, P_W2 = P_B1 + PH1, P_B2 = P_W2 + PH2 * PH1, P_W3 = P_B2 + PH2, P_B3 = P_W3 + PH2,
    PHEAD_SIZE = P_B3 + 1,
    W_G = PHEAD + 3 * PHEAD_SIZE,   /* the learned scale: one weight per move signal (softmax x MF: they average 1) */
    W_M1 = W_G + MF * (GRMM_RANKING == 2), B_M1 = W_M1 + MH1 * E2, W_M2 = B_M1 + MH1, B_M2 = W_M2 + MH2 * MH1, W_M3 = B_M2 + MH2, B_M3 = W_M3 + MH2,
    NW = GRMM_MOVEGRADE ? B_M3 + 1 : W_M1
};

typedef struct {
    f64 w[NW];
    f64 mf_mean[MF], mf_spread[MF];   /* move features */
    f64 v4_mean[V4N], v4_spread[V4N];
    f64 rank_mean, rank_spread;
#if GRMM_RANKING
    /* score -> rank, per output: the training games' mean score per declared rank, made rising (pooled adjacent
       violators); a grade is read off by linear interpolation between these points */
    f64 cal_s[NQ][CAL_MAX], cal_r[NQ][CAL_MAX];
    i32 cal_n[NQ];
#endif
#if GRMM_RANKING == 2
    f64 cal_sign[NQ];   /* +1 / -1: the scale's direction, as the declared ranks rise */
    uint32_t opts;           /* the learned scale's design: O_WN, O_TIE, O_BND, O_LAD (per model: --multi's third field) */
#endif
} Net;
#define SCALE (GRMM_RANKING == 2)
/* GRMM_WNORM 1 (the learned scale): each signal's first-layer connections keep a fixed total strength (weight
   normalisation), so its learned weight (W_G) is the only volume knob a signal has; the weights learn 10x faster. */
#ifndef GRMM_WNORM
#define GRMM_WNORM 0
#endif
/* the design options, per model at run time; GRMM_WNORM etc. give a binary's default */
enum { O_WN = 1, O_TIE = 2, O_BND = 4, O_LAD = 8, O_PHASES = 16, O_CONF = 32, O_PLAY = 128 };
/* O_PLAY: the scale from the play alone (rank_play.h). O_PHASES: the overall is 20 / 40 / 40 % of the phases (phase_share).
   O_CONF: positions held to the middle of the scale when the game had few hard, close moves (confidence) */
static _Thread_local uint32_t cur_opts;
#define WN (SCALE && (cur_opts & O_WN))
/* GRMM_TIE_HUMAN 1 (the learned scale): the 17 human profiles (signals 11..27) share one weight: one instrument, its
   pattern across the ranks kept whole */
#ifndef GRMM_TIE_HUMAN
#define GRMM_TIE_HUMAN 0
#endif
/* GRMM_BOUNDED 1 (the learned scale): the grade itself lives between -15 (the worst) and 12 (AI): -15 + 27 sigmoid(out);
   the comparisons place players inside those limits, and the position is the grade (no reading against the ranks) */
#ifndef GRMM_BOUNDED
#define GRMM_BOUNDED 0
#endif
#define BND (SCALE && (cur_opts & O_BND))
#define BY_PHASE (SCALE && (cur_opts & O_PHASES))
#define BND_LO (-15.0)
#define BND_HI 12.0
static f64 bound_of(f64 o) { return BND_LO + (BND_HI - BND_LO) / (1 + exp(-o)); }
static f64 bound_slope(f64 o) { f64 s = 1 / (1 + exp(-o)); return (BND_HI - BND_LO) * s * (1 - s); }
#define TIE_FROM 11
#define TIE_TO 27
#define TIED(i) (SCALE && (cur_opts & O_TIE) && (i) >= TIE_FROM && (i) <= TIE_TO && (i) < MF)
#define WN_C (sqrt(6.0 / (MF + E1)) * sqrt(E1 / 3.0))   /* a column's strength: the start's expected (Xavier) */

/* the moves, grouped by player (rank_nn's player index) */
static int16_t *mv;        /* [row][MF], standardised x QSCALE */
static u8 *mv_phase;
static bool keep_move_info;   /* --attention: each move's number and points lost, for the per-move output */
static uint16_t *mv_number;        /* the game's move number (1 = the first move of the game) */
static f32 *mv_loss;          /* points lost by the move */
static i32 *mv_start, *mv_count, (*ph_count)[3];
static i32 *game_len;   /* the last move of the side's game, by either side (RANK_PHASE_CURVE) */
static i32 by_file(const void *a, const void *b) { return strcmp(players[*(const i32 *)a].file, players[*(const i32 *)b].file); }
static f64 move_mean[MF], move_spread[MF];   /* the standardisation (all moves: inputs only, no labels) */
static const f64 *fixed_mean, *fixed_spread;  /* --apply: the saved model's standardisation instead */

static void load_moves(const char *path) {
    char idx_path[4096];
    snprintf(idx_path, sizeof idx_path, "%s.players.csv", path);
    FILE *f = fopen(idx_path, "rb");
    if (!f) die("cannot read", idx_path);
    i32 cap = 0, *map = NULL;   /* rank_moves' index -> rank_nn's */
    char line[4096];
    if (!fgets(line, sizeof line, f)) die("empty", idx_path);
    i32 matched = 0, listed = 0;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *a = strtok(line, ","), *file = strtok(NULL, ","), *color = strtok(NULL, ",");
        if (!a || !file || !color) continue;
        i32 k = (i32)strtol(a, NULL, 10);
        if (k >= cap) { i32 old = cap; cap = k * 2 + 1024; map = xrealloc(map, (size_t)cap * sizeof *map); for (i32 j = old; j < cap; j++) map[j] = -1; }
        map[k] = find_player(file, color[0], false);
        listed++;
        matched += map[k] >= 0;
    }
    fclose(f);
    fprintf(stderr, "move dump: %d players listed, %d in the tables\n", listed, matched);
    f = fopen(path, "rb");
    if (!f) die("cannot read", path);
    fseeko(f, 0, SEEK_END);   /* 64-bit: a dump can pass 2 GB (Windows' ftell is 32-bit) */
    i64 rows = (i64)ftello(f) / (i64)(DUMP_COLS * sizeof(f32));
    fseek(f, 0, SEEK_SET);
    mv_start = xrealloc(NULL, (size_t)n_players * sizeof *mv_start);
    mv_count = xrealloc(NULL, (size_t)n_players * sizeof *mv_count);
    ph_count = xrealloc(NULL, (size_t)n_players * sizeof *ph_count);
    memset(mv_count, 0, (size_t)n_players * sizeof *mv_count);
    game_len = xrealloc(NULL, (size_t)n_players * sizeof *game_len);
    memset(game_len, 0, (size_t)n_players * sizeof *game_len);
    memset(ph_count, 0, (size_t)n_players * sizeof *ph_count);
    /* two streamed passes: count and sum (the standardisation), then place (a counting sort by player) */
    f32 row[DUMP_COLS];
    f64 sum[MF] = {0}, sq[MF] = {0};
    i64 used = 0;
    for (i64 r = 0; r < rows; r++) {
        if (fread(row, sizeof row, 1, f) != 1) die("short read", path);
        i32 k = (i32)row[0], at = k >= 0 && k < cap ? map[k] : -1;
        if (at < 0) continue;
        mv_count[at]++; ph_count[at][(i32)row[1]]++; used++;
        { i32 last = (i32)lround(row[2 + 10] * 300) + 1; if (last > game_len[at]) game_len[at] = last; }   /* signal 10 = move index (from 0) / 300 */
        for (i32 j = 0; j < MF; j++) { sum[j] += row[2 + j]; sq[j] += (f64)row[2 + j] * row[2 + j]; }
    }
    for (i32 j = 0; j < MF; j++) {
        f64 m = used ? sum[j] / (f64)used : 0, var = used ? sq[j] / (f64)used - m * m : 0;
        move_mean[j] = fixed_mean ? fixed_mean[j] : m;
        move_spread[j] = fixed_spread ? fixed_spread[j] : var > 1e-12 ? sqrt(var) : 1;
    }
    {   /* both sides of a game get the later last move */
        i32 *ix = xrealloc(NULL, (size_t)n_players * sizeof *ix);
        for (i32 k = 0; k < n_players; k++) ix[k] = k;
        qsort(ix, (size_t)n_players, sizeof *ix, by_file);
        for (i32 a = 0, b; a < n_players; a = b) {
            i32 most = 0;
            for (b = a; b < n_players && !strcmp(players[ix[b]].file, players[ix[a]].file); b++) if (game_len[ix[b]] > most) most = game_len[ix[b]];
            for (i32 i = a; i < b; i++) game_len[ix[i]] = most;
        }
        free(ix);
    }
    i64 total = 0;
    for (i32 k = 0; k < n_players; k++) { mv_start[k] = (i32)total; total += mv_count[k]; }
    mv = xrealloc(NULL, (size_t)total * MF * sizeof *mv);
    mv_phase = xrealloc(NULL, (size_t)total);
    if (keep_move_info) {
        mv_number = xrealloc(NULL, (size_t)total * sizeof *mv_number);
        mv_loss = xrealloc(NULL, (size_t)total * sizeof *mv_loss);
    }
    i32 *fill = xrealloc(NULL, (size_t)n_players * sizeof *fill);
    memset(fill, 0, (size_t)n_players * sizeof *fill);
    /* GRMM_MASK="11-29,35-63" (experiment): those signals blanked (stored as their mean, 0): which inputs matter */
    bool masked[MF] = {0};
    for (const char *mk = getenv("GRMM_MASK"); mk && *mk; ) {
        char *end;
        long a = strtol(mk, &end, 10), b = a;
        if (end == mk) die("GRMM_MASK: a list of columns or ranges, e.g. 11-29,35-63", NULL);
        if (*end == '-') { mk = end + 1; b = strtol(mk, &end, 10); }
        for (long c = a; c <= b; c++) if (c >= 0 && c < MF) masked[c] = true;
        mk = *end == ',' ? end + 1 : end;
        if (*end && *end != ',') die("GRMM_MASK: a list of columns or ranges, e.g. 11-29,35-63", NULL);
    }
    { i32 nm = 0; for (i32 j = 0; j < MF; j++) nm += masked[j]; if (nm) fprintf(stderr, "GRMM_MASK: %d of %d signals blanked\n", nm, MF); }
    fseek(f, 0, SEEK_SET);
    for (i64 r = 0; r < rows; r++) {
        if (fread(row, sizeof row, 1, f) != 1) die("short read", path);
        i32 k = (i32)row[0], at = k >= 0 && k < cap ? map[k] : -1;
        if (at < 0) continue;
        i64 to = (i64)mv_start[at] + fill[at]++;
        for (i32 j = 0; j < MF; j++) {
            f64 z = masked[j] ? 0 : (row[2 + j] - move_mean[j]) / move_spread[j] * QSCALE;
            mv[to * MF + j] = (int16_t)(z > 32767 ? 32767 : z < -32767 ? -32767 : lround(z));
        }
        mv_phase[to] = (u8)row[1];
        if (keep_move_info) {   /* signal 10 = move index (from 0) / 300; signal 0 = log(1 + points lost) */
            mv_number[to] = (uint16_t)lround(row[2 + 10] * 300 + 1);
            mv_loss[to] = (f32)expm1(row[2]);
        }
    }
    fclose(f);
    free(fill); free(map);
    fprintf(stderr, "move dump: %lld moves of %lld rows, %.0f MB in memory\n", (long long)total, (long long)rows,
            (f64)total * MF * sizeof *mv / 1e6);
}

static f64 *v4x;   /* [player][V4N], standardised */

/* V4's inputs, standardised over the training-eligible players (inputs only); saved: the net's own standardisation */
static void prepare_v4(Net *net, bool saved) {
    v4x = xrealloc(NULL, (size_t)n_players * V4N * sizeof *v4x);
    for (i32 k = 0; k < n_players; k++) features(&players[k], v4x + (size_t)k * V4N);
    for (i32 j = 0; j < V4N; j++) {
        if (saved) {
            for (i32 k = 0; k < n_players; k++) {
                f64 *x = &v4x[(size_t)k * V4N + j];
                *x = isnan(*x) ? 0 : (*x - net->v4_mean[j]) / net->v4_spread[j];
            }
            continue;
        }
        f64 s = 0, ss = 0;
        i32 n = 0;
        for (i32 k = 0; k < n_players; k++) { f64 x = v4x[(size_t)k * V4N + j]; if (eligible(&players[k], k, 0) && !isnan(x)) { s += x; n++; } }
        net->v4_mean[j] = n ? s / n : 0;
        for (i32 k = 0; k < n_players; k++) { f64 x = v4x[(size_t)k * V4N + j]; if (eligible(&players[k], k, 0) && !isnan(x)) ss += (x - net->v4_mean[j]) * (x - net->v4_mean[j]); }
        net->v4_spread[j] = n && ss > 0 ? sqrt(ss / n) : 1;
        for (i32 k = 0; k < n_players; k++) {
            f64 *x = &v4x[(size_t)k * V4N + j];
            *x = isnan(*x) ? 0 : (*x - net->v4_mean[j]) / net->v4_spread[j];
        }
    }
}

static bool phase_graded(i32 k, i32 q) { return q == 0 ? mv_count[k] > 0 : ph_count[k][q - 1] >= MIN_PHASE_MOVES; }

/* one player through the network: out[q] (standardised ranks; NAN when not graded). With grad: adds d(loss)/d(w)
   for the standardised target y (all outputs graded for that player). */
typedef struct { f64 *h1, *h2, *sc, *g1, *g2, *gv; i32 cap; const f64 *dq; i32 half; u64 key; const u8 *mask; } Scratch;   /* g1, g2, gv: the move head and each move's grade (GRMM_MOVEGRADE) */
static u64 final_seed;             /* --seed: the final model's start */
/* --multi: this thread's model's blanked signals (a Scratch without its own mask uses them) and its name for the log */
static _Thread_local const u8 *cur_mask;
static bool scale_ranks;   /* GRMM_SCALE_RANKS: the learned scale tied to the declared ranks (no halves): see train_mm */
static _Thread_local char cur_tag[160];
/* GRMM_BLANK (a program's default, e.g. {29, 33}): the signals blanked when no --multi mask is given, so a saved model
   is graded with the inputs it was trained on (the model file does not record its mask) */
#ifdef GRMM_BLANK
static const u8 *default_mask(void) {
    static u8 m[MF];
    static const int b[] = GRMM_BLANK;
    for (size_t i = 0; i < sizeof b / sizeof *b; i++) m[b[i]] = 1;
    return m;
}
#define DEFAULT_MASK default_mask()
#else
#define DEFAULT_MASK NULL
#endif
/* dq: d(loss)/d(out[q]) given (GRMM_RANKING). The learned scale: with key, only half (0 / 1) of the moves, the split
   drawn from key; key 0 (a zeroed Scratch): all moves */

static bool used(const Scratch *s, i32 k, i32 m) {
    if (!SCALE || s->key == 0) return true;
    u64 x = s->key ^ ((u64)(uint32_t)k << 32 | (uint32_t)m);
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return (i32)(x & 1) == s->half;
}

static void gates(const f64 *w, f64 *g) {   /* the learned scale's signal weights: MF x softmax; else all 1 */
    if (!SCALE) { for (i32 i = 0; i < MF; i++) g[i] = 1; return; }
    f64 mx = -INFINITY, s = 0;
    for (i32 i = 0; i < MF; i++) { f64 l = w[W_G + (TIED(i) ? TIE_FROM : i)]; if (l > mx) mx = l; }
    for (i32 i = 0; i < MF; i++) { g[i] = exp(w[W_G + (TIED(i) ? TIE_FROM : i)] - mx); s += g[i]; }
    for (i32 i = 0; i < MF; i++) g[i] *= MF / s;
}

#if SCALE
/* O_PHASES: the overall is 20 % opening + 40 % middle + 40 % endgame. A phase counts from 20 moves of the player (phase_graded), the
   others rescaled to 1; a side under 20 in every phase: the phases it played. raw_z: the phases' positions of this thread's last run. */
static _Thread_local f64 raw_z[NQ];
/* RANK_PHASE_CURVE=1 (training and grading): the phases weighted by the length of the game, straight lines between the rows; the same
   table as research/scripts/pipeline/rc4.js. Row 0 - 2: no endgame grade (the last for any longer game). */
static const f64 LEN_CURVE[7][4] = {{102, .48, .52, 0}, {137, .30, .70, 0}, {189, .30, .70, 0},
    {190, 60 / 190., 90 / 190., 40 / 190.}, {215, 60 / 215., 90 / 215., 65 / 215.}, {245, .23, .44, .33}, {295, .18, .55, .27}};
static void length_share(i32 k, f64 *w) {
    bool end = phase_graded(k, 3);
    i32 a = end ? 3 : 0, b = end ? 6 : 2, i = a;
    f64 n = game_len[k];
    while (i < b && n > LEN_CURVE[i + 1][0]) i++;
    f64 u = i >= b || n <= LEN_CURVE[i][0] ? 0 : (n - LEN_CURVE[i][0]) / (LEN_CURVE[i + 1][0] - LEN_CURVE[i][0]);
    for (i32 q = 1; q < NQ; q++) w[q] = LEN_CURVE[i][q] + (u > 0 ? u * (LEN_CURVE[i + 1][q] - LEN_CURVE[i][q]) : 0);
}
static void phase_share(i32 k, f64 *sh) {
    f64 t = 0, W[NQ] = {0, 0.2, 0.4, 0.4};
    static i32 curve = -1;
    if (curve < 0) curve = getenv("RANK_PHASE_CURVE") != NULL;
    if (curve) length_share(k, W);
    sh[0] = 0;
    for (i32 q = 1; q < NQ; q++) { sh[q] = phase_graded(k, q) ? W[q] : 0; t += sh[q]; }
    if (t <= 0) for (i32 q = 1; q < NQ; q++) { sh[q] = ph_count[k][q - 1] > 0 ? W[q] : 0; t += sh[q]; }
    for (i32 q = 1; q < NQ; q++) sh[q] = t > 0 ? sh[q] / t : 0;
#ifdef OPENING_MAX20   /* MS2: the opening never over 20 %: with a phase missing, the others take the rest */
    if (!curve && sh[1] > 0.2 && sh[1] < 1) { f64 k2 = 0.8 / (1 - sh[1]); sh[1] = 0.2; for (i32 q = 2; q < NQ; q++) sh[q] *= k2; }
#endif
}
/* O_CONF: how much a game tells, its hard, close moves: each move 4 w (1 - w) x (1 - the 9d's largest probability), w the win rate (the
   same for a player ahead and behind). Positions are held to the middle by confidence(k) = it / (it + CONF); every move still counts. */
#define CONF 2.0
static f64 *hard_close;
static pthread_once_t hard_close_once = PTHREAD_ONCE_INIT;
static void hard_close_load(void) {
    f64 *h = xrealloc(NULL, (size_t)n_players * sizeof *h);
    for (i32 k = 0; k < n_players; k++) {
        h[k] = 0;
        for (i32 m = 0; m < mv_count[k]; m++) {
            const int16_t *xq = mv + ((size_t)mv_start[k] + m) * MF;
            f64 wr = xq[9] / QSCALE * move_spread[9] + move_mean[9], ob = xq[28] / QSCALE * move_spread[28] + move_mean[28];
            wr = wr < 0 ? 0 : wr > 1 ? 1 : wr; ob = ob < 0 ? 0 : ob > 1 ? 1 : ob;
            h[k] += 4 * wr * (1 - wr) * (1 - ob);
        }
        if (h[k] < 0.5) h[k] = 0.5;
    }
    hard_close = h;
}
static f64 confidence(i32 k) { pthread_once(&hard_close_once, hard_close_load); return hard_close[k] / (hard_close[k] + CONF); }
#endif

#if GRMM_MOVEGRADE
/* The move-grade network. Every move: its encoding (as rank_mm), its attention score, and its own grade from the move head. Every group (0: the
   whole game, 1..3: the phases): z = sum(e x grade) / sum(e) over the group's moves, e = exp(score - the group's highest score). */
static void run_mg(const Net *net, i32 k, f64 *out, f64 y, f64 *grad, Scratch *s) {
    const f64 *w = net->w;
    i32 n = mv_count[k];
    const u8 *mk = s->mask ? s->mask : cur_mask ? cur_mask : DEFAULT_MASK;
    if (n > s->cap) {
        s->cap = n * 2;
        s->h1 = xrealloc(s->h1, (size_t)s->cap * E1 * sizeof(f64)); s->h2 = xrealloc(s->h2, (size_t)s->cap * E2 * sizeof(f64));
        s->sc = xrealloc(s->sc, (size_t)s->cap * sizeof(f64));
        s->g1 = xrealloc(s->g1, (size_t)s->cap * MH1 * sizeof(f64)); s->g2 = xrealloc(s->g2, (size_t)s->cap * MH2 * sizeof(f64));
        s->gv = xrealloc(s->gv, (size_t)s->cap * sizeof(f64));
    }
    f64 cnt[NQ] = {0}, amax[NQ], asum[NQ] = {0}, num[NQ] = {0}, z[NQ];
    for (i32 q = 0; q < NQ; q++) amax[q] = -INFINITY;
    for (i32 m = 0; m < n; m++) {
        const int16_t *xq = mv + ((size_t)mv_start[k] + m) * MF;
        f64 x[MF];
        for (i32 i = 0; i < MF; i++) x[i] = mk && mk[i] ? 0 : xq[i] / QSCALE;
        f64 *h1 = s->h1 + (size_t)m * E1, *h2 = s->h2 + (size_t)m * E2, *g1 = s->g1 + (size_t)m * MH1, *g2 = s->g2 + (size_t)m * MH2;
        for (i32 j = 0; j < E1; j++) { f64 a = w[B_E1 + j]; for (i32 i = 0; i < MF; i++) a += w[W_E1 + j * MF + i] * x[i]; h1[j] = tanh(a); }
        for (i32 j = 0; j < E2; j++) { f64 a = w[B_E2 + j]; for (i32 i = 0; i < E1; i++) a += w[W_E2 + j * E1 + i] * h1[i]; h2[j] = tanh(a); }
        i32 q = 1 + mv_phase[(size_t)mv_start[k] + m];
        cnt[0]++; cnt[q]++;
        f64 sc = 0, g = w[B_M3];
        for (i32 j = 0; j < E2; j++) sc += w[W_AT + j] * h2[j];
        s->sc[m] = sc;
        if (sc > amax[0]) amax[0] = sc;
        if (sc > amax[q]) amax[q] = sc;
        for (i32 j = 0; j < MH1; j++) { f64 a = w[B_M1 + j]; for (i32 i = 0; i < E2; i++) a += w[W_M1 + j * E2 + i] * h2[i]; g1[j] = tanh(a); }
        for (i32 j = 0; j < MH2; j++) { f64 a = w[B_M2 + j]; for (i32 i = 0; i < MH1; i++) a += w[W_M2 + j * MH1 + i] * g1[i]; g2[j] = tanh(a); g += w[W_M3 + j] * g2[j]; }
        s->gv[m] = g;
    }
    for (i32 m = 0; m < n; m++) {
        i32 q = 1 + mv_phase[(size_t)mv_start[k] + m];
        f64 e0 = exp(s->sc[m] - amax[0]), eq = exp(s->sc[m] - amax[q]);
        asum[0] += e0; asum[q] += eq;
        num[0] += e0 * s->gv[m]; num[q] += eq * s->gv[m];
    }
    for (i32 q = 0; q < NQ; q++) z[q] = asum[q] > 0 ? num[q] / asum[q] : NAN;
    out[0] = cnt[0] > 0 ? z[0] : NAN;
    for (i32 q = 1; q < NQ; q++) out[q] = phase_graded(k, q) ? z[q] : NAN;
    if (!grad || cnt[0] == 0) return;
    f64 d[NQ];
    for (i32 q = 0; q < NQ; q++) d[q] = isnan(out[q]) ? 0 : s->dq ? s->dq[q] : z[q] - y;
    for (i32 m = 0; m < n; m++) {
        const int16_t *xq = mv + ((size_t)mv_start[k] + m) * MF;
        f64 x[MF];
        for (i32 i = 0; i < MF; i++) x[i] = mk && mk[i] ? 0 : xq[i] / QSCALE;
        const f64 *h1 = s->h1 + (size_t)m * E1, *h2 = s->h2 + (size_t)m * E2, *g1 = s->g1 + (size_t)m * MH1, *g2 = s->g2 + (size_t)m * MH2;
        i32 q = 1 + mv_phase[(size_t)mv_start[k] + m];
        f64 a0 = exp(s->sc[m] - amax[0]) / asum[0], aq = exp(s->sc[m] - amax[q]) / asum[q], g = s->gv[m];
        f64 dg = d[0] * a0 + d[q] * aq;                                   /* z = sum a g */
        f64 ds = d[0] * a0 * (g - z[0]) + (d[q] != 0 ? d[q] * aq * (g - z[q]) : 0);   /* through the softmax weights */
        f64 dh[E2] = {0}, m2[MH2], m1[MH1] = {0};
        grad[B_M3] += dg;
        for (i32 j = 0; j < MH2; j++) { grad[W_M3 + j] += dg * g2[j]; m2[j] = dg * w[W_M3 + j] * (1 - g2[j] * g2[j]); grad[B_M2 + j] += m2[j];
            for (i32 i = 0; i < MH1; i++) { grad[W_M2 + j * MH1 + i] += m2[j] * g1[i]; m1[i] += m2[j] * w[W_M2 + j * MH1 + i]; } }
        for (i32 j = 0; j < MH1; j++) { f64 dd = m1[j] * (1 - g1[j] * g1[j]); grad[B_M1 + j] += dd;
            for (i32 i = 0; i < E2; i++) { grad[W_M1 + j * E2 + i] += dd * h2[i]; dh[i] += dd * w[W_M1 + j * E2 + i]; } }
        for (i32 j = 0; j < E2; j++) { grad[W_AT + j] += ds * h2[j]; dh[j] += ds * w[W_AT + j]; }
        f64 d2[E2], d1[E1] = {0};
        for (i32 j = 0; j < E2; j++) {
            d2[j] = dh[j] * (1 - h2[j] * h2[j]);
            grad[B_E2 + j] += d2[j];
            for (i32 i = 0; i < E1; i++) { grad[W_E2 + j * E1 + i] += d2[j] * h1[i]; d1[i] += d2[j] * w[W_E2 + j * E1 + i]; }
        }
        for (i32 j = 0; j < E1; j++) {
            f64 dd = d1[j] * (1 - h1[j] * h1[j]);
            grad[B_E1 + j] += dd;
            for (i32 i = 0; i < MF; i++) grad[W_E1 + j * MF + i] += dd * x[i];
        }
    }
}
#endif

static void run(const Net *net, i32 k, f64 *out, f64 y, f64 *grad, Scratch *s) {
#if GRMM_MOVEGRADE
    run_mg(net, k, out, y, grad, s);
    return;
#endif
#if SCALE
    cur_opts = net->opts;
#endif
    const f64 *w = net->w;
    i32 n = mv_count[k];
    f64 gate[MF];
    gates(w, gate);
    f64 w1n[WN ? E1 * MF : 1];   /* the first layer as used: normalised columns (WN), else the weights themselves */
    const f64 *W1 = w + W_E1;
    if (WN) {
        for (i32 i = 0; i < MF; i++) {
            f64 nn = 0;
            for (i32 j = 0; j < E1; j++) nn += w[W_E1 + j * MF + i] * w[W_E1 + j * MF + i];
            nn = WN_C / sqrt(nn + 1e-12);
            for (i32 j = 0; j < E1; j++) w1n[j * MF + i] = w[W_E1 + j * MF + i] * nn;
        }
        W1 = w1n;
    }
    const u8 *mk = s->mask ? s->mask : cur_mask ? cur_mask : DEFAULT_MASK;
    if (n > s->cap) { s->cap = n * 2; s->h1 = xrealloc(s->h1, (size_t)s->cap * E1 * sizeof(f64)); s->h2 = xrealloc(s->h2, (size_t)s->cap * E2 * sizeof(f64));
                      s->sc = xrealloc(s->sc, (size_t)s->cap * sizeof(f64)); }
    f64 pool[NQ][E2] = {{0}}, cnt[NQ] = {0}, att[NQ][E2] = {{0}}, amax[NQ], asum[NQ] = {0};
    for (i32 q = 0; q < NQ; q++) amax[q] = -INFINITY;
    for (i32 m = 0; m < n; m++) {
        if (!used(s, k, m)) continue;
        const int16_t *xq = mv + ((size_t)mv_start[k] + m) * MF;
        f64 x[MF];
        for (i32 i = 0; i < MF; i++) x[i] = mk && mk[i] ? 0 : xq[i] / QSCALE * gate[i];
        f64 *h1 = s->h1 + (size_t)m * E1, *h2 = s->h2 + (size_t)m * E2;
        for (i32 j = 0; j < E1; j++) { f64 a = w[B_E1 + j]; for (i32 i = 0; i < MF; i++) a += W1[j * MF + i] * x[i]; h1[j] = tanh(a); }
        for (i32 j = 0; j < E2; j++) { f64 a = w[B_E2 + j]; for (i32 i = 0; i < E1; i++) a += w[W_E2 + j * E1 + i] * h1[i]; h2[j] = tanh(a); }
        i32 q = 1 + mv_phase[(size_t)mv_start[k] + m];
        for (i32 j = 0; j < E2; j++) { pool[0][j] += h2[j]; pool[q][j] += h2[j]; }
        cnt[0]++; cnt[q]++;
        if (GRMM_ATTENTION) {
            f64 sc = 0;
            for (i32 j = 0; j < E2; j++) sc += w[W_AT + j] * h2[j];
            s->sc[m] = sc;
            if (sc > amax[0]) amax[0] = sc;
            if (sc > amax[q]) amax[q] = sc;
        }
    }
    for (i32 q = 0; q < NQ; q++) if (cnt[q] > 0) for (i32 j = 0; j < E2; j++) pool[q][j] /= cnt[q];
    if (GRMM_ATTENTION) {   /* softmax weights per group: the whole game, and the move's phase */
        for (i32 m = 0; m < n; m++) {
            if (!used(s, k, m)) continue;
            i32 q = 1 + mv_phase[(size_t)mv_start[k] + m];
            const f64 *h2 = s->h2 + (size_t)m * E2;
            f64 e0 = exp(s->sc[m] - amax[0]), eq = exp(s->sc[m] - amax[q]);
            asum[0] += e0; asum[q] += eq;
            for (i32 j = 0; j < E2; j++) { att[0][j] += e0 * h2[j]; att[q][j] += eq * h2[j]; }
        }
        for (i32 q = 0; q < NQ; q++) if (asum[q] > 0) for (i32 j = 0; j < E2; j++) att[q][j] /= asum[q];
    }
    static const f64 v_none[V4N];   /* the learned scale: no whole-game measures (both halves share them) */
    const f64 *v = SCALE && !scale_ranks ? v_none : v4x + (size_t)k * V4N;
    f64 dpool[NQ][E2] = {{0}}, datt[NQ][E2] = {{0}};
    /* overall head */
    {
        f64 in[OIN], a1[OH1], a2[OH2], o = w[B_O3];
        i32 at = 0;
        for (i32 q = 0; q < NQ; q++) for (i32 j = 0; j < E2; j++) in[at++] = pool[q][j];
        if (GRMM_ATTENTION) for (i32 q = 0; q < NQ; q++) for (i32 j = 0; j < E2; j++) in[at++] = att[q][j];
        for (i32 q = 0; q < NQ; q++) in[at++] = log1p(cnt[q]) / 5;
        for (i32 j = 0; j < V4N; j++) in[at++] = v[j];
        for (i32 j = 0; j < OH1; j++) { f64 a = w[B_O1 + j]; for (i32 i = 0; i < OIN; i++) a += w[W_O1 + j * OIN + i] * in[i]; a1[j] = tanh(a); }
        for (i32 j = 0; j < OH2; j++) { f64 a = w[B_O2 + j]; for (i32 i = 0; i < OH1; i++) a += w[W_O2 + j * OH1 + i] * a1[i]; a2[j] = tanh(a); o += w[W_O3 + j] * a2[j]; }
        out[0] = cnt[0] > 0 ? (BND ? bound_of(o) : o) : NAN;
        if (grad && cnt[0] > 0 && !BY_PHASE) {
            f64 d = s->dq ? s->dq[0] * (BND ? bound_slope(o) : 1) : o - y, d2[OH2], d1[OH1] = {0}, din[OIN] = {0};
            grad[B_O3] += d;
            for (i32 j = 0; j < OH2; j++) { grad[W_O3 + j] += d * a2[j]; d2[j] = d * w[W_O3 + j] * (1 - a2[j] * a2[j]); grad[B_O2 + j] += d2[j];
                for (i32 i = 0; i < OH1; i++) { grad[W_O2 + j * OH1 + i] += d2[j] * a1[i]; d1[i] += d2[j] * w[W_O2 + j * OH1 + i]; } }
            for (i32 j = 0; j < OH1; j++) { f64 dd = d1[j] * (1 - a1[j] * a1[j]); grad[B_O1 + j] += dd;
                for (i32 i = 0; i < OIN; i++) { grad[W_O1 + j * OIN + i] += dd * in[i]; din[i] += dd * w[W_O1 + j * OIN + i]; } }
            i32 at2 = 0;
            for (i32 q = 0; q < NQ; q++) for (i32 j = 0; j < E2; j++, at2++) dpool[q][j] += din[at2];
            if (GRMM_ATTENTION) for (i32 q = 0; q < NQ; q++) for (i32 j = 0; j < E2; j++, at2++) datt[q][j] += din[at2];
        }
    }
    /* the phase heads */
    f64 conf = 1;
#if SCALE
    if ((cur_opts & O_CONF) && cnt[0] > 0) conf = confidence(k);
#endif
    for (i32 q = 1; q < NQ; q++) {
        if (BY_PHASE ? !(cnt[q] > 0) : !phase_graded(k, q)) { out[q] = NAN; continue; }
        const f64 *pw = w + PHEAD + (q - 1) * PHEAD_SIZE;
        f64 in[PIN], a1[PH1], a2[PH2], o = pw[P_B3];
        i32 at = 0;
        for (i32 j = 0; j < E2; j++) in[at++] = pool[q][j];
        if (GRMM_ATTENTION) for (i32 j = 0; j < E2; j++) in[at++] = att[q][j];
        in[at++] = log1p(cnt[q]) / 5;
        for (i32 j = 0; j < PHASE_MEASURES; j++) in[at++] = v[MEASURES + (q - 1) * PHASE_MEASURES + j];
        for (i32 j = 0; j < PH1; j++) { f64 a = pw[P_B1 + j]; for (i32 i = 0; i < PIN; i++) a += pw[P_W1 + j * PIN + i] * in[i]; a1[j] = tanh(a); }
        for (i32 j = 0; j < PH2; j++) { f64 a = pw[P_B2 + j]; for (i32 i = 0; i < PH1; i++) a += pw[P_W2 + j * PH1 + i] * a1[i]; a2[j] = tanh(a); o += pw[P_W3 + j] * a2[j]; }
        out[q] = conf * (BND ? bound_of(o) : o);
#if SCALE
        raw_z[q] = out[q];
        if (BY_PHASE && !phase_graded(k, q)) out[q] = NAN;   /* no grade of its own */
#endif
        if (grad) {
            f64 *pg = grad + PHEAD + (q - 1) * PHEAD_SIZE, d = (s->dq ? s->dq[q] * (BND ? bound_slope(o) : 1) : o - y) * conf, d2[PH2], d1[PH1] = {0};
            pg[P_B3] += d;
            for (i32 j = 0; j < PH2; j++) { pg[P_W3 + j] += d * a2[j]; d2[j] = d * pw[P_W3 + j] * (1 - a2[j] * a2[j]); pg[P_B2 + j] += d2[j];
                for (i32 i = 0; i < PH1; i++) { pg[P_W2 + j * PH1 + i] += d2[j] * a1[i]; d1[i] += d2[j] * pw[P_W2 + j * PH1 + i]; } }
            for (i32 j = 0; j < PH1; j++) { f64 dd = d1[j] * (1 - a1[j] * a1[j]); pg[P_B1 + j] += dd;
                for (i32 i = 0; i < PIN; i++) {
                    pg[P_W1 + j * PIN + i] += dd * in[i];
                    if (i < E2) dpool[q][i] += dd * pw[P_W1 + j * PIN + i];
                    else if (GRMM_ATTENTION && i < 2 * E2) datt[q][i - E2] += dd * pw[P_W1 + j * PIN + i];
                } }
        }
    }
#if SCALE
    if (BY_PHASE && cnt[0] > 0) { f64 sh[NQ]; phase_share(k, sh); out[0] = 0; for (i32 q = 1; q < NQ; q++) if (sh[q] > 0) out[0] += sh[q] * raw_z[q]; }
#endif
    if (!grad || cnt[0] == 0) return;
    /* back through the averages and the encoder */
    for (i32 m = 0; m < n; m++) {
        if (!used(s, k, m)) continue;
        const int16_t *xq = mv + ((size_t)mv_start[k] + m) * MF;
        f64 x[MF];
        f64 xr[MF], dx[MF] = {0};
        for (i32 i = 0; i < MF; i++) { xr[i] = mk && mk[i] ? 0 : xq[i] / QSCALE; x[i] = xr[i] * gate[i]; }
        const f64 *h1 = s->h1 + (size_t)m * E1, *h2 = s->h2 + (size_t)m * E2;
        i32 q = 1 + mv_phase[(size_t)mv_start[k] + m];
        f64 d2[E2], d1[E1] = {0}, dh[E2];
        for (i32 j = 0; j < E2; j++) dh[j] = dpool[0][j] / cnt[0] + dpool[q][j] / cnt[q];
        if (GRMM_ATTENTION) {   /* back through the softmax weights: a = e / sum, pooled = sum a h */
            f64 ds = 0;
            for (i32 g = 0; g < 2; g++) {
                i32 grp = g ? q : 0;
                f64 a = exp(s->sc[m] - amax[grp]) / asum[grp], dot_h = 0, dot_att = 0;
                for (i32 j = 0; j < E2; j++) { dh[j] += a * datt[grp][j]; dot_h += datt[grp][j] * h2[j]; dot_att += datt[grp][j] * att[grp][j]; }
                ds += a * (dot_h - dot_att);
            }
            for (i32 j = 0; j < E2; j++) { grad[W_AT + j] += ds * h2[j]; dh[j] += ds * w[W_AT + j]; }
        }
        for (i32 j = 0; j < E2; j++) {
            f64 g = dh[j];
            d2[j] = g * (1 - h2[j] * h2[j]);
            grad[B_E2 + j] += d2[j];
            for (i32 i = 0; i < E1; i++) { grad[W_E2 + j * E1 + i] += d2[j] * h1[i]; d1[i] += d2[j] * w[W_E2 + j * E1 + i]; }
        }
        for (i32 j = 0; j < E1; j++) {
            f64 dd = d1[j] * (1 - h1[j] * h1[j]);
            grad[B_E1 + j] += dd;
            for (i32 i = 0; i < MF; i++) { grad[W_E1 + j * MF + i] += dd * x[i]; if (SCALE) dx[i] += dd * W1[j * MF + i]; }
        }
        /* the signal weights: d(loss)/d(weight i) here; turned into the softmax's gradient once summed (train_mm) */
        if (SCALE) for (i32 i = 0; i < MF; i++) grad[W_G + i] += dx[i] * xr[i];
    }
}

static bool trainable(i32 k) { return mv_count[k] > 0 && trains(&players[k], k, 0); }

/* --threads N (default 4, the machine's budget): a batch's players are split over N threads, each with its own
   gradient buffer and scratch; the buffers are summed in thread order, so a run is reproducible. The threads share
   the move table: no extra copies. */
static i32 n_threads = 4;
#define MAX_THREADS 8
typedef struct {
    const Net *net; const i32 *pick; i32 from, to; f64 grad[NW]; Scratch sc;
    i32 base; bool fwd; f64 (*outs)[NQ]; const f64 (*dqs)[NQ];   /* GRMM_RANKING: the batch's scores / their gradients */
    f64 (*outs2)[NQ]; const f64 (*dqs2)[NQ]; u64 key;   /* the learned scale: the second halves; the split */
} Job;

static void *job_run(void *arg) {
    Job *j = arg;
#if SCALE
    j->sc.key = j->key;
    if (j->fwd) {   /* both halves' scores */
        for (i32 r = j->from; r < j->to; r++) {
            j->sc.half = 0; run(j->net, j->pick[r], j->outs[r - j->base], 0, NULL, &j->sc);
            if (j->key) { j->sc.half = 1; run(j->net, j->pick[r], j->outs2[r - j->base], 0, NULL, &j->sc); }
        }
    } else {
        memset(j->grad, 0, sizeof j->grad);
        for (i32 r = j->from; r < j->to; r++) {
            f64 out[NQ];
            j->sc.half = 0; j->sc.dq = j->dqs[r - j->base]; run(j->net, j->pick[r], out, 0, j->grad, &j->sc);
            if (j->key) { j->sc.half = 1; j->sc.dq = j->dqs2[r - j->base]; run(j->net, j->pick[r], out, 0, j->grad, &j->sc); }
        }
    }
    j->sc.dq = NULL; j->sc.key = 0;
    return NULL;
#elif GRMM_RANKING
    if (j->fwd) {   /* scores only */
        for (i32 r = j->from; r < j->to; r++) run(j->net, j->pick[r], j->outs[r - j->base], 0, NULL, &j->sc);
        return NULL;
    }
    memset(j->grad, 0, sizeof j->grad);
    for (i32 r = j->from; r < j->to; r++) {
        f64 out[NQ];
        j->sc.dq = j->dqs[r - j->base];
        run(j->net, j->pick[r], out, 0, j->grad, &j->sc);
    }
    j->sc.dq = NULL;
    return NULL;
#endif
    memset(j->grad, 0, sizeof j->grad);
    f64 out[NQ];
    for (i32 r = j->from; r < j->to; r++) {
        i32 k = j->pick[r];
        run(j->net, k, out, (players[k].p[0].declared - j->net->rank_mean) / j->net->rank_spread, j->grad, &j->sc);
    }
    return NULL;
}

#if SCALE
/* The learned scale's feed: the same number of sides of every declared rank (the smallest rank's count; a rank under
   200 sides is used whole and does not set it), a new random choice each fold; each rank's share grows from 10 % to
   all by half the epochs (the scale grows as it is fed); dealt round-robin over the ranks in a random order each
   round, so every batch spans them. The declared ranks choose which sides are fed, never a target. */
#define FEED_MIN 200
static _Thread_local i32 *feed_bin[CAL_MAX], feed_n[CAL_MAX], feed_cap;
static void feed_init(const i32 *rows, i32 n) {
    for (i32 b = 0; b < CAL_MAX; b++) { free(feed_bin[b]); feed_bin[b] = NULL; feed_n[b] = 0; }
    i32 cnt[CAL_MAX] = {0};
    for (i32 r = 0; r < n; r++) { i32 b = (i32)lround(players[rows[r]].p[0].declared) + 20; if (b >= 0 && b < CAL_MAX) cnt[b]++; }
    feed_cap = 0;
    for (i32 b = 0; b < CAL_MAX; b++) {
        if (cnt[b]) feed_bin[b] = xrealloc(NULL, (size_t)cnt[b] * sizeof **feed_bin);
        if (cnt[b] >= FEED_MIN && (!feed_cap || cnt[b] < feed_cap)) feed_cap = cnt[b];
    }
    for (i32 r = 0; r < n; r++) { i32 b = (i32)lround(players[rows[r]].p[0].declared) + 20; if (b >= 0 && b < CAL_MAX) feed_bin[b][feed_n[b]++] = rows[r]; }
    if (getenv("GRMM_FEED_ALL")) for (i32 b = 0; b < CAL_MAX; b++) if (feed_n[b] > feed_cap) feed_cap = feed_n[b];   /* every side of every rank */
    for (i32 b = 0; b < CAL_MAX; b++)
        for (i32 r = feed_n[b] - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)), t = feed_bin[b][r]; feed_bin[b][r] = feed_bin[b][j]; feed_bin[b][j] = t; }
    fprintf(stderr, "%slearned scale feed: %d sides of each rank", cur_tag, feed_cap);
    for (i32 b = 0; b < CAL_MAX; b++) if (feed_n[b] && feed_n[b] < feed_cap) fprintf(stderr, " (rank %d: all %d)", b - 20, feed_n[b]);
    fputc('\n', stderr);
}
static i32 feed_epoch(i32 e, i32 epochs, i32 *pick) {   /* this epoch's sides into pick; their number */
    f64 f = epochs < 2 ? 1 : fmin(1, 0.1 + 0.9 * e / fmax(1, epochs / 2.0 - 1));
    i32 take[CAL_MAX], most = 0, at = 0, order[CAL_MAX], nb = 0;
    for (i32 b = 0; b < CAL_MAX; b++) {
        i32 want = (i32)ceil(f * feed_cap);
        take[b] = feed_n[b] < want ? feed_n[b] : want;
        for (i32 r = take[b] - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)), t = feed_bin[b][r]; feed_bin[b][r] = feed_bin[b][j]; feed_bin[b][j] = t; }
        if (take[b] > most) most = take[b];
        if (take[b]) order[nb++] = b;
    }
    for (i32 i = 0; i < most; i++) {
        for (i32 r = nb - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)), t = order[r]; order[r] = order[j]; order[j] = t; }
        for (i32 c = 0; c < nb; c++) if (i < take[order[c]]) pick[at++] = feed_bin[order[c]][i];
    }
    return at;
}
/* GRMM_GROWTH=OUT.csv (the learned scale): watch the scale grow. One model; the games of fold 0 (a fifth, by game
   file) are the probe, never fed. Each chunk feeds GROW more sides of every rank (32 games), up to the feed's equal
   count; the chunk is trained GRMM_GROW_PASSES times (default 3), each pass the new sides and as many replayed from the
   ones fed before (the scale grows, not slides), at a constant rate. After every chunk the probe is placed on the
   scale: OUT.csv rows chunk,fed_per_rank,what,key,value with what = mean / sd / n (key: the declared rank), order (the
   rank correlation of score and declared rank over the probe), neighbours (key: the lower rank; the chance a probe
   side of the higher rank sits above one of the lower), weight (key: the signal). */
#define GROW 64
static const char *growth_path;
static i32 grow_passes = 3;
static FILE *growth_out;
static i32 grow_epoch(i32 e, i32 *pick) {
    i32 c = e / grow_passes, lo = c * GROW, hi = (c + 1) * GROW < feed_cap ? (c + 1) * GROW : feed_cap;
    static _Thread_local i32 list[CAL_MAX][2 * GROW];
    i32 cnt[CAL_MAX] = {0}, most = 0, at = 0, order[CAL_MAX], nb = 0;
    for (i32 b = 0; b < CAL_MAX; b++) {
        i32 fed = feed_n[b] < lo ? feed_n[b] : lo, top = feed_n[b] < hi ? feed_n[b] : hi;
        for (i32 r = fed; r < top; r++) list[b][cnt[b]++] = feed_bin[b][r];
        i32 fresh = cnt[b];
        for (i32 r = 0; r < fresh && fed > 0; r++) list[b][cnt[b]++] = feed_bin[b][(i32)(random_unit() * fed)];
        for (i32 r = cnt[b] - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)), t = list[b][r]; list[b][r] = list[b][j]; list[b][j] = t; }
        if (cnt[b] > most) most = cnt[b];
        if (cnt[b]) order[nb++] = b;
    }
    for (i32 i = 0; i < most; i++) {
        for (i32 r = nb - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)), t = order[r]; order[r] = order[j]; order[j] = t; }
        for (i32 k = 0; k < nb; k++) if (i < cnt[order[k]]) pick[at++] = list[order[k]][i];
    }
    return at;
}
typedef struct { f64 s; f64 d; } SD;
static int sd_by_s(const void *a, const void *b) { f64 x = ((const SD *)a)->s, y = ((const SD *)b)->s; return x < y ? -1 : x > y; }
static int sd_by_d(const void *a, const void *b) { f64 x = ((const SD *)a)->d, y = ((const SD *)b)->d; return x < y ? -1 : x > y; }
static void ranks_of(SD *v, i32 n, bool by_s, f64 *out) {   /* average ranks (ties shared), into out by the order v ends in */
    qsort(v, (size_t)n, sizeof *v, by_s ? sd_by_s : sd_by_d);
    for (i32 i = 0; i < n; ) {
        i32 j = i;
        while (j + 1 < n && (by_s ? v[j + 1].s == v[i].s : v[j + 1].d == v[i].d)) j++;
        for (i32 t = i; t <= j; t++) out[t] = (i + j) / 2.0;
        i = j + 1;
    }
}
static void grow_snapshot(const Net *net, i32 chunk, i32 fed) {
    Scratch sc = {0};
    i32 n = 0;
    SD *v = xrealloc(NULL, (size_t)n_players * sizeof *v);
    for (i32 k = 0; k < n_players; k++) {
        if (!(mv_count[k] > 0 && eligible(&players[k], k, 0) && fold_of(&players[k]) == holdout)) continue;
        f64 out[NQ];
        run(net, k, out, 0, NULL, &sc);
        if (!isnan(out[0])) v[n++] = (SD){out[0], players[k].p[0].declared};
    }
    free(sc.h1); free(sc.h2); free(sc.sc); free(sc.g1); free(sc.g2); free(sc.gv);
    f64 cov = 0, ms = 0, md = 0;
    for (i32 i = 0; i < n; i++) { ms += v[i].s; md += v[i].d; }
    ms /= n; md /= n;
    for (i32 i = 0; i < n; i++) cov += (v[i].s - ms) * (v[i].d - md);
    if (cov < 0) for (i32 i = 0; i < n; i++) v[i].s = -v[i].s;   /* the scale turned to rise with rank */
    /* the rank correlation: score ranks against declared-rank ranks */
    f64 *rs = xrealloc(NULL, (size_t)n * sizeof *rs), *rd = xrealloc(NULL, (size_t)n * sizeof *rd);
    SD *w = xrealloc(NULL, (size_t)n * sizeof *w);
    ranks_of(v, n, true, rs);          /* v sorted by score; rs[i] = score rank of v[i] */
    for (i32 i = 0; i < n; i++) w[i] = (SD){rs[i], v[i].d};
    ranks_of(w, n, false, rd);         /* w sorted by declared; w[i].s = its score rank, rd[i] = its declared rank */
    f64 a = 0, b2 = 0, c2 = 0, m = (n - 1) / 2.0;
    for (i32 i = 0; i < n; i++) { a += (w[i].s - m) * (rd[i] - m); b2 += pow(w[i].s - m, 2); c2 += pow(rd[i] - m, 2); }
    fprintf(growth_out, "%d,%d,order,,%.4f\n", chunk, fed, a / sqrt(b2 * c2));
    /* per rank, and neighbouring ranks */
    f64 sum[CAL_MAX] = {0}, sq[CAL_MAX] = {0}, cn[CAL_MAX] = {0};
    for (i32 i = 0; i < n; i++) { i32 bb = (i32)lround(v[i].d) + 20; if (bb < 0 || bb >= CAL_MAX) continue; sum[bb] += v[i].s; sq[bb] += v[i].s * v[i].s; cn[bb]++; }
    f64 *hi_s = xrealloc(NULL, (size_t)n * sizeof *hi_s), *lo_s = xrealloc(NULL, (size_t)n * sizeof *lo_s);
    i32 prev = -1;
    for (i32 bb = 0; bb < CAL_MAX; bb++) {
        if (cn[bb] < 20) continue;
        f64 mean = sum[bb] / cn[bb];
        fprintf(growth_out, "%d,%d,mean,%d,%.4f\n%d,%d,sd,%d,%.4f\n%d,%d,n,%d,%.0f\n", chunk, fed, bb - 20, mean, chunk, fed, bb - 20,
                sqrt(fmax(0, sq[bb] / cn[bb] - mean * mean)), chunk, fed, bb - 20, cn[bb]);
        if (prev >= 0) {
            f64 above = 0, pairs = 0;
            i32 nh = 0, nl = 0;
            for (i32 i = 0; i < n; i++) { i32 r = (i32)lround(v[i].d) + 20; if (r == bb) hi_s[nh++] = v[i].s; else if (r == prev) lo_s[nl++] = v[i].s; }
            for (i32 i = 0; i < nh; i++) for (i32 j = 0; j < nl; j++) { above += hi_s[i] > lo_s[j] ? 1 : hi_s[i] == lo_s[j] ? 0.5 : 0; pairs++; }
            fprintf(growth_out, "%d,%d,neighbours,%d,%.4f\n", chunk, fed, prev - 20, above / pairs);
        }
        prev = bb;
    }
    f64 g[MF];
    gates(net->w, g);
    for (i32 i = 0; i < MF; i++) fprintf(growth_out, "%d,%d,weight,%d,%.4f\n", chunk, fed, i, g[i]);
    fflush(growth_out);
    fprintf(stderr, "chunk %d: %d sides of each rank fed; probe %d sides, order %.3f\n", chunk, fed, n, a / sqrt(b2 * c2));
    free(v); free(w); free(rs); free(rd); free(hi_s); free(lo_s);
}
#endif

#if SCALE
/* GRMM_LADDER 1 (the learned scale): the rank conversion is trained, after the scale is trained and frozen: per output a
   rising piecewise-linear ladder, LK points at the training positions' quantiles; the rank at each point is learned (the
   first, then rising steps of softplus size) by least squares against the declared ranks, each declared rank weighing the
   same. It reads the scale and never changes it. */
#ifndef GRMM_LADDER
#define GRMM_LADDER 0
#endif
#define LK 24
static f64 lad_softplus(f64 a) { return a > 30 ? a : log1p(exp(a)); }
static int lad_cmp(const void *a, const void *b) { f64 x = *(const f64 *)a, y = *(const f64 *)b; return (x > y) - (x < y); }
static void ladder_fit(Net *net, const i32 *rows, i32 n, Scratch *sc) {
    f64 *pos = xrealloc(NULL, (size_t)n * NQ * sizeof *pos), *srt = xrealloc(NULL, (size_t)n * sizeof *srt);
    f64 *tt = xrealloc(NULL, (size_t)n * sizeof *tt), *wt = xrealloc(NULL, (size_t)n * sizeof *wt), *dd = xrealloc(NULL, (size_t)n * sizeof *dd);
    i32 *seg = xrealloc(NULL, (size_t)n * sizeof *seg);
    f64 cnt[CAL_MAX] = {0};
    for (i32 r = 0; r < n; r++) {
        i32 k = rows[r];
        f64 out[NQ];
        run(net, k, out, 0, NULL, sc);
        for (i32 q = 0; q < NQ; q++) pos[(size_t)r * NQ + q] = out[q] * net->cal_sign[q];
        i32 b = (i32)lround(players[k].p[0].declared) + 20;
        if (b >= 0 && b < CAL_MAX) cnt[b]++;
    }
    for (i32 q = 0; q < NQ; q++) {
        i32 m = 0;
        for (i32 r = 0; r < n; r++) if (!isnan(pos[(size_t)r * NQ + q])) srt[m++] = pos[(size_t)r * NQ + q];
        if (m < 100) continue;   /* too few: the rank averages' points stay */
        qsort(srt, (size_t)m, sizeof *srt, lad_cmp);
        f64 X[LK], p[LK], m1[LK] = {0}, m2[LK] = {0};
        for (i32 j = 0; j < LK; j++) X[j] = srt[(size_t)((f64)(m - 1) * j / (LK - 1))];
        for (i32 j = 1; j < LK; j++) if (X[j] <= X[j - 1]) X[j] = X[j - 1] + 1e-6;
        f64 W = 0;
        i32 u = 0;
        for (i32 r = 0; r < n; r++) {   /* the points are fixed: each side's segment and place in it, once */
            f64 s = pos[(size_t)r * NQ + q];
            if (isnan(s)) continue;
            i32 b = (i32)lround(players[rows[r]].p[0].declared) + 20;
            if (b < 0 || b >= CAL_MAX) continue;
            i32 lo = 0, hi = LK - 1;
            while (hi - lo > 1) { i32 mid = (lo + hi) / 2; if (s >= X[mid]) lo = mid; else hi = mid; }
            f64 t = (s - X[lo]) / (X[lo + 1] - X[lo]);
            seg[u] = lo; tt[u] = t < 0 ? 0 : t > 1 ? 1 : t; wt[u] = 1 / cnt[b]; dd[u] = players[rows[r]].p[0].declared; W += wt[u]; u++;
        }
        p[0] = -14;
        for (i32 j = 1; j < LK; j++) p[j] = log(expm1(26.0 / (LK - 1)));
        for (i32 it = 1; it <= 4000; it++) {
            f64 Y[LK], dY[LK] = {0}, g[LK];
            Y[0] = p[0];
            for (i32 j = 1; j < LK; j++) Y[j] = Y[j - 1] + lad_softplus(p[j]);
            for (i32 i = 0; i < u; i++) {
                i32 a = seg[i];
                f64 e = wt[i] / W * (Y[a] + (Y[a + 1] - Y[a]) * tt[i] - dd[i]);
                dY[a] += e * (1 - tt[i]); dY[a + 1] += e * tt[i];
            }
            f64 tail = 0;
            for (i32 j = LK - 1; j >= 1; j--) { tail += dY[j]; g[j] = tail / (1 + exp(-p[j])); }
            g[0] = tail + dY[0];
            f64 fix1 = 1 - pow(0.9, it), fix2 = 1 - pow(0.999, it);
            for (i32 j = 0; j < LK; j++) {
                m1[j] = 0.9 * m1[j] + 0.1 * g[j]; m2[j] = 0.999 * m2[j] + 0.001 * g[j] * g[j];
                p[j] -= 0.05 * (m1[j] / fix1) / (sqrt(m2[j] / fix2) + 1e-8);
            }
        }
        net->cal_r[q][0] = p[0];
        for (i32 j = 1; j < LK; j++) net->cal_r[q][j] = net->cal_r[q][j - 1] + lad_softplus(p[j]);
        for (i32 j = 0; j < LK; j++) net->cal_s[q][j] = X[j];
        net->cal_n[q] = LK;
    }
    fprintf(stderr, "%strained rank conversion (overall): position -> rank:", cur_tag);
    for (i32 j = 0; j < net->cal_n[0]; j++) fprintf(stderr, " %.2f:%.2f", net->cal_s[0][j], net->cal_r[0][j]);
    fputc('\n', stderr);
    free(pos); free(srt); free(tt); free(wt); free(dd); free(seg);
}
#endif

#if SCALE
#include "rank_play.h"
#endif
/* the summed gradient turned into the stored weights' (the normalised columns, the signal weights' softmax, the shared one) */
static void finish_grad(const Net *net, f64 *grad) {
    if (WN) for (i32 i = 0; i < MF; i++) {   /* d/d(column as used) -> d/d(the stored column): (C / n) (g - u (u . g)) */
        f64 nn = 0, ug = 0;
        for (i32 j = 0; j < E1; j++) nn += net->w[W_E1 + j * MF + i] * net->w[W_E1 + j * MF + i];
        nn = sqrt(nn + 1e-12);
        for (i32 j = 0; j < E1; j++) ug += net->w[W_E1 + j * MF + i] / nn * grad[W_E1 + j * MF + i];
        for (i32 j = 0; j < E1; j++) grad[W_E1 + j * MF + i] = WN_C / nn * (grad[W_E1 + j * MF + i] - net->w[W_E1 + j * MF + i] / nn * ug);
    }
    if (SCALE) {   /* d/d(weight i) -> d/d(its softmax input): weight_i (dg_i - sum_k weight_k dg_k / MF) */
        f64 g[MF], dot = 0;
        gates(net->w, g);
        for (i32 i = 0; i < MF; i++) dot += g[i] * grad[W_G + i] / MF;
        for (i32 i = 0; i < MF; i++) grad[W_G + i] = g[i] * (grad[W_G + i] - dot);
        if (cur_opts & O_TIE) {   /* the shared weight: the sum over its 17 copies; the copies themselves unused */
            f64 t = 0;
            for (i32 i = 0; i < MF; i++) if (TIED(i)) { t += grad[W_G + i]; if (i != TIE_FROM) grad[W_G + i] = 0; }
            if (TIED(TIE_FROM)) grad[W_G + TIE_FROM] = t;
        }
    }
}

static void train_mm(Net *net, i32 epochs, u64 seed) {
#if SCALE
    cur_opts = net->opts;
#endif
    i32 n = 0, *rows = xrealloc(NULL, (size_t)n_players * sizeof *rows);
    for (i32 k = 0; k < n_players; k++) if (trainable(k)) rows[n++] = k;
    if (n < 4) die("too few training players for rank_mm", NULL);
    f64 s = 0, ss = 0;
    for (i32 r = 0; r < n; r++) s += players[rows[r]].p[0].declared;
    net->rank_mean = s / n;
    for (i32 r = 0; r < n; r++) ss += pow(players[rows[r]].p[0].declared - net->rank_mean, 2);
    net->rank_spread = sqrt(ss / n);
    random_state = seed * 0x9E3779B97F4A7C15ULL + 0x7654321;
    /* Xavier-uniform weights, zero biases (layer by layer) */
    struct { i32 w, b, fi, fo; } layers[] = {
        {W_E1, B_E1, MF, E1}, {W_E2, B_E2, E1, E2}, {W_O1, B_O1, OIN, OH1}, {W_O2, B_O2, OH1, OH2}, {W_O3, B_O3, OH2, 1},
        {PHEAD + P_W1, PHEAD + P_B1, PIN, PH1}, {PHEAD + P_W2, PHEAD + P_B2, PH1, PH2}, {PHEAD + P_W3, PHEAD + P_B3, PH2, 1},
        {PHEAD + PHEAD_SIZE + P_W1, PHEAD + PHEAD_SIZE + P_B1, PIN, PH1}, {PHEAD + PHEAD_SIZE + P_W2, PHEAD + PHEAD_SIZE + P_B2, PH1, PH2}, {PHEAD + PHEAD_SIZE + P_W3, PHEAD + PHEAD_SIZE + P_B3, PH2, 1},
        {PHEAD + 2 * PHEAD_SIZE + P_W1, PHEAD + 2 * PHEAD_SIZE + P_B1, PIN, PH1}, {PHEAD + 2 * PHEAD_SIZE + P_W2, PHEAD + 2 * PHEAD_SIZE + P_B2, PH1, PH2}, {PHEAD + 2 * PHEAD_SIZE + P_W3, PHEAD + 2 * PHEAD_SIZE + P_B3, PH2, 1},
#if GRMM_MOVEGRADE
        {W_M1, B_M1, E2, MH1}, {W_M2, B_M2, MH1, MH2}, {W_M3, B_M3, MH2, 1},   /* the move head, after the layers rank_mm starts (their random numbers as before) */
#endif
    };
    static _Thread_local bool decays[NW];
    memset(decays, 0, sizeof decays);
    for (size_t l = 0; l < sizeof layers / sizeof *layers; l++) {
        f64 lim = sqrt(6.0 / (layers[l].fi + layers[l].fo));
        for (i32 j = 0; j < layers[l].fi * layers[l].fo; j++) { net->w[layers[l].w + j] = (2 * random_unit() - 1) * lim; decays[layers[l].w + j] = true; }
        for (i32 j = 0; j < layers[l].fo; j++) net->w[layers[l].b + j] = 0;
    }
#if SCALE
    if (net->opts & O_PLAY) { play_train(net, rows, n, epochs, decays); epochs = 0; }   /* then the conversion below */
#endif
    /* --ai-weight: each AI game seen W times an epoch */
    i32 n_all = n;
    for (i32 r = 0; r < n; r++) if (players[rows[r]].p[0].declared >= AI_LEVEL) n_all += ai_weight - 1;
    i32 *pick = xrealloc(NULL, (size_t)n_all * sizeof *pick);
    for (i32 r = 0, at = n; r < n; r++) {
        pick[r] = rows[r];
        if (players[rows[r]].p[0].declared >= AI_LEVEL) for (i32 c = 1; c < ai_weight; c++) pick[at++] = rows[r];
    }
    static _Thread_local f64 grad[NW], m1[NW], m2[NW];
    memset(m1, 0, sizeof m1); memset(m2, 0, sizeof m2);
    static _Thread_local Job jobs[MAX_THREADS];
    i32 T = n_threads < 1 ? 1 : n_threads > MAX_THREADS ? MAX_THREADS : n_threads;
    i64 step = 0, steps = (i64)epochs * ((n_all + BATCH - 1) / BATCH);
#if SCALE
    feed_init(rows, n);
    if (growth_path) epochs = (feed_cap + GROW - 1) / GROW * grow_passes;   /* the chunks, each trained grow_passes times */
    else { steps = 0; for (i32 e = 0; e < epochs; e++) steps += (feed_epoch(e, epochs, pick) + BATCH - 1) / BATCH; }
#endif
    for (i32 e = 0; e < epochs; e++) {
        i32 n_ep = n_all;
#if SCALE
        n_ep = growth_path ? grow_epoch(e, pick) : feed_epoch(e, epochs, pick);
        if (!growth_path && (e == 0 || e == epochs - 1)) fprintf(stderr, "learned scale epoch %d: %d sides fed\n", e + 1, n_ep);
#else
        for (i32 r = n_all - 1; r > 0; r--) { i32 j = (i32)(random_unit() * (r + 1)), t = pick[r]; pick[r] = pick[j]; pick[j] = t; }
#endif
        for (i32 from = 0; from < n_ep; from += BATCH) {
            i32 to = from + BATCH < n_ep ? from + BATCH : n_ep;
            pthread_t th[MAX_THREADS];
#if SCALE
            /* pass 1: both halves' scores (this epoch's split); each half's order is the other's target */
            static _Thread_local f64 outs[BATCH][NQ], dqs[BATCH][NQ], outs2[BATCH][NQ], dqs2[BATCH][NQ];
            u64 key = (seed + 1) * 0x9E3779B97F4A7C15ULL ^ ((u64)(e + 1) * 0xD1B54A32D192ED03ULL);
            if (!key) key = 1;
            if (scale_ranks) key = 0;   /* tied to the ranks: every move, one score per side */
            for (i32 t = 0; t < T; t++) {
                jobs[t].sc.mask = cur_mask;
                jobs[t].net = net; jobs[t].pick = pick; jobs[t].base = from; jobs[t].fwd = true; jobs[t].key = key;
                jobs[t].outs = outs; jobs[t].dqs = dqs; jobs[t].outs2 = outs2; jobs[t].dqs2 = dqs2;
                jobs[t].from = from + (to - from) * t / T;
                jobs[t].to = from + (to - from) * (t + 1) / T;
                if (t > 0 && pthread_create(&th[t], NULL, job_run, &jobs[t]) != 0) die("cannot start a thread", NULL);
            }
            job_run(&jobs[0]);
            for (i32 t = 1; t < T; t++) pthread_join(th[t], NULL);
            memset(dqs, 0, sizeof dqs); memset(dqs2, 0, sizeof dqs2);
            if (scale_ranks) for (i32 q = 0; q < NQ; q++) {   /* a placement against the Fox ranks around it: the higher declared rank above */
                i64 pairs = 0;
                for (i32 a = 0; a < to - from; a++)
                    for (i32 b = a + 1; b < to - from; b++) {
                        f64 da = players[pick[from + a]].p[0].declared, db = players[pick[from + b]].p[0].declared;
                        if (da == db || isnan(outs[a][q]) || isnan(outs[b][q])) continue;
                        f64 sg = da > db ? 1.0 : -1.0, g = -sg / (1 + exp(sg * (outs[a][q] - outs[b][q])));
                        dqs[a][q] += g; dqs[b][q] -= g; pairs++;
                    }
                if (pairs) for (i32 a = 0; a < to - from; a++) dqs[a][q] *= (f64)(to - from) / (f64)pairs;
            }
            else
            for (i32 q = 0; q < NQ; q++) {
                i64 pairs = 0;
                for (i32 a = 0; a < to - from; a++)
                    for (i32 b = a + 1; b < to - from; b++) {
                        if (isnan(outs[a][q]) || isnan(outs[b][q]) || isnan(outs2[a][q]) || isnan(outs2[b][q])) continue;
                        f64 d1 = outs[a][q] - outs[b][q], d2 = outs2[a][q] - outs2[b][q];
                        if (d2 != 0) { f64 sg = d2 > 0 ? 1.0 : -1.0, g = -sg / (1 + exp(sg * d1)); dqs[a][q] += g; dqs[b][q] -= g; }
                        if (d1 != 0) { f64 sg = d1 > 0 ? 1.0 : -1.0, g = -sg / (1 + exp(sg * d2)); dqs2[a][q] += g; dqs2[b][q] -= g; }
                        pairs++;
                    }
                if (pairs) for (i32 a = 0; a < to - from; a++) { dqs[a][q] *= (f64)(to - from) / (f64)pairs; dqs2[a][q] *= (f64)(to - from) / (f64)pairs; }
            }
            for (i32 t = 0; t < T; t++) jobs[t].fwd = false;
#elif GRMM_RANKING
            /* pass 1: the batch's scores; then every pair with different declared ranks -> d(loss)/d(score) */
            static _Thread_local f64 outs[BATCH][NQ], dqs[BATCH][NQ];
            for (i32 t = 0; t < T; t++) {
                jobs[t].sc.mask = cur_mask;
                jobs[t].net = net; jobs[t].pick = pick; jobs[t].base = from; jobs[t].fwd = true; jobs[t].outs = outs; jobs[t].dqs = dqs;
                jobs[t].from = from + (to - from) * t / T;
                jobs[t].to = from + (to - from) * (t + 1) / T;
                if (t > 0 && pthread_create(&th[t], NULL, job_run, &jobs[t]) != 0) die("cannot start a thread", NULL);
            }
            job_run(&jobs[0]);
            for (i32 t = 1; t < T; t++) pthread_join(th[t], NULL);
            memset(dqs, 0, sizeof dqs);
            for (i32 q = 0; q < NQ; q++) {
                i64 pairs = 0;
                for (i32 a = 0; a < to - from; a++)
                    for (i32 b = a + 1; b < to - from; b++) {
                        f64 da = players[pick[from + a]].p[0].declared, db = players[pick[from + b]].p[0].declared;
                        if (da == db || isnan(outs[a][q]) || isnan(outs[b][q])) continue;
                        f64 sg = da > db ? 1.0 : -1.0, z = sg * (outs[a][q] - outs[b][q]), g = -sg / (1 + exp(z));
                        dqs[a][q] += g; dqs[b][q] -= g;
                        pairs++;
                    }
                if (pairs) for (i32 a = 0; a < to - from; a++) dqs[a][q] *= (f64)(to - from) / (f64)pairs;
            }
            for (i32 t = 0; t < T; t++) jobs[t].fwd = false;
#endif
            for (i32 t = 0; t < T; t++) {
                jobs[t].net = net; jobs[t].sc.mask = cur_mask;
                jobs[t].pick = pick;
                jobs[t].from = from + (to - from) * t / T;
                jobs[t].to = from + (to - from) * (t + 1) / T;
                if (t > 0 && pthread_create(&th[t], NULL, job_run, &jobs[t]) != 0) die("cannot start a thread", NULL);
            }
            job_run(&jobs[0]);
            for (i32 t = 1; t < T; t++) pthread_join(th[t], NULL);
            for (i32 j = 0; j < NW; j++) { f64 s = 0; for (i32 t = 0; t < T; t++) s += jobs[t].grad[j]; grad[j] = s; }
            finish_grad(net, grad);
            step++;
            f64 rate = 0.002 * 0.5 * (1 + cos(3.14159265358979323846 * (f64)step / (f64)steps));
#if SCALE
            if (growth_path) rate = 0.001;   /* constant: the snapshots show the feed, not a falling rate */
#endif
            f64 fix1 = 1 - pow(0.9, (f64)step), fix2 = 1 - pow(0.999, (f64)step);
            for (i32 j = 0; j < NW; j++) {
                f64 g = grad[j] / (to - from) + (decays[j] ? 1e-4 * net->w[j] : 0);
                m1[j] = 0.9 * m1[j] + 0.1 * g;
                m2[j] = 0.999 * m2[j] + 0.001 * g * g;
                net->w[j] -= rate * (WN && j >= W_G ? 10 : 1) * (m1[j] / fix1) / (sqrt(m2[j] / fix2) + 1e-8);
            }
        }
#if SCALE
        if (growth_path && (e + 1) % grow_passes == 0) {
            i32 c = (e + 1) / grow_passes;
            grow_snapshot(net, c, c * GROW < feed_cap ? c * GROW : feed_cap);
        }
#endif
    }
#if GRMM_RANKING
    {   /* the score -> rank points: per declared rank, the training games' mean score; pooled until rising */
        Scratch sc = {0};
        static _Thread_local f64 ssum[NQ][CAL_MAX], rsum[NQ][CAL_MAX], wsum[NQ][CAL_MAX], s2[CAL_MAX];
        memset(s2, 0, sizeof s2);
        memset(ssum, 0, sizeof ssum); memset(rsum, 0, sizeof rsum); memset(wsum, 0, sizeof wsum);
#if SCALE
        {   /* the scale's direction: the way the declared ranks rise (the first and only use of the ranks) */
            f64 sx[NQ] = {0}, sy[NQ] = {0}, sxy[NQ] = {0}, sxx[NQ] = {0}, c[NQ] = {0};
            for (i32 r = 0; r < n; r++) {
                i32 k = rows[r];
                f64 out[NQ], d = players[k].p[0].declared;
                run(net, k, out, 0, NULL, &sc);
                for (i32 q = 0; q < NQ; q++) if (!isnan(out[q])) { sx[q] += out[q]; sy[q] += d; sxy[q] += out[q] * d; sxx[q] += out[q] * out[q]; c[q]++; }
            }
            for (i32 q = 0; q < NQ; q++) {
                f64 cov = c[q] ? sxy[q] / c[q] - sx[q] * sy[q] / (c[q] * c[q]) : 0;
                net->cal_sign[q] = cov < 0 ? -1 : 1;
            }
            f64 g[MF];
            gates(net->w, g);
            fprintf(stderr, "%slearned scale: direction %+.0f (overall); signal weights (average 1):", cur_tag, net->cal_sign[0]);
            for (i32 i = 0; i < MF; i++) fprintf(stderr, " %d:%.3f", i, g[i]);
            fputc('\n', stderr);
        }
#endif
        for (i32 r = 0; r < n; r++) {
            i32 k = rows[r], bin = (i32)lround(players[k].p[0].declared) + 20;
            if (bin < 0 || bin >= CAL_MAX) continue;
            f64 out[NQ];
            run(net, k, out, 0, NULL, &sc);
#if SCALE
            for (i32 q = 0; q < NQ; q++) out[q] *= net->cal_sign[q];
#endif
            for (i32 q = 0; q < NQ; q++) if (!isnan(out[q])) { ssum[q][bin] += out[q]; rsum[q][bin] += players[k].p[0].declared; wsum[q][bin]++; }
            if (!isnan(out[0])) s2[bin] += out[0] * out[0];
        }
#if SCALE
        fprintf(stderr, "%slearned scale, overall (training games, the scale turned to rise with rank): declared rank, games, mean score, sd\n", cur_tag);
        for (i32 b = 0; b < CAL_MAX; b++) if (wsum[0][b]) {
            f64 m = ssum[0][b] / wsum[0][b];
            fprintf(stderr, "  %4d %7.0f %8.3f %7.3f\n", b - 20, wsum[0][b], m, sqrt(fmax(0, s2[b] / wsum[0][b] - m * m)));
        }
#endif
        for (i32 q = 0; q < NQ; q++) {
            f64 S[CAL_MAX], R[CAL_MAX], Wt[CAL_MAX];
            i32 m = 0;
            for (i32 b = 0; b < CAL_MAX; b++) {
                if (!wsum[q][b]) continue;
                S[m] = ssum[q][b]; R[m] = rsum[q][b]; Wt[m] = wsum[q][b]; m++;
                while (m > 1 && S[m - 2] / Wt[m - 2] >= S[m - 1] / Wt[m - 1]) { S[m - 2] += S[m - 1]; R[m - 2] += R[m - 1]; Wt[m - 2] += Wt[m - 1]; m--; }
            }
            for (i32 i = 0; i < m; i++) { net->cal_s[q][i] = S[i] / Wt[i]; net->cal_r[q][i] = R[i] / Wt[i]; }
            net->cal_n[q] = m;
        }
#if SCALE
        if (cur_opts & O_LAD) ladder_fit(net, rows, n, &sc);   /* the second stage: the scale is frozen, the conversion learns to read it */
#endif
        free(sc.h1); free(sc.h2); free(sc.sc); free(sc.g1); free(sc.g2); free(sc.gv);
    }
#endif
    free(rows); free(pick);
}

#if SCALE
/* a finished scale's conversion from the rank averages: every declared rank's average position (overall and per phase)
 * reads as that rank; ranks whose averages do not rise are pooled. The scale itself is not touched. */
/* ai_level_path (--ai-level SIDES.csv: file,color): only these AI sides set the AI level's average. Old engines are graded, not averaged. */
static const char *ai_level_path;
static void rank_chart(Net *net) {
    bool *sets = NULL;
    if (ai_level_path) {
        FILE *f = fopen(ai_level_path, "rb");
        if (!f) die("cannot read", ai_level_path);
        sets = xrealloc(NULL, (size_t)n_players * sizeof *sets);
        memset(sets, 0, (size_t)n_players * sizeof *sets);
        char line[PATH_MAX];
        i32 n = 0;
        while (fgets(line, sizeof line, f)) {
            char *c = strrchr(line, ',');
            if (!c || (c[1] != 'B' && c[1] != 'W')) continue;
            *c = 0;
            i32 k = find_player(line, c[1], false);
            if (k >= 0) { sets[k] = true; n++; }
        }
        fclose(f);
        if (!n) die("no known sides in", ai_level_path);
        fprintf(stderr, "AI level: %d sides\n", n);
    }
    static const char *const name[NQ] = {"overall", "opening", "middle", "end"};
    Scratch sc = {0};
    static f64 ssum[NQ][CAL_MAX], rsum[NQ][CAL_MAX], wsum[NQ][CAL_MAX];
    for (i32 k = 0; k < n_players; k++) {
        if (!(mv_count[k] > 0 && eligible(&players[k], k, 0))) continue;
        i32 bin = (i32)lround(players[k].p[0].declared) + 20;
        if (bin < 0 || bin >= CAL_MAX || (sets && players[k].p[0].declared >= AI_LEVEL && !sets[k])) continue;
        f64 out[NQ];
        run(net, k, out, 0, NULL, &sc);
        for (i32 q = 0; q < NQ; q++) if (!isnan(out[q])) { ssum[q][bin] += out[q] * net->cal_sign[q]; rsum[q][bin] += players[k].p[0].declared; wsum[q][bin]++; }
    }
    for (i32 q = 0; q < NQ; q++) {
        f64 S[CAL_MAX], R[CAL_MAX], W[CAL_MAX];
        i32 m = 0;
        for (i32 b = 0; b < CAL_MAX; b++) {
            if (!wsum[q][b]) continue;
            S[m] = ssum[q][b]; R[m] = rsum[q][b]; W[m] = wsum[q][b]; m++;
            while (m > 1 && S[m - 2] / W[m - 2] >= S[m - 1] / W[m - 1]) { S[m - 2] += S[m - 1]; R[m - 2] += R[m - 1]; W[m - 2] += W[m - 1]; m--; }
        }
        for (i32 i = 0; i < m; i++) { net->cal_s[q][i] = S[i] / W[i]; net->cal_r[q][i] = R[i] / W[i]; }
        net->cal_n[q] = m;
        fprintf(stderr, "rank chart %s, position:rank", name[q]);
        for (i32 i = 0; i < m; i++) fprintf(stderr, " %.3f:%.1f", net->cal_s[q][i], net->cal_r[q][i]);
        fputc('\n', stderr);
    }
    free(sets);
    net->opts &= ~(uint32_t)O_LAD;
}
#endif

#if GRMM_RANKING
static f64 cal_map(const Net *net, i32 q, f64 s) {   /* a score -> a rank: linear between the points, the end segments extended */
    i32 m = net->cal_n[q];
    const f64 *S = net->cal_s[q], *R = net->cal_r[q];
    if (m < 2) return m ? R[0] : NAN;
    if (SCALE) {   /* the learned scale: read inside the declared ranks' range, not beyond */
        if (s <= S[0]) return R[0];
        if (s >= S[m - 1]) return R[m - 1];
    }
    i32 i = 0;
    while (i + 2 < m && s > S[i + 1]) i++;
    return R[i] + (s - S[i]) * (R[i + 1] - R[i]) / (S[i + 1] - S[i]);
}
#endif

#if SCALE
static f64 scale_position(const Net *net, i32 k, Scratch *sc) {   /* the learned scale itself (overall), turned to rise with rank */
    f64 out[NQ];
    run(net, k, out, 0, NULL, sc);
    return out[0] * net->cal_sign[0];
}
#endif
static void grade_of(const Net *net, i32 k, f64 *rank, Scratch *sc) {   /* NAN where not graded */
    f64 out[NQ];
    run(net, k, out, 0, NULL, sc);
    for (i32 q = 0; q < NQ; q++) {
#if GRMM_RANKING
#if SCALE
        out[q] *= net->cal_sign[q];
#endif
        f64 r = cal_map(net, q, out[q]);   /* the learned position read as a known rank (the conversion points: train_mm) */
#else
        f64 r = out[q] * net->rank_spread + net->rank_mean;
#endif
        rank[q] = isnan(out[q]) ? NAN : r < -20 ? -20 : r > AI_LEVEL ? AI_LEVEL : r;
    }
#if SCALE
    if (net->opts & O_PHASES) {   /* the overall grade is the phase grades' 20 / 40 / 40 % */
        f64 sh[NQ], r = 0;
        bool any = false;
        phase_share(k, sh);
        for (i32 q = 1; q < NQ; q++) if (!isnan(rank[q])) { r += sh[q] * rank[q]; any = true; }
        if (any) rank[0] = r;
    }
#endif
}

/* --multi MODELS.txt --out-dir DIR [--workers W]: several models from one load of the data. MODELS.txt: one model a
   line, "NAME MASK" (MASK: blanked signals as GRMM_MASK, "11-29,35-63", or "-" for none). Every model's folds and its
   final model are jobs; W workers (default 3) take them in turn, each training one job with --threads threads, so W x
   threads cores. The move table and the tables are shared (read only); each job has its own weights, mask, held-out
   fold and random numbers. Out, per model: DIR/NAME/oof_grmm.csv, grmm.log (the held-out errors), model.bin. */
typedef struct { char name[64]; u8 mask[MF]; f64 (*res)[NQ]; f64 *pos; i32 opts; } MModel;   /* pos: the learned scale (SCALE); opts: its design, -1 the binary's */
typedef struct { i32 m, h; } MJob;
static MModel *mmodels;
static MJob *mjobs;
static i32 n_mjobs, next_mjob, m_epochs;
static const Net *m_base;
static const char *m_dir;
static pthread_mutex_t m_lock = PTHREAD_MUTEX_INITIALIZER;

static void *multi_worker(void *arg) {
    (void)arg;
    Net *net = xrealloc(NULL, sizeof *net);
    for (;;) {
        pthread_mutex_lock(&m_lock);
        i32 j = next_mjob++;
        pthread_mutex_unlock(&m_lock);
        if (j >= n_mjobs) break;
        MModel *M = &mmodels[mjobs[j].m];
        i32 h = mjobs[j].h;
        cur_mask = M->mask;
        if (h >= 0) snprintf(cur_tag, sizeof cur_tag, "[%s fold %d] ", M->name, h + 1);
        else snprintf(cur_tag, sizeof cur_tag, "[%s final] ", M->name);
        holdout = h;
        *net = *m_base;
#if SCALE
        if (M->opts >= 0) net->opts = (uint32_t)M->opts;
#endif
        time_t t0 = time(NULL);
        train_mm(net, m_epochs, h >= 0 ? 1 + (u64)h : 0);
        if (h >= 0) {
            Scratch sc = {0};
            for (i32 k = 0; k < n_players; k++)
                if (mv_count[k] > 0 && eligible(&players[k], k, 0) && fold_of(&players[k]) == h) {
                    grade_of(net, k, M->res[k], &sc);
#if SCALE
                    M->pos[k] = scale_position(net, k, &sc);
#endif
                }
            free(sc.h1); free(sc.h2); free(sc.sc); free(sc.g1); free(sc.g2); free(sc.gv);
        } else {
            char path[PATH_MAX + 96];
            snprintf(path, sizeof path, "%s/%s/model.bin", m_dir, M->name);
            FILE *f = fopen(path, "wb");
            if (!f || fwrite(net, sizeof *net, 1, f) != 1 || fclose(f) != 0) die("cannot write", path);
        }
        fprintf(stderr, "%sdone: %lld s (job %d of %d)\n", cur_tag, (long long)(time(NULL) - t0), j + 1, n_mjobs);
        holdout = -1; cur_mask = NULL; cur_tag[0] = 0;
    }
    free(net);
    return NULL;
}

static void multi_run(const Net *base, const char *spec, const char *dir, i32 workers, i32 epochs) {
    if (n_folds < 2) die("--multi needs the folds (--folds 2 or more)", NULL);
    FILE *f = fopen(spec, "rb");
    if (!f) die("cannot read", spec);
    char line[512];
    i32 nm = 0;
    while (fgets(line, sizeof line, f)) {
        char name[64], mask[400], opt[200] = "";
        if (line[0] == '#' || sscanf(line, "%63s %399s %199s", name, mask, opt) < 2) continue;
        mmodels = xrealloc(mmodels, (size_t)(nm + 1) * sizeof *mmodels);
        MModel *M = &mmodels[nm++];
        memset(M, 0, sizeof *M);
        snprintf(M->name, sizeof M->name, "%s", name);
        M->opts = -1;   /* the third field, the learned scale's design: wnorm,tie,bounded,ladder, or - for none */
        if (*opt) {
            if (!SCALE) die("--multi: design options are for the learned scale", opt);
            M->opts = 0;
            for (char *o = strtok(opt, ","); o; o = strtok(NULL, ",")) {
                if (!strcmp(o, "wnorm")) M->opts |= O_WN;
                else if (!strcmp(o, "tie")) M->opts |= O_TIE;
                else if (!strcmp(o, "bounded")) M->opts |= O_BND;
                else if (!strcmp(o, "ladder")) M->opts |= O_LAD;
                else if (!strcmp(o, "play")) M->opts |= O_PLAY;
                else if (!strcmp(o, "phases")) M->opts |= O_PHASES;
                else if (!strcmp(o, "confidence")) M->opts |= O_CONF;
                else if (strcmp(o, "-")) die("--multi: unknown design option (wnorm, tie, bounded, ladder, play, phases, confidence)", o);
            }
        }
        for (const char *mk = strcmp(mask, "-") ? mask : ""; *mk; ) {
            char *end;
            long a = strtol(mk, &end, 10), b = a;
            if (end == mk) die("--multi: a mask is a list of columns or ranges, e.g. 11-29,35-63, or -", mask);
            if (*end == '-') { mk = end + 1; b = strtol(mk, &end, 10); }
            for (long c = a; c <= b; c++) if (c >= 0 && c < MF) M->mask[c] = 1;
            mk = *end == ',' ? end + 1 : end;
        }
        M->res = xrealloc(NULL, (size_t)n_players * sizeof *M->res);
        M->pos = xrealloc(NULL, (size_t)n_players * sizeof *M->pos);
        for (i32 k = 0; k < n_players; k++) M->pos[k] = NAN;
        for (i32 k = 0; k < n_players; k++) for (i32 q = 0; q < NQ; q++) M->res[k][q] = NAN;
        char path[PATH_MAX + 96];
        snprintf(path, sizeof path, "%s/%s", dir, M->name);
        plat_mkdirs(path);
    }
    fclose(f);
    if (!nm) die("--multi: no models in", spec);
    mjobs = xrealloc(NULL, (size_t)nm * (n_folds + 1) * sizeof *mjobs);
    for (i32 h = 0; h < n_folds; h++) for (i32 m = 0; m < nm; m++) mjobs[n_mjobs++] = (MJob){m, h};
    for (i32 m = 0; m < nm; m++) mjobs[n_mjobs++] = (MJob){m, -1};
    m_base = base; m_dir = dir; m_epochs = epochs;
    if (workers < 1) workers = 1;
    if (workers > 32) workers = 32;
    fprintf(stderr, "multi: %d models, %d jobs, %d workers x %d threads\n", nm, n_mjobs, workers, n_threads);
    pthread_t th[32];
    for (i32 w = 0; w < workers; w++) if (pthread_create(&th[w], NULL, multi_worker, NULL) != 0) die("cannot start a thread", NULL);
    for (i32 w = 0; w < workers; w++) pthread_join(th[w], NULL);
    static const char *QN[NQ] = {"overall", "opening", "middle", "end"};
    for (i32 m = 0; m < nm; m++) {
        MModel *M = &mmodels[m];
        char path[PATH_MAX + 96];
        snprintf(path, sizeof path, "%s/%s/oof_grmm.csv", dir, M->name);
        FILE *o = fopen(path, "wb");
        if (!o) die("cannot write", path);
        fputs(SCALE ? "file,color,declared,overall,opening,middle,end,position\r\n" : "file,color,declared,overall,opening,middle,end\r\n", o);
        Errors err[NQ][GROUPS];
        memset(err, 0, sizeof err);
        for (i32 h = 0; h < n_folds; h++)
            for (i32 k = 0; k < n_players; k++) {
                if (!(mv_count[k] > 0 && eligible(&players[k], k, 0) && fold_of(&players[k]) == h)) continue;
                const Player *p = &players[k];
                fprintf(o, "%s,%c,%g", p->file, p->color, p->p[0].declared);
                for (i32 q = 0; q < NQ; q++) {
                    if (isnan(M->res[k][q])) fputc(',', o);
                    else { fprintf(o, ",%.3f", M->res[k][q]); errors_add(err[q], p->p[0].declared, M->res[k][q]); }
                }
                if (SCALE) { if (isnan(M->pos[k])) fputc(',', o); else fprintf(o, ",%.3f", M->pos[k]); }
                fputs("\r\n", o);
            }
        if (fclose(o) != 0) die("cannot write", path);
        snprintf(path, sizeof path, "%s/%s/grmm.log", dir, M->name);
        FILE *lg = fopen(path, "wb");
        if (!lg) die("cannot write", path);
        for (i32 q = 0; q < NQ; q++) {
            fprintf(lg, "%s %s (%s), %d-fold cross-validation, held-out games:\n", GRMM_NAME, QN[q], M->name, n_folds);
            for (i32 g = 0; g < GROUPS; g++)
                if (err[q][g].n)
                    fprintf(lg, "  %-14s %6lld players: mean error %.2f ranks, RMSE %.2f, bias %+.2f, within 1 rank %.0f%%\n",
                            GROUP_NAMES[g], (long long)err[q][g].n, err[q][g].abs_sum / (f64)err[q][g].n, sqrt(err[q][g].sq_sum / (f64)err[q][g].n),
                            err[q][g].sum / (f64)err[q][g].n, 100.0 * (f64)err[q][g].within / (f64)err[q][g].n);
        }
        if (fclose(lg) != 0) die("cannot write", path);
        printf("%s: overall error %.3f on %lld held-out sides -> %s/%s\n", M->name, err[0][0].abs_sum / fmax(1, (f64)err[0][0].n),
               (long long)err[0][0].n, dir, M->name);
    }
}

static bool put_all(int fd, const void *p, size_t n) { for (const char *c = p; n; ) { ssize_t w = write(fd, c, n); if (w <= 0) return false; c += w; n -= (size_t)w; } return true; }
static bool get_all(int fd, void *p, size_t n) { for (char *c = p; n; ) { ssize_t r = read(fd, c, n); if (r <= 0) return false; c += r; n -= (size_t)r; } return true; }

int main(int argc, char **argv) {
    if (argc < 4) { fputs("usage: rank_mm OUT.bin --report REP.csv --engine ER.csv --extra VOL.csv --levels LV.csv --moves DUMP.f32 [--oof OOF.csv] [--grade GRADE.csv] [--folds 5] [--epochs 30]\n", stderr); return 2; }
    const char *oof_path = NULL, *grade_path = NULL, *rechart_path = NULL, *moves_path = NULL, *player_folds_path = NULL, *attention_path = NULL, *cal_path = NULL;
    i32 epochs = 30;
    bool apply = false;
    const char *multi_path = NULL, *out_dir = NULL;
    i32 workers = 3;
    for (i32 pass = 0; pass < 2; pass++) {
        const char *kind = "";
        for (i32 k = 2; k < argc; k++) {
            if (strcmp(argv[k], "--apply") == 0) { apply = true; kind = ""; continue; }
            if (strncmp(argv[k], "--", 2) == 0) { kind = argv[k]; continue; }
            bool report = strcmp(kind, "--report") == 0;
            if (report != (pass == 0)) continue;
            if (report) load_report(argv[k]);
            else if (strcmp(kind, "--engine") == 0) load_engine(argv[k]);
            else if (strcmp(kind, "--levels") == 0) load_levels(argv[k]);
            else if (strcmp(kind, "--extra") == 0) load_extra(argv[k]);
            else if (strcmp(kind, "--moves") == 0) moves_path = argv[k];
            else if (strcmp(kind, "--oof") == 0) oof_path = argv[k];
            else if (strcmp(kind, "--grade") == 0) grade_path = argv[k];
            else if (strcmp(kind, "--rechart") == 0) rechart_path = argv[k];
#if SCALE
            else if (strcmp(kind, "--ai-level") == 0) ai_level_path = argv[k];
#endif
            else if (strcmp(kind, "--attention") == 0) { attention_path = argv[k]; keep_move_info = true; }
            else if (strcmp(kind, "--cal") == 0) cal_path = argv[k];
            else if (strcmp(kind, "--seed") == 0) final_seed = (u64)strtoull(argv[k], NULL, 10);
            else if (strcmp(kind, "--train-servers") == 0) train_only = argv[k];
            else if (strcmp(kind, "--label-top") == 0) label_top = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--ai-weight") == 0) ai_weight = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--folds") == 0) n_folds = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--epochs") == 0) epochs = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--player-folds") == 0) player_folds_path = argv[k];
            else if (strcmp(kind, "--threads") == 0) n_threads = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--multi") == 0) multi_path = argv[k];
            else if (strcmp(kind, "--out-dir") == 0) out_dir = argv[k];
            else if (strcmp(kind, "--workers") == 0) workers = (i32)strtol(argv[k], NULL, 10);
            else die("unknown option", kind);
        }
    }
/* before any training, the multi models' included */
#ifdef GRMM_TIED
    scale_ranks = true;   /* a program whose models are all trained this way: its grader must read the whole-game measures too */
#else
    scale_ranks = getenv("GRMM_SCALE_RANKS") != NULL;
#endif
    if (!phase_rows[0]) die("no game rows in the reports", NULL);
    if (!moves_path) die("--moves DUMP.f32 is required", NULL);
    if (n_folds > 64) die("at most 64 folds", NULL);
    if (player_folds_path) player_folds(player_folds_path);
    build(true);
    static Net net;
#if SCALE
    net.opts = (GRMM_WNORM ? O_WN : 0) | (GRMM_TIE_HUMAN ? O_TIE : 0) | (GRMM_BOUNDED ? O_BND : 0) | (GRMM_LADDER ? O_LAD : 0);   /* a file read replaces it */
#endif
    if (apply) {   /* grade only: the saved weights and the training set's standardisation, no training */
        FILE *f = fopen(argv[1], "rb");
        if (!f) die("cannot read", argv[1]);
        fseek(f, 0, SEEK_END);
        if (ftell(f) != (long)sizeof net) die("not a " GRMM_NAME " weights file (size differs)", argv[1]);
        fseek(f, 0, SEEK_SET);
        if (fread(&net, sizeof net, 1, f) != 1) die("short read", argv[1]);
        fclose(f);
        fixed_mean = net.mf_mean; fixed_spread = net.mf_spread;
    }
    load_moves(moves_path);
    memcpy(net.mf_mean, move_mean, sizeof move_mean);
    memcpy(net.mf_spread, move_spread, sizeof move_spread);
    prepare_v4(&net, apply);
    if (apply) {
#if SCALE
        if (rechart_path) {
            rank_chart(&net);
#ifdef DUMP_FOLDS
            n_folds = 5;
            for (i32 k = 0; k < n_players; k++) if (mv_count[k] > 0 && eligible(&players[k], k, 0)) printf("%s,%c,%d\n", players[k].file, players[k].color, fold_of(&players[k]) + 1);
#endif
            FILE *f = fopen(rechart_path, "wb");
            if (!f || fwrite(&net, sizeof net, 1, f) != 1 || fclose(f) != 0) die("cannot write", rechart_path);
            return 0;
        }
#endif
        if (!grade_path) die("--apply needs --grade OUT.csv", NULL);
        goto grade;
    }
    i32 n_train = 0;
    for (i32 k = 0; k < n_players; k++) n_train += mv_count[k] > 0 && eligible(&players[k], k, 0);
    if (multi_path) {
        if (!out_dir) die("--multi needs --out-dir DIR", NULL);
        if (SCALE) fprintf(stderr, "learned scale: %s\n", scale_ranks ? "tied to the Fox ranks" : "two halves of each side");
        fprintf(stderr, "training players with moves: %d; weights %d; epochs %d\n", n_train, NW, epochs);
        multi_run(&net, multi_path, out_dir, workers, epochs);
        return 0;
    }
    if (getenv("RANK_MM_GRADCHECK")) {   /* the hand-written gradient against finite differences, on real players */
        train_mm(&net, 0, 7);            /* weights initialised, no steps */
        for (i32 j = 0; j < E2 * GRMM_ATTENTION; j++) net.w[W_AT + j] = 2 * random_unit() - 1;   /* not flat: test the softmax */
        static f64 g[NW];
        Scratch sc = {0};
        f64 out[NQ], worst = 0;
        i32 checked = 0;
        for (i32 k = 0, used = 0; k < n_players && used < 3; k++) {
            if (!(mv_count[k] > 0 && eligible(&players[k], k, 0) && phase_graded(k, 3))) continue;
            used++;
            f64 y = (players[k].p[0].declared - net.rank_mean) / net.rank_spread;
            memset(g, 0, sizeof g);
            run(&net, k, out, y, g, &sc);
            for (i32 t = 0; t < 40 + E2 * GRMM_ATTENTION; t++) {
                i32 j = t >= 40 ? W_AT + t - 40 : (i32)(random_unit() * NW);   /* then every attention weight */
                if (GRMM_MOVEGRADE && t < 40) { i32 r = (i32)(random_unit() * (W_O1 + NW - W_M1)); j = r < W_O1 ? r : W_M1 + r - W_O1; }   /* the weights it reads: encoder, attention, move head */
                f64 keep = net.w[j], lp = 0, lm = 0;
                net.w[j] = keep + 1e-5; run(&net, k, out, y, NULL, &sc);
                for (i32 q = 0; q < NQ; q++) if (!isnan(out[q])) lp += 0.5 * (out[q] - y) * (out[q] - y);
                net.w[j] = keep - 1e-5; run(&net, k, out, y, NULL, &sc);
                for (i32 q = 0; q < NQ; q++) if (!isnan(out[q])) lm += 0.5 * (out[q] - y) * (out[q] - y);
                net.w[j] = keep;
                f64 num_g = (lp - lm) / 2e-5, diff = fabs(num_g - g[j]) / fmax(1e-6, fabs(num_g) + fabs(g[j]));
                if (fabs(num_g) + fabs(g[j]) > 1e-7 && diff > worst) worst = diff;
                checked++;
            }
        }
        printf("gradient check: %d weights, worst relative difference %.2e\n", checked, worst);
        return 0;
    }
    fprintf(stderr, "training players with moves: %d; weights %d; epochs %d\n", n_train, NW, epochs);
#if SCALE
    if ((growth_path = getenv("GRMM_GROWTH")) && *growth_path) {
        if (getenv("GRMM_GROW_PASSES")) grow_passes = atoi(getenv("GRMM_GROW_PASSES")) > 0 ? atoi(getenv("GRMM_GROW_PASSES")) : 3;
        growth_out = fopen(growth_path, "wb");
        if (!growth_out) die("cannot write", growth_path);
        fputs("chunk,fed_per_rank,what,key,value\n", growth_out);
        n_folds = 5; holdout = 0;   /* the probe: fold 0, never fed */
        time_t t0 = time(NULL);
        train_mm(&net, epochs, 1);
        if (fclose(growth_out) != 0) die("cannot write", growth_path);
        FILE *f = fopen(argv[1], "wb");
        if (!f || fwrite(&net, sizeof net, 1, f) != 1 || fclose(f) != 0) die("cannot write", argv[1]);
        fprintf(stderr, "growth: %lld s -> %s\n", (long long)(time(NULL) - t0), growth_path);
        return 0;
    }
#endif
    /* the folds one after another in this process (no copies of the move table), then the final model */
    Errors err[NQ][GROUPS];
    memset(err, 0, sizeof err);
    FILE *oof = oof_path ? fopen(oof_path, "wb") : NULL;
    if (oof_path && !oof) die("cannot write", oof_path);
    if (oof) fputs("file,color,declared,overall,opening,middle,end\r\n", oof);
    if (n_folds > 1) {
        static Net fold;
        Scratch sc = {0};
        for (i32 h = 0; h < n_folds; h++) {
            time_t t0 = time(NULL);
            holdout = h;
            fold = net;
            train_mm(&fold, epochs, 1 + (u64)h);
            for (i32 k = 0; k < n_players; k++) {
                if (!(mv_count[k] > 0 && eligible(&players[k], k, 0) && fold_of(&players[k]) == h)) continue;
                f64 r[NQ];
                grade_of(&fold, k, r, &sc);
                const Player *p = &players[k];
                for (i32 q = 0; q < NQ; q++) if (!isnan(r[q])) errors_add(err[q], p->p[0].declared, r[q]);
                if (oof) {
                    fprintf(oof, "%s,%c,%g", p->file, p->color, p->p[0].declared);
                    for (i32 q = 0; q < NQ; q++) { if (isnan(r[q])) fputc(',', oof); else fprintf(oof, ",%.3f", r[q]); }
                    fputs("\r\n", oof);
                }
            }
            fprintf(stderr, "fold %d of %d: %lld s\n", h + 1, n_folds, (long long)(time(NULL) - t0));
        }
        free(sc.h1); free(sc.h2); free(sc.sc); free(sc.g1); free(sc.g2); free(sc.gv);
        holdout = -1;
        static const char *QN[NQ] = {"overall", "opening", "middle", "end"};
        for (i32 q = 0; q < NQ; q++) {
            char title[96];
            snprintf(title, sizeof title, "%s %s, %d-fold cross-validation, held-out games:", GRMM_NAME, QN[q], n_folds);
            errors_print(err[q], title);
        }
    }
    if (oof && fclose(oof) != 0) die("cannot write", oof_path);
    { time_t t0 = time(NULL); holdout = -1; train_mm(&net, epochs, final_seed); fprintf(stderr, "final model: %lld s\n", (long long)(time(NULL) - t0)); }
    FILE *f = fopen(argv[1], "wb");
    if (!f || fwrite(&net, sizeof net, 1, f) != 1 || fclose(f) != 0) die("cannot write", argv[1]);
    printf("%s -> %s (%d weights)\n", GRMM_NAME, argv[1], NW);
grade:
    if (grade_path) {
        FILE *g = fopen(grade_path, "wb");
        if (!g) die("cannot write", grade_path);
        fputs("file,color,phase,grmmv1\r\n", g);
        static const char *QN[NQ] = {"overall", "opening", "middle", "end"};
        Scratch sc = {0};
        i32 graded = 0;
        FILE *at = NULL;
        if (attention_path) {
            if (!GRMM_ATTENTION) die("--attention: this network has no attention", NULL);
            if (!(at = fopen(attention_path, "wb"))) die("cannot write", attention_path);
            fputs(GRMM_MOVEGRADE ? "file,color,move,phase,points_lost,weight_game,weight_phase,score\r\n" : "file,color,move,phase,points_lost,weight_game,weight_phase\r\n", at);
        }
        for (i32 k = 0; k < n_players; k++) {
            if (!mv_count[k]) continue;
            f64 r[NQ];
            grade_of(&net, k, r, &sc);
            for (i32 q = 0; q < NQ; q++) if (!isnan(r[q])) fprintf(g, GRMM_MOVEGRADE ? "%s,%c,%s,%.4f\r\n" : "%s,%c,%s,%.2f\r\n", players[k].file, players[k].color, QN[q], r[q]);
            {   /* the side's own score per phase (20+ moves), and overall when the opening and the middle are graded */
                f64 z[NQ]; run(&net, k, z, 0, NULL, &sc);
                bool ok[NQ] = {phase_graded(k, 1) && phase_graded(k, 2), phase_graded(k, 1), phase_graded(k, 2), phase_graded(k, 3)};
                for (i32 q = 0; q < NQ; q++) if (ok[q] && !isnan(z[q])) fprintf(g, "%s,%c,z_%s,%.4f\r\n", players[k].file, players[k].color, QN[q], z[q]);
            }
#if SCALE
            fprintf(g, "%s,%c,position,%.3f\r\n", players[k].file, players[k].color, scale_position(&net, k, &sc));   /* the learned scale itself */
#endif
            if (at) {   /* each move's share of the attention pool: softmax of its score over the game, and over its phase */
                i32 n = mv_count[k];
                f64 amax[NQ], asum[NQ] = {0};
                for (i32 q = 0; q < NQ; q++) amax[q] = -INFINITY;
                for (i32 m = 0; m < n; m++) {
                    i32 q = 1 + mv_phase[(size_t)mv_start[k] + m];
                    if (sc.sc[m] > amax[0]) amax[0] = sc.sc[m];
                    if (sc.sc[m] > amax[q]) amax[q] = sc.sc[m];
                }
                for (i32 m = 0; m < n; m++) {
                    i32 q = 1 + mv_phase[(size_t)mv_start[k] + m];
                    asum[0] += exp(sc.sc[m] - amax[0]);
                    asum[q] += exp(sc.sc[m] - amax[q]);
                }
                for (i32 m = 0; m < n; m++) {
                    size_t i = (size_t)mv_start[k] + m;
                    i32 q = 1 + mv_phase[i];
                    fprintf(at, GRMM_MOVEGRADE ? "%s,%c,%u,%s,%.2f,%.12g,%.12g" : "%s,%c,%u,%s,%.2f,%.5f,%.5f", players[k].file, players[k].color, mv_number[i], QN[q], mv_loss[i],
                            exp(sc.sc[m] - amax[0]) / asum[0], exp(sc.sc[m] - amax[q]) / asum[q]);
                    if (GRMM_MOVEGRADE) fprintf(at, ",%.12g", sc.gv[m]);
                    fputs("\r\n", at);
                }
            }
            graded++;
        }
        if (at && fclose(at) != 0) die("cannot write", attention_path);
#if GRMM_RANKING
        if (cal_path) {   /* the score -> rank points of each output (cal_map reads between them) */
            FILE *c = fopen(cal_path, "wb");
            if (!c) die("cannot write", cal_path);
            fputs("phase,score,rank\r\n", c);
            for (i32 q = 0; q < NQ; q++) for (i32 i = 0; i < net.cal_n[q]; i++) fprintf(c, "%s,%.6f,%.3f\r\n", QN[q], net.cal_s[q][i], net.cal_r[q][i]);
            if (fclose(c) != 0) die("cannot write", cal_path);
        }
#endif
        if (fclose(g) != 0) die("cannot write", grade_path);
        printf("graded %d players -> %s\n", graded, grade_path);
    }
    return 0;
}
