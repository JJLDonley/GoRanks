/* rank_moves: a per-move rank model, Zhangqi's way: a base table built from all ranks' data, which every per-phase and
 * overall grade is matched against. Four base versions, each its own model: ZQ alone, ZQ + table data, ZQ + human
 * policy, ZQ + table + human policy. No network: every grade is a match against the base table.
 *
 *   rank_moves OUT_PREFIX LABELS.csv REPORT.csv [--test LIST] RAW... | @LIST | --from-dump DUMP.f32
 *   (with RAWIN_SKIP=FILE: each game's first copy only; --from-dump: an earlier RANK_MOVES_DUMP instead of the raws)
 *
 * LABELS.csv: file,color,declared,... (rank_nn --oof: the training players, declared on GoRanks' scale, 1k = 0,
 * 1d = 1, Pro 10, Top pro 11, AI 12). Every move of those players becomes a cell:
 *   zq     Zhangqi's level (1 best .. 6 blunder, level_of() below) x the point loss (6 bins): 36 cells
 *   human  the zq cell x which rank profile of KataGo's human SL net gave the played move the most probability (6
 *          groups 20k-11k .. 7d-9d, or "flat" when they all agree within 20 %) x the 9d profile's probability of the
 *          move (4 bins); "no human policy" is its own value: 36 x 29 cells
 * The base table: for every declared rank and phase (opening 1-60, middle 61-150, end 151+), how often each cell
 * occurs among that rank's moves. A game side is graded by matching its moves against every rank's table:
 *   log-likelihood(rank) = sum over its moves of log P(cell | rank, phase), P smoothed toward all ranks' mix
 *   posterior(rank) ~ prior(rank)^w x exp(log-likelihood / T)
 * The "table" models add the report table (REPORT.csv's game rows: Best Move %, Accuracy, Match %, Avg Point Loss, Key
 * Moment Top Move %, Game Difficulty, Tough Spots per 100 moves, Key Move Found %, Engine Likeness %): each measure cut
 * into tenths per phase, the base table holding how often each rank's games fall in each tenth; the game's measures
 * add log P(tenth | rank, phase) / T2 to the log-likelihood.
 * The grade is the posterior's mean rank, its spread the posterior's SD; overall = all three phases' moves together
 * (and the overall table row). T (moves are not independent, so the raw likelihood is far too sure), T2 and w (0: no
 * prior, 1: the training ranks' mix) are chosen per model and phase by the mean error over all held-out games.
 * Measured as rank_nn: 5 folds by game file (the same hash, so the same folds as V4); each fold's games are graded
 * with the tables built from the other four. Output per model: OUT_PREFIX.<model>.csv (zq, zq_table, human,
 * human_table) with every labelled player's held-out grades (file,color,declared,m_overall,m_overall_sd,...).
 * --test LIST (file and color per line, after a header): games outside the training data (e.g. the
 * KPMC games and the OGS test game), graded by the tables of all training games with each model's chosen T, T2 and w,
 * never counted in a table or a choice -> OUT_PREFIX.test.csv (file,color,model,overall,overall_sd,...), and each
 * test move's cell and pull toward 9d over 6d -> OUT_PREFIX.explain.csv.
 * Since 2026-12-07 (evening): six move-cell versions and nine models (VERSIONS and MODEL_NAMES below); a phase grade
 * needs MIN_PHASE_MOVES of the side's moves in that phase.
 *
 * Build: make (or cc -O2 -std=c17 -I<yyjson src> -I<lzma include> -o rank_moves src/rank_moves.c
 *        <yyjson src>/yyjson.c liblzma.a -lz -lm) */
#include "platform.h"   /* the OS-specific calls (first: it sets the feature macros) */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "yyjson.h"
#include "rawin.h"

typedef int32_t i32;
typedef int64_t i64;
typedef uint64_t u64;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint8_t u8;
typedef float f32;
typedef double f64;

#define FOLDS 5
#define RANK_LO (-14)
#define RANK_HI 12
#define NR (RANK_HI - RANK_LO + 1)
#define PH 3                   /* opening, middle, end */
#define LOSS_BINS 6
#define CELLS_ZQ (6 * LOSS_BINS)
#define HUM_GROUPS 7           /* 6 rank groups + flat */
#define P9_BINS 4
#define HUM (HUM_GROUPS * P9_BINS + 1)   /* + no human policy */
#define RATIO_BINS 5           /* the 9d profile's probability of the move over the 5k profile's, in bands */
#define HUM_NEW (RATIO_BINS * P9_BINS + 1)
#define LEADS 6                /* ZQ1: the mover's lead (behind 10+ / within 10 / ahead 10+) x the move flips the game */
#define CELLS (CELLS_ZQ * HUM * LEADS)   /* the largest version */
#define MIN_PHASE_MOVES 20     /* a phase grade needs 20 of the side's moves in it (Zhangqi's rule) */
/* The move cells, one per version (later versions count a move within 0.1 point of the best as best, and fix the
   human-policy signal):
     0 zq         Zhangqi's levels (best = KataGo's top candidate only) x point loss
     1 human      zq x the rank profile that liked the move most x the 9d profile's probability
     2 zq_tie     best = the top candidate or a move within 0.1 point of it (GoRanks' Best Move rule)
     3 zq_fix     zq_tie, and a win-rate drop alone (under 0.5 point lost) no longer makes an inaccuracy: at 1,000
                  visits such drops are mostly search noise (the OGS test game: deeper Zhangqi analysis called them good)
     4 human_tie  zq_fix x version 1's human part
     5 human_new  zq_fix x log(P9d / P5k) of the move in 5 bands x the 9d profile's probability
     6 human_lead version 1 x the mover's lead before the move (behind 10+ / within 10 / ahead 10+) x whether the move
                  flips the game (the mover's win rate from 50 %+ to under 50 %): ZQ1 (a large lead turning into a
                  smaller win is normal play, a large lead flipping is not)
     7 human_rep  version 1, a repeated mistake counted once (so one mistake does not count many times; repeats are
                  limited to blunders): a blunder (level 6) whose KataGo
                  best point is the same as at one of the side's previous 2 moves that was a blunder too (Zhangqi's
                  rule for repeated blunders) is left out */
#define VERSIONS 8
static const i32 VERSION_CELLS[VERSIONS] = {CELLS_ZQ, CELLS_ZQ * HUM, CELLS_ZQ, CELLS_ZQ, CELLS_ZQ * HUM, CELLS_ZQ * HUM_NEW,
                                            CELLS_ZQ * HUM * LEADS, CELLS_ZQ * HUM};
#define REPEAT_VERSION 7
#define REPEAT_LEVEL 6   /* blunders only (was 4, every mistake: 38 % of mistakes were repeats, ZQ got worse) */
#define ALPHA 50.0             /* smoothing: pseudo-moves of all ranks' mix */

static const char *PHASE_NAMES[PH + 1] = {"overall", "opening", "middle", "end"};
static const char *COLS25 = "ABCDEFGHJKLMNOPQRSTUVWXYZ";

static void die(const char *what, const char *arg) {
    fprintf(stderr, "rank_moves: %s%s%s\n", what, arg ? " " : "", arg ? arg : "");
    exit(1);
}
static void *xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    return memcpy(xrealloc(NULL, n), s, n);
}

/* ---- players (the labels) ---- */
typedef struct { u16 cell[VERSIONS]; u16 turn; u8 phase, repeat; } Move;   /* repeat: a repeated mistake */
typedef struct {
    char *file;
    char color;
    i32 rank, fold;
    bool seen;           /* its game already read (a second copy adds nothing) */
    bool test;           /* --test: graded, never trained on */
    char *name;          /* the side's player name (the record's root PB / PW): OUT_PREFIX.players.csv */
    Move *moves;
    i32 n_moves, cap;
} Player;
static Player *players;
static i32 n_players;
static i32 *slots;
static u64 n_slots;

static u64 hash_key(const char *file, char color) {   /* rank_train.c's: the same folds */
    u64 h = 1469598103934665603ULL;
    for (const char *c = file; *c; c++) h = (h ^ (unsigned char)*c) * 1099511628211ULL;
    return (h ^ (unsigned char)color) * 1099511628211ULL;
}

static i32 find(const char *file, char color) {
    for (u64 s = hash_key(file, color) & (n_slots - 1);; s = (s + 1) & (n_slots - 1)) {
        i32 at = slots[s];
        if (at < 0) return -1;
        if (players[at].color == color && strcmp(players[at].file, file) == 0) return at;
    }
}

/* LABELS.csv (file,color,declared): the training players; with `test` (--test LIST: file and color, comma or tab
   separated, a header line first) games outside the training data, graded by the tables of all training games
   (fold FOLDS) and never counted in them */
static void load_labels(const char *path, bool test) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read", path);
    static char line[8192];
    static i32 cap;
    if (!fgets(line, sizeof line, f)) die("empty", path);
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *file = strtok(line, ",\t"), *color = strtok(NULL, ",\t"), *declared = test ? NULL : strtok(NULL, ",\t");
        if (!file || !color || (!test && (!declared || !*declared))) continue;
        i32 r = test ? 0 : (i32)lround(strtod(declared, NULL));
        if (r < RANK_LO || r > RANK_HI) continue;
        if (n_players == cap) players = xrealloc(players, (size_t)(cap = cap ? cap * 2 : 65536) * sizeof *players);
        Player *p = &players[n_players++];
        memset(p, 0, sizeof *p);
        p->file = xstrdup(file);
        p->color = color[0];
        p->rank = r;
        p->test = test;
        p->fold = test ? FOLDS : (i32)((hash_key(file, 0) >> 16) % FOLDS);
    }
    fclose(f);
}

static void build_index(void) {
    for (n_slots = 1; n_slots < (u64)n_players * 2; n_slots <<= 1) {}
    slots = xrealloc(NULL, n_slots * sizeof *slots);
    for (u64 s = 0; s < n_slots; s++) slots[s] = -1;
    for (i32 k = 0; k < n_players; k++) {
        u64 s = hash_key(players[k].file, players[k].color) & (n_slots - 1);
        while (slots[s] >= 0) s = (s + 1) & (n_slots - 1);
        slots[s] = k;
    }
}

/* ---- the moves ---- */
static f64 num(yyjson_val *v, f64 fallback) { return yyjson_is_num(v) ? yyjson_get_num(v) : fallback; }

static yyjson_val *at_turn(yyjson_val *obj, i64 t) {
    char key[24];
    snprintf(key, sizeof key, "%lld", (long long)t);
    return yyjson_obj_get(obj, key);
}

static i64 board_index(const char *move, i32 size) {
    if (!move || !*move) return -1;
    if ((move[0] == 'p' || move[0] == 'P') && (move[1] == 'a' || move[1] == 'A')) return (i64)size * size;
    char c = move[0];
    if (c >= 'a' && c <= 'z') c = (char)(c - 32);
    const char *col = strchr(COLS25, c);
    if (!col) return -1;
    i64 row = strtol(move + 1, NULL, 10);
    if (row < 1 || row > size) return -1;
    return (i64)(size - row) * size + (col - COLS25);
}

static i32 level_of(f64 dscore, f64 dwr, f64 share, bool top) {   /* Zhangqi's levels */
    if (top) return 1;
    if (dscore <= 2 && dwr <= 0.05) return share > 0.05 ? 2 : 3;
    if (dscore <= 6 && dwr <= 0.15) return 4;
    if (dscore <= 10 && dwr <= 0.30) return 5;
    return 6;
}

static i32 loss_bin(f64 d) { return d <= 0.25 ? 0 : d <= 1 ? 1 : d <= 2 ? 2 : d <= 4 ? 3 : d <= 8 ? 4 : 5; }

static bool rank_of_profile(const char *name, i32 *out) {   /* "rank_5k" -> -4, "rank_3d" -> 3 */
    if (strncmp(name, "rank_", 5) != 0) return false;
    char *end;
    long n = strtol(name + 5, &end, 10);
    if (end == name + 5 || n < 1) return false;
    if (*end == 'k') *out = 1 - (i32)n;
    else if (*end == 'd') *out = (i32)n;
    else return false;
    return true;
}

static i32 group_of(i32 r) { return r <= -10 ? 0 : r <= -5 ? 1 : r <= 0 ? 2 : r <= 3 ? 3 : r <= 6 ? 4 : 5; }

/* the played move's probability in one profile's [[index, p], ...] (top moves plus the played one); -1: no list */
static f64 played_p(yyjson_val *pol, i64 played) {
    if (!yyjson_is_arr(pol)) return -1;
    size_t i, max;
    yyjson_val *pair;
    yyjson_arr_foreach(pol, i, max, pair) {
        yyjson_val *ix = yyjson_arr_get(pair, 0);
        if (yyjson_is_num(ix) && (i64)yyjson_get_num(ix) == played) {
            f64 p = num(yyjson_arr_get(pair, 1), 0);
            return p < 0 ? 0 : p;   /* -1: illegal (the fork) */
        }
    }
    return 0;
}

#ifdef PV_SIGNALS
/* KataGo's best line at turn t (best_pv, full_raw's records): its i-th move, or NULL */
static const char *pv_at(yyjson_val *engine, i64 t, size_t i) {
    yyjson_val *e = t >= 0 ? at_turn(engine, t) : NULL, *pv = e ? yyjson_obj_get(e, "best_pv") : NULL;
    return yyjson_is_arr(pv) ? yyjson_get_str(yyjson_arr_get(pv, i)) : NULL;
}
static bool same(const char *a, const char *b) { return a && b && strcmp(a, b) == 0; }
/* rank_moves.c's dump signals 64..69 (see PV_FEATURES) for move t, played at `played` */
static void pv_signals(yyjson_val *engine, yyjson_val *moves, size_t nm, i64 t, const char *played, f32 *x) {
    const char *own_prev = t >= 2 ? yyjson_get_str(yyjson_arr_get(yyjson_arr_get(moves, (size_t)t - 2), 1)) : NULL;
    const char *opp_last = t >= 1 ? yyjson_get_str(yyjson_arr_get(yyjson_arr_get(moves, (size_t)t - 1), 1)) : NULL;
    const char *best_prev = pv_at(engine, t - 2, 0);
    x[0] = best_prev && own_prev && !same(own_prev, best_prev) && same(played, best_prev);
    x[1] = same(played, pv_at(engine, t - 2, 2));
    for (size_t i = 2; i <= 8; i += 2) if (same(played, pv_at(engine, t - 2, i))) x[2] = 1;
    x[3] = same(opp_last, pv_at(engine, t - 2, 1));
    i32 follow = 0;
    while (follow < 10 && (size_t)t + (size_t)follow < nm
           && same(yyjson_get_str(yyjson_arr_get(yyjson_arr_get(moves, (size_t)t + (size_t)follow), 1)), pv_at(engine, t, (size_t)follow)))
        follow++;
    x[4] = (f32)follow / 10;
    yyjson_val *e = at_turn(engine, t), *pv = e ? yyjson_obj_get(e, "best_pv") : NULL;
    f64 len = yyjson_is_arr(pv) ? (f64)yyjson_arr_size(pv) : 0;
    x[5] = (f32)(len > 20 ? 1 : len / 20);
}
#endif

static void add_move(Player *p, const Move *m) {
    if (p->n_moves == p->cap) p->moves = xrealloc(p->moves, (size_t)(p->cap = p->cap ? p->cap * 2 : 128) * sizeof *p->moves);
    p->moves[p->n_moves++] = *m;
}

/* version 3's levels: a move within 0.1 point of the top is best; a win-rate drop with under 0.5 point lost is not an
   inaccuracy */
static i32 level_fixed(f64 dscore, f64 dwr, f64 share, bool top) {
    if (top || dscore <= 0.1) return 1;
    if (dscore <= 2 && (dwr <= 0.05 || dscore < 0.5)) return share > 0.05 ? 2 : 3;
    return level_of(dscore, dwr, share, false);
}

static i64 n_games, n_moves_read, n_human, n_repeats, n_mistakes;

/* RANK_MOVES_DUMP=FILE (MM1, src/rank_mmg.c: the merged model's move input): every move of every
   labelled and test player as DUMP_COLS f32: the player's index (OUT_PREFIX.players.csv order: see main), the phase
   (0 opening, 1 middle, 2 end), then MOVE_FEATURES numbers:
     0 log(1 + points lost)   1 win rate lost (0..1)   2 KataGo's top candidate   3 within 0.1 point of it
     4 visit share of the move   5 candidate rank / 20 (1: not a candidate)   6 not a candidate
     7 log(1 + the top candidate's lead over the second)   8 the mover's lead / 20 (-2..2)   9 the mover's win rate
     10 move number / 300   11..27 log10(P(move) + 1e-4) / 4 under the 17 rank profiles, 20k .. 9d
     28 the 9d profile's largest probability (how obvious the position)   29 human policy present
     30 the move flips the game (the mover's win rate from 50 %+ to under 50 %)   31 the mover's best win rate so far
     in the game   32 a blown win (a flip after the mover had been at 90 %+)   33 the game's result for the mover
     (+1 won, -1 lost, 0 unknown)   34 a repeated blunder (version 7's rule)
   then every version's cell (VERSIONS numbers, exact): --from-dump reads them as they are.
   Built with -DOWNERSHIP_SIGNALS (MM4's dump), four more from KataGo's ownership (0 when a position has none):
     35 how settled the played point's area was: mean |ownership| over the 3x3 around it (0..1)
     36 the same around KataGo's best point   37 whose area the played point was in: the mover's mean ownership
     over that 3x3 (-1 the opponent's .. +1 the mover's)   38 how much the move changed the board: mean |ownership
     after - before| over every point (0..2)
   Built with -DGROUP_SIGNALS too (MM6's dump), GROUP_FEATURES more from the ownership and the stones (the game
   replayed on a board with captures), the mover's view, 0 when a position has no ownership: see group_signals(). */
#define GROUP_FEATURES 25
/* Built with -DPV_SIGNALS too (GROUP_SIGNALS needed; raws from src/full_raw.c with best_pv), PV_FEATURES more from
   KataGo's best line (best_pv) of the mover's earlier positions: the move played late or out of order (AI-use evasion)
   and how far the game follows the engine's line:
     64 a delayed match: the mover's previous move was not KataGo's best then, and this move is that best point
     65 this move is the next own move of the previous position's line (pv[2] at t-2): the line continued
     66 this move is any later own move of that line (pv[2], pv[4], pv[6], pv[8]): out of order
     67 the opponent's last move was the reply the line expected (pv[1] at t-2)
     68 how far the game follows this position's line: the moves t, t+1, ... that equal pv[0], pv[1], ... (up to 10) / 10
     69 the line's length / 20 (capped at 1): a long line is a forced or clear position */
#define PV_FEATURES 6
#if defined(GROUP_SIGNALS) && !defined(OWNERSHIP_SIGNALS)
#error "GROUP_SIGNALS needs OWNERSHIP_SIGNALS"
#endif
#if defined(PV_SIGNALS) && !defined(GROUP_SIGNALS)
#error "PV_SIGNALS needs GROUP_SIGNALS"
#endif
#ifdef PV_SIGNALS
#define MOVE_FEATURES (39 + GROUP_FEATURES + PV_FEATURES)
#elif defined(GROUP_SIGNALS)
#define MOVE_FEATURES (39 + GROUP_FEATURES)
#elif defined(OWNERSHIP_SIGNALS)
#define MOVE_FEATURES 39
#else
#define MOVE_FEATURES 35
#endif
#define DUMP_COLS (2 + MOVE_FEATURES + VERSIONS)
#define DUMP_PROFILES 17
static FILE *dump;

#ifdef OWNERSHIP_SIGNALS
/* a position's ownership (Black's view, -100..100, row-major from the top-left, as board_index) into own[]; false
   when the record has none */
static bool ownership_of(yyjson_val *e, i32 size, f64 *own) {
    yyjson_val *o = e ? yyjson_obj_get(e, "ownership") : NULL;
    if (!yyjson_is_arr(o) || (i32)yyjson_arr_size(o) < size * size) return false;
    for (i32 i = 0; i < size * size; i++) own[i] = num(yyjson_arr_get(o, (size_t)i), 0) / 100;
    return true;
}
/* the mean of own[] (sign: as is; absolute: |own|) over the 3x3 around a point index; NAN off the board / a pass */
static f64 around(const f64 *own, i32 size, i64 at, bool absolute) {
    if (at < 0 || at >= (i64)size * size) return NAN;
    i32 x = (i32)(at % size), y = (i32)(at / size), n = 0;
    f64 s = 0;
    for (i32 dy = -1; dy <= 1; dy++)
        for (i32 dx = -1; dx <= 1; dx++) {
            i32 xx = x + dx, yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= size || yy >= size) continue;
            f64 v = own[yy * size + xx];
            s += absolute ? fabs(v) : v;
            n++;
        }
    return s / n;
}

/* RANK_MOVES_MAPS=FILE (with RANK_MOVES_DUMP, 19x19 games only; MM5's conv input): one MapRecord per dump row, in
   the same order. The planes are from the mover's view (+ the mover's area), x 100 as int8, row-major from the
   top-left: 0 the ownership before the move, 1 after - before (what the move did), 2 before - before the opponent's
   last move (what that move did); clamped to -127..127. MAP_* flags say which maps the position had. */
#define MAP_N 361
enum { MAP_NOW = 1, MAP_AFTER = 2, MAP_PREV = 4 };
typedef struct {
    int32_t player;   /* the dump's player index */
    uint8_t phase, flags;
    int16_t point;    /* the played point (y * 19 + x), -1 a pass */
    int8_t plane[3][MAP_N];
    uint8_t pad;
} MapRecord;
_Static_assert(sizeof(MapRecord) == 1092, "MapRecord layout");
static FILE *maps;
static int8_t map_q(f64 v) { v = round(v * 100); return (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v); }

/* RANK_MOVES_MAPS5=FILE (MM5: raws from src/full_raw.c, whose engine turns carry best_own, best_pv, played_own):
   MapRecord5, one per dump row. The planes, mover's view, x 100 as int8:
     0 the ownership before the move
     1 what the move did: its own ownership (played_own) - before; without it, the next position's - before
     2 what the opponent's last move did: before - the position before it
     3 what KataGo's best move leads to: best_own - before
     4 / 5 KataGo's best line (best_pv), the mover's / the opponent's moves: 100 for the first, 10 less each step
   MAP5_* flags: which the position had. */
enum { MAP5_NOW = 1, MAP5_AFTER = 2, MAP5_PREV = 4, MAP5_BEST = 8, MAP5_PLAYED_OWN = 16, MAP5_PV = 32 };
typedef struct {
    int32_t player;
    uint8_t phase, flags;
    int16_t point;
    int8_t plane[6][MAP_N];
    uint8_t pad[2];
} MapRecord5;
_Static_assert(sizeof(MapRecord5) == 2176, "MapRecord5 layout");
static FILE *maps5;
static bool own_key(yyjson_val *e, const char *key, f64 *own) {   /* an x100 ownership array of the record */
    yyjson_val *o = e ? yyjson_obj_get(e, key) : NULL;
    if (!yyjson_is_arr(o) || yyjson_arr_size(o) < MAP_N) return false;
    for (i32 i = 0; i < MAP_N; i++) own[i] = num(yyjson_arr_get(o, (size_t)i), 0) / 100;
    return true;
}
#endif

#ifdef GROUP_SIGNALS
/* ---- MM6: the stones and the groups.
   The game is replayed on a board with captures (the records are legal games: no ko or suicide checks). With the
   ownership (0.8 a point, 0.4 influence, under 0.4 unclaimed):
     - points: |own| >= 0.8 for the owner (an opponent stone there is dead: 2, the point and the prisoner), 0.4..0.8
       influence, under 0.4 unclaimed; a side's own stones are not its points (unclaimed), as territory counting
     - a stone is dead when its ownership is 0.8+ for the opponent: it is the opponent's point, never in a group and
       never a cut
     - groups: living stones of one colour, linked when touching (always), or a diagonal, one-point jump, knight's
       move, two-point jump or large knight's move with every other point of the shape's rectangle the colour's at
       0.4+ (a dead enemy stone is; a living enemy stone is a cut): weak ownership in between splits groups
     - a group's strength: the mean ownership of its stones for its colour: strong 0.8+, unsettled 0.4..0.8, weak
   group_signals() writes, the mover's view (m) and the opponent's (o):
     0..4   m points, o points, m influence, o influence, unclaimed (/ 100), before the move
     5..9   the same, after - before (the next position's ownership on the board after the move; 0 without it)
     10..13 m weak groups, their stones, m unsettled groups, their stones (log(1 + n))
     14..17 the same for o
     18     defends: the move within 2 points (5x5) of a stone of an m weak / unsettled group
     19     attacks: the same for an o weak / unsettled group
     20     tenuki: neither, with an m weak / unsettled group on the board: log(1 + its largest one's stones)
     21     m stones that died with the move (alive before, dead after)   22 o stones killed (dead or captured)
     23     m stones saved (weak / unsettled before, strong after)   24 o stones that became strong
     (21..24 log(1 + n)) */
#define GB 25
#define DEAD_AT 0.8
#define POINT_AT 0.8
#define INFL_AT 0.4
enum { CL_NONE, CL_STRONG, CL_UNSETTLED, CL_WEAK, CL_DEAD };
static u8 stones[GB * GB];   /* 0 empty, 1 Black, 2 White: the position before the current move */
static size_t played_to;     /* the moves played onto stones[] */

static i32 nb4(i32 size, i32 p, i32 *n) {
    i32 x = p % size, y = p / size, k = 0;
    if (x > 0) n[k++] = p - 1;
    if (x < size - 1) n[k++] = p + 1;
    if (y > 0) n[k++] = p - size;
    if (y < size - 1) n[k++] = p + size;
    return k;
}
/* the chain at `at` into list (len); true when it has a liberty */
static bool chain_free(const u8 *bd, i32 size, i32 at, i32 *list, i32 *len) {
    static u8 seen[GB * GB];
    memset(seen, 0, (size_t)(size * size));
    u8 col = bd[at];
    bool lib = false;
    i32 n = 0;
    list[n++] = at;
    seen[at] = 1;
    for (i32 h = 0; h < n; h++) {
        i32 nb[4], k = nb4(size, list[h], nb);
        for (i32 j = 0; j < k; j++) {
            i32 q = nb[j];
            if (!bd[q]) lib = true;
            else if (bd[q] == col && !seen[q]) { seen[q] = 1; list[n++] = q; }
        }
    }
    *len = n;
    return lib;
}
static void board_play(u8 *bd, i32 size, i64 at, u8 col) {
    if (at < 0 || at >= (i64)size * size || bd[at] || (col != 1 && col != 2)) return;   /* a pass, bad data */
    bd[at] = col;
    i32 nb[4], k = nb4(size, (i32)at, nb);
    static i32 list[GB * GB];
    for (i32 j = 0; j < k; j++) {
        i32 len;
        if (bd[nb[j]] == 3 - col && !chain_free(bd, size, nb[j], list, &len))
            for (i32 i = 0; i < len; i++) bd[list[i]] = 0;
    }
}
static u8 colour_of(const char *c) { return !c ? 0 : (c[0] == 'B' || c[0] == 'b') ? 1 : (c[0] == 'W' || c[0] == 'w') ? 2 : 0; }

typedef struct {
    f64 points[3], infl[3], unclaimed;   /* by colour 1, 2 */
    i32 weak_g[3], weak_s[3], unset_g[3], unset_s[3], biggest_open[3];   /* biggest_open: the largest non-strong group */
    u8 cls[GB * GB];                     /* each stone's class (CL_*) */
} Pos;
static i32 uf[GB * GB];
static i32 uf_find(i32 a) { while (uf[a] != a) a = uf[a] = uf[uf[a]]; return a; }

static void analyse_pos(const u8 *bd, i32 size, const f64 *own, Pos *P) {
    i32 n = size * size;
    memset(P, 0, sizeof *P);
    /* the points, territory counting */
    for (i32 i = 0; i < n; i++) {
        f64 a = fabs(own[i]);
        u8 owner = own[i] >= 0 ? 1 : 2;
        if (a < INFL_AT || bd[i] == owner) { P->unclaimed++; continue; }
        if (a >= POINT_AT) P->points[owner] += bd[i] == 3 - owner ? 2 : 1;
        else P->infl[owner]++;
    }
    /* living stones, linked into groups */
    static bool alive[GB * GB];
    for (i32 i = 0; i < n; i++) {
        uf[i] = i;
        alive[i] = bd[i] && (bd[i] == 1 ? own[i] : -own[i]) > -DEAD_AT;
        if (bd[i] && !alive[i]) P->cls[i] = CL_DEAD;
    }
    static const i32 SHAPES[][2] = {{1, 0}, {1, 1}, {2, 0}, {2, 1}, {3, 0}, {3, 1}};   /* |dx|, |dy| (and swapped) */
    for (i32 p = 0; p < n; p++) {
        if (!alive[p]) continue;
        u8 c = bd[p];
        f64 cs = c == 1 ? 1 : -1;
        i32 px = p % size, py = p / size;
        for (i32 s = 0; s < 6; s++)
            for (i32 swap = 0; swap < 2; swap++) {
                if (swap && SHAPES[s][0] == SHAPES[s][1]) continue;
                i32 ax = swap ? SHAPES[s][1] : SHAPES[s][0], ay = swap ? SHAPES[s][0] : SHAPES[s][1];
                for (i32 sx = -1; sx <= 1; sx += 2)
                    for (i32 sy = -1; sy <= 1; sy += 2) {
                        if ((!ax && sx > 0) || (!ay && sy > 0)) continue;   /* each offset once */
                        i32 qx = px + sx * ax, qy = py + sy * ay;
                        if (qx < 0 || qy < 0 || qx >= size || qy >= size) continue;
                        i32 q = qy * size + qx;
                        if (q <= p || !alive[q] || bd[q] != c) continue;   /* each pair once */
                        bool link = true;
                        if (ax + ay > 1) {   /* not touching: every other point of the rectangle */
                            i32 x0 = px < qx ? px : qx, x1 = px < qx ? qx : px, y0 = py < qy ? py : qy, y1 = py < qy ? qy : py;
                            for (i32 y = y0; y <= y1 && link; y++)
                                for (i32 x = x0; x <= x1 && link; x++) {
                                    i32 r = y * size + x;
                                    if (r == p || r == q) continue;
                                    if (bd[r] == c && alive[r]) continue;       /* its own living stone */
                                    if (bd[r] == 3 - c && alive[r]) link = false;   /* a cut */
                                    else if (cs * own[r] < INFL_AT) link = false;   /* not the colour's: weak, split */
                                }
                        }
                        if (link) { i32 a = uf_find(p), b = uf_find(q); if (a != b) uf[a] = b; }
                    }
            }
    }
    /* the groups' strength */
    static f64 sum[GB * GB];
    static i32 cnt[GB * GB];
    for (i32 i = 0; i < n; i++) { sum[i] = 0; cnt[i] = 0; }
    for (i32 i = 0; i < n; i++) if (alive[i]) { i32 r = uf_find(i); sum[r] += bd[i] == 1 ? own[i] : -own[i]; cnt[r]++; }
    for (i32 r = 0; r < n; r++) {
        if (!cnt[r]) continue;
        f64 m = sum[r] / cnt[r];
        u8 c = bd[r];
        u8 cl = m >= POINT_AT ? CL_STRONG : m >= INFL_AT ? CL_UNSETTLED : CL_WEAK;
        sum[r] = cl;   /* reused: the root's class */
        if (cl == CL_WEAK) { P->weak_g[c]++; P->weak_s[c] += cnt[r]; }
        if (cl == CL_UNSETTLED) { P->unset_g[c]++; P->unset_s[c] += cnt[r]; }
        if (cl != CL_STRONG && cnt[r] > P->biggest_open[c]) P->biggest_open[c] = cnt[r];
    }
    for (i32 i = 0; i < n; i++) if (alive[i]) P->cls[i] = (u8)sum[uf_find(i)];
}

/* the GROUP_FEATURES signals of a move (see above): bd / own the position before it, own_next the next position's
   ownership (NULL: none), mover 1 / 2, at the played point */
static void group_signals(const u8 *bd, i32 size, const f64 *own, const f64 *own_next, u8 mover, i64 at, f32 *g) {
    static Pos A, B;
    static u8 after[GB * GB];
    u8 opp = 3 - mover;
    i32 n = size * size;
    analyse_pos(bd, size, own, &A);
    g[0] = (f32)(A.points[mover] / 100); g[1] = (f32)(A.points[opp] / 100);
    g[2] = (f32)(A.infl[mover] / 100); g[3] = (f32)(A.infl[opp] / 100); g[4] = (f32)(A.unclaimed / 100);
    g[10] = (f32)log1p(A.weak_g[mover]); g[11] = (f32)log1p(A.weak_s[mover]);
    g[12] = (f32)log1p(A.unset_g[mover]); g[13] = (f32)log1p(A.unset_s[mover]);
    g[14] = (f32)log1p(A.weak_g[opp]); g[15] = (f32)log1p(A.weak_s[opp]);
    g[16] = (f32)log1p(A.unset_g[opp]); g[17] = (f32)log1p(A.unset_s[opp]);
    bool defend = false, attack = false;
    if (at >= 0 && at < n) {
        i32 x = (i32)(at % size), y = (i32)(at / size);
        for (i32 dy = -2; dy <= 2; dy++)
            for (i32 dx = -2; dx <= 2; dx++) {
                i32 xx = x + dx, yy = y + dy;
                if (xx < 0 || yy < 0 || xx >= size || yy >= size) continue;
                i32 r = yy * size + xx;
                if (A.cls[r] != CL_UNSETTLED && A.cls[r] != CL_WEAK) continue;
                if (bd[r] == mover) defend = true;
                else attack = true;
            }
    }
    g[18] = defend; g[19] = attack;
    g[20] = !defend && !attack && A.biggest_open[mover] ? (f32)log1p(A.biggest_open[mover]) : 0;
    if (!own_next) return;
    memcpy(after, bd, (size_t)n);
    board_play(after, size, at, mover);
    analyse_pos(after, size, own_next, &B);
    g[5] = (f32)((B.points[mover] - A.points[mover]) / 100); g[6] = (f32)((B.points[opp] - A.points[opp]) / 100);
    g[7] = (f32)((B.infl[mover] - A.infl[mover]) / 100); g[8] = (f32)((B.infl[opp] - A.infl[opp]) / 100);
    g[9] = (f32)((B.unclaimed - A.unclaimed) / 100);
    i32 died = 0, killed = 0, saved = 0, escaped = 0;
    for (i32 i = 0; i < n; i++) {
        if (!bd[i] || A.cls[i] == CL_DEAD) continue;
        bool gone = after[i] != bd[i];
        if (bd[i] == mover) {
            if (gone || B.cls[i] == CL_DEAD) died++;
            else if (A.cls[i] != CL_STRONG && B.cls[i] == CL_STRONG) saved++;
        } else {
            if (gone || B.cls[i] == CL_DEAD) killed++;
            else if (A.cls[i] != CL_STRONG && B.cls[i] == CL_STRONG) escaped++;
        }
    }
    g[21] = (f32)log1p(died); g[22] = (f32)log1p(killed); g[23] = (f32)log1p(saved); g[24] = (f32)log1p(escaped);
}
#endif

static void read_record(char *text, size_t n) {
    yyjson_doc *doc = yyjson_read_opts(text, n, YYJSON_READ_INSITU | YYJSON_READ_ALLOW_INF_AND_NAN, NULL, NULL);
    if (!doc) return;
    yyjson_val *r = yyjson_doc_get_root(doc);
    const char *file = yyjson_get_str(yyjson_obj_get(r, "file"));
    yyjson_val *moves = yyjson_obj_get(r, "moves"), *engine = yyjson_obj_get(r, "engine");
    yyjson_val *human = yyjson_obj_get(r, "human"), *profiles = yyjson_obj_get(r, "profiles");
    i32 size = (i32)num(yyjson_obj_get(r, "size"), 19);
    if (!file || !yyjson_is_arr(moves) || !yyjson_is_obj(engine) || size < 2 || size > 25) { yyjson_doc_free(doc); return; }
    i32 who[2] = {find(file, 'B'), find(file, 'W')};
    for (i32 s = 0; s < 2; s++) if (who[s] >= 0 && players[who[s]].seen) who[s] = -1;
    if (who[0] < 0 && who[1] < 0) { yyjson_doc_free(doc); return; }
    yyjson_val *root = yyjson_obj_get(r, "root");
    for (i32 s = 0; s < 2; s++) {
        const char *nm = yyjson_get_str(yyjson_obj_get(root, s ? "PW" : "PB"));
        if (who[s] >= 0 && nm && !players[who[s]].name) players[who[s]].name = xstrdup(nm);
    }
    /* the rank profiles: their index and rank; the 9d one */
    enum { MAXP = 64 };
    i32 prof_at[MAXP], prof_rank[MAXP], n_prof = 0, ref = -1, ref5k = -1;
    if (yyjson_is_arr(profiles)) {
        size_t i, max;
        yyjson_val *pv;
        yyjson_arr_foreach(profiles, i, max, pv) {
            const char *name = yyjson_get_str(pv);
            i32 rk;
            if (!name || !rank_of_profile(name, &rk) || n_prof == MAXP) continue;
            prof_at[n_prof] = (i32)i;
            prof_rank[n_prof++] = rk;
            if (strcmp(name, "rank_9d") == 0) ref = (i32)i;
            if (strcmp(name, "rank_5k") == 0) ref5k = (i32)i;
        }
    }
    size_t nm = yyjson_arr_size(moves);
#ifdef GROUP_SIGNALS
    memset(stones, 0, sizeof stones);   /* the setup stones (handicap), then the moves as the loop reaches them */
    played_to = 0;
    {
        yyjson_val *setup = yyjson_obj_get(r, "setup"), *sv;
        size_t i, max;
        if (yyjson_is_arr(setup))
            yyjson_arr_foreach(setup, i, max, sv)
                board_play(stones, size, board_index(yyjson_get_str(yyjson_arr_get(sv, 1)), size), colour_of(yyjson_get_str(yyjson_arr_get(sv, 0))));
    }
#endif
    /* the result from each side's view (root RE: "B+..." / "W+..."), and each side's best win rate so far */
    const char *re = yyjson_get_str(yyjson_obj_get(root, "RE"));
    i32 won[2] = {0, 0};
    if (re && (re[0] == 'B' || re[0] == 'b') && re[1] == '+') { won[0] = 1; won[1] = -1; }
    if (re && (re[0] == 'W' || re[0] == 'w') && re[1] == '+') { won[0] = -1; won[1] = 1; }
    f64 best_wr[2] = {0, 0};
    /* each side's last 2 moves: a mistake (level 4+)? and KataGo's best point then */
    bool was_mistake[2][2] = {{false, false}, {false, false}};
    char was_best[2][2][8] = {{"", ""}, {"", ""}};
    for (size_t t = 0; t < nm; t++) {
#ifdef GROUP_SIGNALS
        for (; played_to < t; played_to++) {   /* stones[]: the position before move t, whatever the loop skips */
            yyjson_val *pm = yyjson_arr_get(moves, played_to);
            board_play(stones, size, board_index(yyjson_get_str(yyjson_arr_get(pm, 1)), size), colour_of(yyjson_get_str(yyjson_arr_get(pm, 0))));
        }
#endif
        yyjson_val *mv = yyjson_arr_get(moves, t), *e = at_turn(engine, (i64)t);
        const char *col = yyjson_get_str(yyjson_arr_get(mv, 0)), *played = yyjson_get_str(yyjson_arr_get(mv, 1));
        yyjson_val *cands = e ? yyjson_obj_get(e, "moves") : NULL;
        if (!col || !played || !yyjson_is_arr(cands) || yyjson_arr_size(cands) == 0) continue;
        i32 side = (col[0] == 'W' || col[0] == 'w') ? 1 : 0;
        if (who[side] < 0) continue;
        f64 sign = side ? -1.0 : 1.0;
        yyjson_val *top = yyjson_arr_get_first(cands);
        f64 top_lead = num(yyjson_obj_get(top, "scoreLead"), NAN), top_wr = num(yyjson_obj_get(top, "winrate"), NAN);
        if (isnan(top_lead) || isnan(top_wr)) continue;
        f64 total = 0, lead = NAN, wr = NAN, share = 0;
        bool is_top = false;
        i32 cand_at = -1;
        size_t i, max;
        yyjson_val *c;
        yyjson_arr_foreach(cands, i, max, c) total += num(yyjson_obj_get(c, "visits"), 0);
        if (total <= 0) continue;
        yyjson_arr_foreach(cands, i, max, c) {
            const char *m = yyjson_get_str(yyjson_obj_get(c, "move"));
            if (m && strcmp(m, played) == 0) {
                lead = num(yyjson_obj_get(c, "scoreLead"), NAN);
                wr = num(yyjson_obj_get(c, "winrate"), NAN);
                share = num(yyjson_obj_get(c, "visits"), 0) / total;
                is_top = i == 0;
                cand_at = (i32)i;
                break;
            }
        }
        if (isnan(lead)) {
            yyjson_val *next = at_turn(engine, (i64)t + 1), *root = next ? yyjson_obj_get(next, "root") : NULL;
            if (!root) continue;
            lead = num(yyjson_obj_get(root, "scoreLead"), NAN);
            wr = num(yyjson_obj_get(root, "winrate"), NAN);
            if (isnan(lead) || isnan(wr)) continue;
        }
        f64 dscore = sign * (top_lead - lead), dwr = sign * (top_wr - wr);
        i32 lb = loss_bin(dscore > 0 ? dscore : 0);
        f64 wr_before = side ? 1 - top_wr : top_wr, wr_after = side ? 1 - wr : wr, lead_before = sign * top_lead;
        bool flip = wr_before >= 0.5 && wr_after < 0.5, blown = flip && best_wr[side] >= 0.9;
        if (wr_before > best_wr[side]) best_wr[side] = wr_before;
        i32 lf = (lead_before < -10 ? 0 : lead_before <= 10 ? 1 : 2) * 2 + flip;
        const char *best_move = yyjson_get_str(yyjson_obj_get(top, "move"));
        bool mistake = level_of(dscore, dwr, share, is_top) >= REPEAT_LEVEL, repeat = false;
        for (i32 h = 0; h < 2 && mistake && best_move; h++)
            if (was_mistake[side][h] && strcmp(was_best[side][h], best_move) == 0) repeat = true;
        was_mistake[side][1] = was_mistake[side][0];
        memcpy(was_best[side][1], was_best[side][0], sizeof was_best[side][0]);
        was_mistake[side][0] = mistake;
        snprintf(was_best[side][0], sizeof was_best[side][0], "%s", best_move ? best_move : "");
        n_repeats += repeat;
        n_mistakes += mistake;
        i32 zq = (level_of(dscore, dwr, share, is_top) - 1) * LOSS_BINS + lb;
        i32 zq_tie = (level_of(dscore, dwr, share, is_top || dscore <= 0.1) - 1) * LOSS_BINS + lb;
        i32 zq_fix = (level_fixed(dscore, dwr, share, is_top) - 1) * LOSS_BINS + lb;
        /* the human part */
        i32 hum = HUM - 1, hum_new = HUM_NEW - 1;
        yyjson_val *ht = human ? at_turn(human, (i64)t) : NULL;
        i64 pi = board_index(played, size);
        if (yyjson_is_arr(ht) && pi >= 0 && n_prof > 0 && ref >= 0) {
            f64 best = -1, worst = 2;
            i32 best_rank = 0;
            bool ok = true;
            for (i32 k = 0; k < n_prof; k++) {
                f64 p = played_p(yyjson_arr_get(ht, (size_t)prof_at[k]), pi);
                if (p < 0) { ok = false; break; }
                if (p > best) { best = p; best_rank = prof_rank[k]; }
                if (p < worst) worst = p;
            }
            f64 p9 = ok ? played_p(yyjson_arr_get(ht, (size_t)ref), pi) : -1;
            if (ok && p9 >= 0) {
                i32 g = best <= 0 || worst >= best / 1.2 ? 6 : group_of(best_rank);
                i32 b9 = p9 < 0.02 ? 0 : p9 < 0.10 ? 1 : p9 < 0.40 ? 2 : 3;
                hum = g * P9_BINS + b9;
                n_human++;
                f64 p5 = ref5k >= 0 ? played_p(yyjson_arr_get(ht, (size_t)ref5k), pi) : -1;
                if (p5 >= 0) {
                    f64 ratio = log((p9 + 1e-4) / (p5 + 1e-4));
                    i32 rb = ratio < -1 ? 0 : ratio < -0.3 ? 1 : ratio < 0.3 ? 2 : ratio < 1 ? 3 : 4;
                    hum_new = rb * P9_BINS + b9;
                }
            }
        }
        i32 phase = t < 60 ? 0 : t < 150 ? 1 : 2;
        f32 row[DUMP_COLS] = {0};
        if (dump) {
            f64 second = yyjson_arr_size(cands) > 1 ? num(yyjson_obj_get(yyjson_arr_get(cands, 1), "scoreLead"), NAN) : NAN;
            f64 mover_lead = sign * top_lead / 20;
            row[0] = (f32)who[side];
            row[1] = (f32)phase;
            f32 *x = row + 2;
            x[0] = (f32)log1p(dscore > 0 ? dscore : 0);
            x[1] = (f32)(dwr < 0 ? 0 : dwr > 1 ? 1 : dwr);
            x[2] = is_top;
            x[3] = is_top || dscore <= 0.1;
            x[4] = (f32)share;
            x[5] = cand_at < 0 ? 1.0f : (f32)(cand_at > 20 ? 20 : cand_at) / 20;
            x[6] = cand_at < 0;
            x[7] = isnan(second) ? 0 : (f32)log1p(fmax(0, sign * (top_lead - second)));
            x[8] = (f32)(mover_lead < -2 ? -2 : mover_lead > 2 ? 2 : mover_lead);
            x[9] = (f32)(side ? 1 - top_wr : top_wr);
            x[10] = (f32)t / 300;
            x[30] = flip;
            x[31] = (f32)best_wr[side];
            x[32] = blown;
            x[33] = (f32)won[side];
            x[34] = repeat;
#ifdef OWNERSHIP_SIGNALS
            {
                static f64 own[25 * 25], own_after[25 * 25];
                if (ownership_of(e, size, own)) {
                    f64 sp = around(own, size, pi, true), sb = around(own, size, board_index(best_move ? best_move : "", size), true);
                    f64 mine = around(own, size, pi, false);
                    x[35] = isnan(sp) ? 0 : (f32)sp;
                    x[36] = isnan(sb) ? 0 : (f32)sb;
                    x[37] = isnan(mine) ? 0 : (f32)(sign * mine);
                    if (ownership_of(at_turn(engine, (i64)t + 1), size, own_after)) {
                        f64 d = 0;
                        for (i32 i = 0; i < size * size; i++) d += fabs(own_after[i] - own[i]);
                        x[38] = (f32)(d / (size * size));
                    }
#ifdef GROUP_SIGNALS
                    {
                        bool next = ownership_of(at_turn(engine, (i64)t + 1), size, own_after);
                        group_signals(stones, size, own, next ? own_after : NULL, (u8)(side + 1), pi, x + 39);
                    }
#endif
#ifdef PV_SIGNALS
                    pv_signals(engine, moves, nm, (i64)t, played, x + 39 + GROUP_FEATURES);
#endif
                }
                if (maps) {
                    static MapRecord mr;
                    static f64 a[MAP_N], p[MAP_N];
                    memset(&mr, 0, sizeof mr);
                    mr.player = who[side];
                    mr.phase = (uint8_t)phase;
                    mr.point = (int16_t)(size == 19 && pi >= 0 && pi < MAP_N ? pi : -1);
                    if (size == 19 && ownership_of(e, size, own)) {
                        mr.flags |= MAP_NOW;
                        for (i32 i = 0; i < MAP_N; i++) mr.plane[0][i] = map_q(sign * own[i]);
                        if (ownership_of(at_turn(engine, (i64)t + 1), size, a)) {
                            mr.flags |= MAP_AFTER;
                            for (i32 i = 0; i < MAP_N; i++) mr.plane[1][i] = map_q(sign * (a[i] - own[i]));
                        }
                        if (t > 0 && ownership_of(at_turn(engine, (i64)t - 1), size, p)) {
                            mr.flags |= MAP_PREV;
                            for (i32 i = 0; i < MAP_N; i++) mr.plane[2][i] = map_q(sign * (own[i] - p[i]));
                        }
                    }
                    if (fwrite(&mr, sizeof mr, 1, maps) != 1) die("cannot write the maps", NULL);
                    if (maps5) {
                        static MapRecord5 m5;
                        static f64 o2[MAP_N];
                        memset(&m5, 0, sizeof m5);
                        m5.player = mr.player; m5.phase = mr.phase; m5.point = mr.point;
                        if (mr.flags & MAP_NOW) {
                            m5.flags |= MAP5_NOW;
                            memcpy(m5.plane[0], mr.plane[0], MAP_N);
                            memcpy(m5.plane[2], mr.plane[2], MAP_N);
                            if (mr.flags & MAP_PREV) m5.flags |= MAP5_PREV;
                            if (own_key(e, "played_own", o2)) {
                                m5.flags |= MAP5_PLAYED_OWN | MAP5_AFTER;
                                for (i32 i = 0; i < MAP_N; i++) m5.plane[1][i] = map_q(sign * (o2[i] - own[i]));
                            } else if (mr.flags & MAP_AFTER) { m5.flags |= MAP5_AFTER; memcpy(m5.plane[1], mr.plane[1], MAP_N); }
                            if (own_key(e, "best_own", o2)) {
                                m5.flags |= MAP5_BEST;
                                for (i32 i = 0; i < MAP_N; i++) m5.plane[3][i] = map_q(sign * (o2[i] - own[i]));
                            }
                        }
                        yyjson_val *pv = e ? yyjson_obj_get(e, "best_pv") : NULL;
                        if (size == 19 && yyjson_is_arr(pv)) {
                            size_t k, kmax; yyjson_val *pm;
                            yyjson_arr_foreach(pv, k, kmax, pm) {
                                i64 at = board_index(yyjson_get_str(pm) ? yyjson_get_str(pm) : "", size);
                                if (at < 0 || at >= MAP_N) continue;
                                int v = 100 - 10 * (int)k; if (v < 10) v = 10;
                                int8_t *pl = m5.plane[4 + (k & 1)];
                                if (pl[at] == 0) pl[at] = (int8_t)v;   /* a point played twice in the line: its first time */
                            }
                            m5.flags |= MAP5_PV;
                        }
                        if (fwrite(&m5, sizeof m5, 1, maps5) != 1) die("cannot write the maps", NULL);
                    }
                    static i64 n_maps;
                    if (++n_maps % 16384 == 0) {   /* ~18 MB: written out and dropped from the page cache (WSL memory) */

                        fflush(maps);
                        plat_sync(fileno(maps));
                        plat_drop_cache(fileno(maps));
                    }
                }
            }
#endif
            if (yyjson_is_arr(ht) && pi >= 0 && n_prof == DUMP_PROFILES && ref >= 0) {
                i32 idx[DUMP_PROFILES];   /* the profiles by rank, 20k first */
                for (i32 k = 0; k < n_prof; k++) idx[k] = k;
                for (i32 a = 1; a < n_prof; a++)
                    for (i32 b = a; b > 0 && prof_rank[idx[b]] < prof_rank[idx[b - 1]]; b--) { i32 s = idx[b]; idx[b] = idx[b - 1]; idx[b - 1] = s; }
                bool ok = true;
                for (i32 k = 0; k < n_prof && ok; k++) {
                    f64 p = played_p(yyjson_arr_get(ht, (size_t)prof_at[idx[k]]), pi);
                    if (p < 0) ok = false; else x[11 + k] = (f32)(log10(p + 1e-4) / 4);
                }
                yyjson_val *pol9 = yyjson_arr_get(ht, (size_t)ref), *pair;
                f64 pmax = 0;
                size_t pa, pm;
                if (yyjson_is_arr(pol9)) yyjson_arr_foreach(pol9, pa, pm, pair) pmax = fmax(pmax, num(yyjson_arr_get(pair, 1), 0));
                if (ok) { x[28] = (f32)pmax; x[29] = 1; }
                else for (i32 k = 11; k < 30; k++) x[k] = 0;
            }
        }
        Move m = {{(u16)zq, (u16)(zq * HUM + hum), (u16)zq_tie, (u16)zq_fix, (u16)(zq_fix * HUM + hum),
                   (u16)(zq_fix * HUM_NEW + hum_new), (u16)((zq * HUM + hum) * LEADS + lf), (u16)(zq * HUM + hum)},
                  (u16)t, (u8)phase, (u8)repeat};
        if (dump) {
            for (i32 v = 0; v < VERSIONS; v++) row[2 + MOVE_FEATURES + v] = m.cell[v];
            if (fwrite(row, sizeof row, 1, dump) != 1) die("cannot write the move dump", NULL);
        }
        add_move(&players[who[side]], &m);
        n_moves_read++;
    }
    for (i32 s = 0; s < 2; s++) if (who[s] >= 0) players[who[s]].seen = true;
    n_games++;
    yyjson_doc_free(doc);
}

/* ---- --from-dump DUMP: the moves from an earlier run's RANK_MOVES_DUMP instead of the raws, for
   quicker experiments (the packed raws take ~30 minutes to unpack and parse, the dump a minute). The dump carries
   every version's cell as read_record made it, so the grades are exactly those of a raw run (a new cell version needs
   one raw read to be dumped). Player names are not in the dump. ---- */
static void load_from_dump(const char *path) {
    char idx_path[4096], line[4096];
    snprintf(idx_path, sizeof idx_path, "%s.players.csv", path);
    FILE *f = fopen(idx_path, "rb");
    if (!f) die("cannot read", idx_path);
    i32 cap = 0, *map = NULL;
    if (!fgets(line, sizeof line, f)) die("empty", idx_path);
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = 0;
        char *a = strtok(line, ","), *file = strtok(NULL, ","), *color = strtok(NULL, ",");
        if (!a || !file || !color) continue;
        i32 k = (i32)strtol(a, NULL, 10);
        if (k >= cap) { i32 old = cap; cap = k * 2 + 1024; map = xrealloc(map, (size_t)cap * sizeof *map); for (i32 j = old; j < cap; j++) map[j] = -1; }
        map[k] = find(file, color[0]);
    }
    fclose(f);
    if (!(f = fopen(path, "rb"))) die("cannot read", path);
    f32 row[DUMP_COLS];
    while (fread(row, sizeof row, 1, f) == 1) {
        i32 k = (i32)row[0], at = k >= 0 && k < cap ? map[k] : -1;
        if (at < 0) continue;
        Move m;
        for (i32 v = 0; v < VERSIONS; v++) m.cell[v] = (u16)row[2 + MOVE_FEATURES + v];
        m.turn = (u16)lround(row[2 + 10] * 300.0);
        m.phase = (u8)row[1];
        m.repeat = row[2 + 34] > 0.5f;
        n_repeats += m.repeat;
        add_move(&players[at], &m);
        players[at].seen = true;
        n_moves_read++;
    }
    fclose(f);
    free(map);
}

/* ---- the report table: each game side's measures per phase (--table REPORT.csv, its "game" rows) ---- */
#define TM 9
static const char *TABLE_COLS[TM] = {"top1", "accuracy", "match_pct", "mean_loss", "critical_top1", "difficulty_9d",
                                     "hard_per_100", "hard_found_pct", "engine_like_pct"};
#define TBINS 10
static f32 *tval;   /* [player][PH + 1][TM], NAN where missing */

static i32 split(char *line, char **cols, i32 max) {
    i32 n = 0;
    for (char *c = line;; ) {
        if (n < max) cols[n++] = c;
        char *comma = strchr(c, ',');
        if (!comma) break;
        *comma = 0;
        c = comma + 1;
    }
    return n;
}

static void load_table(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read", path);
    tval = xrealloc(NULL, (size_t)n_players * (PH + 1) * TM * sizeof *tval);
    for (size_t k = 0; k < (size_t)n_players * (PH + 1) * TM; k++) tval[k] = NAN;
    static char line[1 << 16];
    enum { MAXC = 256 };
    char *cols[MAXC];
    if (!fgets(line, sizeof line, f)) die("empty", path);
    line[strcspn(line, "\r\n")] = 0;
    i32 nh = split(line, cols, MAXC), c_level = -1, c_game = -1, c_color = -1, c_phase = -1, c_m[TM];
    for (i32 m = 0; m < TM; m++) c_m[m] = -1;
    for (i32 k = 0; k < nh; k++) {
        if (!strcmp(cols[k], "level")) c_level = k;
        if (!strcmp(cols[k], "game")) c_game = k;
        if (!strcmp(cols[k], "color")) c_color = k;
        if (!strcmp(cols[k], "phase")) c_phase = k;
        for (i32 m = 0; m < TM; m++) if (!strcmp(cols[k], TABLE_COLS[m])) c_m[m] = k;
    }
    if (c_level < 0 || c_game < 0 || c_color < 0 || c_phase < 0) die("not a report table", path);
    for (i32 m = 0; m < TM; m++) if (c_m[m] < 0) die("the report table lacks", TABLE_COLS[m]);
    i64 rows = 0;
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\r\n")] = 0;
        i32 n = split(line, cols, MAXC);
        if (n < nh || strcmp(cols[c_level], "game") != 0) continue;
        i32 q = -1;
        for (i32 k = 0; k <= PH; k++) if (!strcmp(cols[c_phase], PHASE_NAMES[k])) q = k;
        char *space = strrchr(cols[c_game], ' ');   /* "file.sgf B": the game and its side */
        if (space) *space = 0;
        i32 at = q < 0 ? -1 : find(cols[c_game], space ? space[1] : cols[c_color][0]);
        if (at < 0) continue;
        for (i32 m = 0; m < TM; m++)
            tval[((size_t)at * (PH + 1) + q) * TM + m] = *cols[c_m[m]] ? (f32)strtod(cols[c_m[m]], NULL) : NAN;
        rows++;
    }
    fclose(f);
    fprintf(stderr, "report table: %lld game rows of labelled players\n", (long long)rows);
}

/* ---- the base tables and the grades ---- */
static u32 counts[VERSIONS][FOLDS][NR][PH][CELLS];   /* moves per version, fold, rank, phase, cell */
static i64 rank_players[FOLDS][NR];

static i32 n_cells(i32 v) { return VERSION_CELLS[v]; }

static const f64 TS[] = {1, 2, 3, 5, 8, 12, 20, 30, 50, 80};
#define NT ((i32)(sizeof TS / sizeof *TS))
static const f64 TS2[] = {1, 1.5, 2, 3, 5, 8, 12};
#define NT2 ((i32)(sizeof TS2 / sizeof *TS2))

typedef struct { f64 n, abs, sq, sum, within; } Err;
static void err_add(Err *e, f64 d) { e->n++; e->abs += fabs(d); e->sq += d * d; e->sum += d; e->within += fabs(d) <= 1; }

/* the models: a cells version, with or without the report table */
#define MODELS 11
/* "human" is ZQ0: GoRanks' Zhangqi-style per-move model, research */
static const char *MODEL_NAMES[MODELS] = {"zq", "zq_table", "human", "human_table", "zq_tie", "zq_fix", "human_tie",
                                          "human_new", "human_new_table", "human_lead", "human_rep"};
static const i32 MODEL_CELLS[MODELS] = {0, 0, 1, 1, 2, 3, 4, 5, 5, 6, 7};
static const bool MODEL_TABLE[MODELS] = {false, true, false, true, false, false, false, false, true, false, false};

static f32 *ll, *tll;           /* [player][cells version][PH + 1][NR], [player][PH + 1][NR] */
static f64 fprior[FOLDS + 1][NR];   /* [FOLDS]: all training games (--test) */

static int cmp_f32(const void *a, const void *b) { f32 x = *(const f32 *)a, y = *(const f32 *)b; return (x > y) - (x < y); }

static bool has_phase(const Player *p, i32 q) {   /* overall: any move; a phase: MIN_PHASE_MOVES of them */
    if (q == 0) return p->n_moves > 0;
    i32 n = 0;
    for (i32 m = 0; m < p->n_moves; m++) n += p->moves[m].phase == q - 1;
    return n >= MIN_PHASE_MOVES;
}

/* one grade: the posterior's mean and SD; false when the player has no moves in the phase */
static bool grade(i32 k, i32 model, i32 q, f64 t, f64 t2, i32 w, f64 *mean, f64 *sd) {
    const Player *p = &players[k];
    const f32 *L = ll + (((size_t)k * VERSIONS + MODEL_CELLS[model]) * (PH + 1) + q) * NR;
    const f32 *TL = tll + ((size_t)k * (PH + 1) + q) * NR;
    f64 lp[NR], mx = -INFINITY;
    for (i32 r = 0; r < NR; r++) {
        lp[r] = isinf(L[r]) || fprior[p->fold][r] <= 0 ? -INFINITY
              : L[r] / t + (MODEL_TABLE[model] ? TL[r] / t2 : 0) + w * log(fprior[p->fold][r]);
        if (lp[r] > mx) mx = lp[r];
    }
    if (isinf(mx)) return false;
    f64 z = 0, m1 = 0, m2 = 0;
    for (i32 r = 0; r < NR; r++) if (!isinf(lp[r])) { f64 e = exp(lp[r] - mx); z += e; m1 += e * (r + RANK_LO); }
    m1 /= z;
    for (i32 r = 0; r < NR; r++) if (!isinf(lp[r])) m2 += exp(lp[r] - mx) / z * pow(r + RANK_LO - m1, 2);
    *mean = m1;
    *sd = sqrt(m2);
    return true;
}

/* ---- ZQ0 saved (grading new games without the
   30-minute rebuild). RANK_MOVES_SAVE=FILE writes, after a training run, the "human" model (ZQ0) as a text table:
     # comment lines
     t,PHASE,T,PRIOR        per phase (overall, opening, middle, end): the temperature and whether the prior is used
     prior,RANK,P           the training games' share of each rank (0: too few games, never graded there)
     logp,RANK,PHASE,CELL,L log P(cell | rank, phase) from every training game (version 1's cells, smoothed)
   RANK_MOVES_MODEL=FILE grades the --test games with that table instead of training (OUT_PREFIX.grzqv0.csv). */
#define SAVE_VERSION 1         /* cells version 1 */
#define SAVE_MODEL 2           /* MODEL_NAMES[2] = "human" = ZQ0 */
static f64 logp[NR][PH][CELLS], saved_logp[NR][PH][CELLS];

static void save_grzq(const char *path, const f64 *bt, const i32 *bw) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    fprintf(f, "# ZQ0 (src/rank_moves.c, model \"human\"): per-move base table. Ranks %d (15k) .. %d; phases "
               "opening 1-60, middle 61-150, end 151+; %d cells = Zhangqi level x point-loss bin x HumanSL group x p9d bin\n",
            RANK_LO, RANK_HI, n_cells(SAVE_VERSION));
    fputs("# a grade: sum over the side's moves of logp[rank][phase][cell], / T, + PRIOR x log(prior[rank]); the posterior's "
          "mean (and SD) over the ranks with prior > 0\n", f);
    for (i32 q = 0; q <= PH; q++) fprintf(f, "t,%s,%g,%d\n", PHASE_NAMES[q], bt[q], bw[q]);
    for (i32 r = 0; r < NR; r++) fprintf(f, "prior,%d,%.9g\n", r + RANK_LO, fprior[FOLDS][r]);
    for (i32 r = 0; r < NR; r++)
        for (i32 ph = 0; ph < PH; ph++)
            for (i32 c = 0; c < n_cells(SAVE_VERSION); c++) fprintf(f, "logp,%d,%d,%d,%.9g\n", r + RANK_LO, ph, c, saved_logp[r][ph][c]);
    if (fclose(f) != 0) die("cannot write", path);
    fprintf(stderr, "ZQ0 table -> %s\n", path);
}

static void load_grzq(const char *path, f64 *bt, i32 *bw) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read", path);
    static char line[512];
    i32 n_logp = 0, n_t = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        char *kind = strtok(line, ",\r\n");
        if (!kind) continue;
        if (strcmp(kind, "t") == 0) {
            char *ph = strtok(NULL, ","), *t = strtok(NULL, ","), *w = strtok(NULL, ",\r\n");
            for (i32 q = 0; q <= PH && ph && t && w; q++)
                if (strcmp(ph, PHASE_NAMES[q]) == 0) { bt[q] = strtod(t, NULL); bw[q] = (i32)strtol(w, NULL, 10); n_t++; }
        } else if (strcmp(kind, "prior") == 0) {
            i32 r = (i32)strtol(strtok(NULL, ","), NULL, 10) - RANK_LO;
            if (r >= 0 && r < NR) fprior[FOLDS][r] = strtod(strtok(NULL, ",\r\n"), NULL);
        } else if (strcmp(kind, "logp") == 0) {
            i32 r = (i32)strtol(strtok(NULL, ","), NULL, 10) - RANK_LO, ph = (i32)strtol(strtok(NULL, ","), NULL, 10),
                c = (i32)strtol(strtok(NULL, ","), NULL, 10);
            if (r < 0 || r >= NR || ph < 0 || ph >= PH || c < 0 || c >= n_cells(SAVE_VERSION)) die("bad logp row in", path);
            saved_logp[r][ph][c] = strtod(strtok(NULL, ",\r\n"), NULL);
            n_logp++;
        }
    }
    fclose(f);
    if (n_t != PH + 1 || n_logp != NR * PH * n_cells(SAVE_VERSION)) die("incomplete ZQ0 table", path);
}

/* the --test games graded with a saved table: OUT_PREFIX.grzqv0.csv (file,color,overall,overall_sd,...) */
static void apply_grzq(const char *model_path, const char *prefix) {
    f64 bt[PH + 1];
    i32 bw[PH + 1];
    load_grzq(model_path, bt, bw);
    ll = xrealloc(NULL, (size_t)n_players * VERSIONS * (PH + 1) * NR * sizeof *ll);
    tll = xrealloc(NULL, (size_t)n_players * (PH + 1) * NR * sizeof *tll);
    char path[4096];
    snprintf(path, sizeof path, "%s.grzqv0.csv", prefix);
    FILE *out = fopen(path, "wb");
    if (!out) die("cannot write", path);
    fputs("file,color", out);
    for (i32 q = 0; q <= PH; q++) fprintf(out, ",%s,%s_sd", PHASE_NAMES[q], PHASE_NAMES[q]);
    fputs("\r\n", out);
    i32 graded = 0;
    for (i32 k = 0; k < n_players; k++) {
        Player *p = &players[k];
        if (!p->test || !p->n_moves) continue;
        f32 *L = ll + ((size_t)k * VERSIONS + SAVE_VERSION) * (PH + 1) * NR;
        f64 acc[PH + 1][NR];
        memset(acc, 0, sizeof acc);
        for (i32 m = 0; m < p->n_moves; m++) {
            i32 ph = p->moves[m].phase, c = p->moves[m].cell[SAVE_VERSION];
            for (i32 r = 0; r < NR; r++) { acc[1 + ph][r] += saved_logp[r][ph][c]; acc[0][r] += saved_logp[r][ph][c]; }
        }
        for (i32 q = 0; q <= PH; q++)
            for (i32 r = 0; r < NR; r++) L[q * NR + r] = fprior[FOLDS][r] > 0 ? (f32)acc[q][r] : -INFINITY;
        fprintf(out, "%s,%c", p->file, p->color);
        for (i32 q = 0; q <= PH; q++) {
            f64 mean, sd;
            if (has_phase(p, q) && grade(k, SAVE_MODEL, q, bt[q], 1, bw[q], &mean, &sd)) fprintf(out, ",%.2f,%.2f", mean, sd);
            else fputs(",,", out);
        }
        fputs("\r\n", out);
        graded++;
    }
    if (fclose(out) != 0) die("cannot write", path);
    fprintf(stderr, "ZQ0: graded %d players -> %s\n", graded, path);
}

int main(int argc, char **argv) {
    if (argc < 5) { fputs("rank_moves OUT_PREFIX LABELS.csv REPORT.csv [--test LIST] RAW... | @LIST\n", stderr); return 2; }
    load_labels(argv[2], false);
    i32 n_labelled = n_players, first_raw = 4;
    if (argc > 6 && strcmp(argv[4], "--test") == 0) { load_labels(argv[5], true); first_raw = 6; }
    build_index();
    fprintf(stderr, "labels: %d players, %d test players\n", n_labelled, n_players - n_labelled);
    load_table(argv[3]);
    const char *dump_path = getenv("RANK_MOVES_DUMP");
    if (dump_path && *dump_path && !(dump = fopen(dump_path, "wb"))) die("cannot write", dump_path);
#ifdef OWNERSHIP_SIGNALS
    const char *maps_path = getenv("RANK_MOVES_MAPS");
    if (dump && maps_path && *maps_path && !(maps = fopen(maps_path, "wb"))) die("cannot write", maps_path);
    const char *maps5_path = getenv("RANK_MOVES_MAPS5");   /* needs RANK_MOVES_MAPS too: written beside it */
    if (maps && maps5_path && *maps5_path && !(maps5 = fopen(maps5_path, "wb"))) die("cannot write", maps5_path);
#endif
    char **files = argv + first_raw;
    i32 n_files = argc - first_raw;
    if (n_files == 1 && files[0][0] == '@') {
        FILE *list = fopen(files[0] + 1, "rb");
        if (!list) die("cannot read", files[0] + 1);
        static char line[4096];
        n_files = 0;
        files = NULL;
        while (fgets(line, sizeof line, list)) {
            size_t len = strcspn(line, "\r\n");
            if (!len) continue;
            line[len] = 0;
            files = xrealloc(files, (size_t)(n_files + 1) * sizeof *files);
            files[n_files++] = xstrdup(line);
        }
        fclose(list);
    }
    if (n_files == 2 && strcmp(files[0], "--from-dump") == 0) { load_from_dump(files[1]); n_files = 0; }
    for (i32 a = 0; a < n_files; a++) {
        RawIn *in = rawin_open(files[a]);
        if (!in) die("cannot read", files[a]);
        char *text;
        size_t n;
        while (rawin_next(in, &text, &n)) read_record(text, n);
        rawin_close(in);
        if (a % 500 == 499) fprintf(stderr, "  %d of %d raw files, %lld games\n", a + 1, n_files, (long long)n_games);
    }
    i32 with_moves = 0;
    for (i32 k = 0; k < n_players; k++) with_moves += players[k].n_moves > 0 && !players[k].test;
    for (i32 k = 0; k < n_players; k++)
        if (players[k].test && !players[k].n_moves) fprintf(stderr, "test game without moves: %s %c\n", players[k].file, players[k].color);
    fprintf(stderr, "repeated blunders: %lld of %lld blunders (%.1f %%)\n", (long long)n_repeats, (long long)n_mistakes,
            100.0 * (f64)n_repeats / (f64)(n_mistakes ? n_mistakes : 1));
    fprintf(stderr, "read %lld games, %lld moves (%.0f %% with human policy), %d of %d players have moves\n",
            (long long)n_games, (long long)n_moves_read, 100.0 * n_human / (n_moves_read ? n_moves_read : 1), with_moves, n_players);
    {   /* who played each side: the per-player tests (groups of games by the same player) */
        char path[4096];
        snprintf(path, sizeof path, "%s.players.csv", argv[1]);
        FILE *pf = fopen(path, "wb");
        if (!pf) die("cannot write", path);
        fputs("file,color,player\r\n", pf);
        for (i32 k = 0; k < n_players; k++) {
            if (!players[k].n_moves || !players[k].name) continue;
            fprintf(pf, "%s,%c,", players[k].file, players[k].color);
            for (const char *c = players[k].name; *c; c++) if (*c != ',' && *c != '\r' && *c != '\n') fputc(*c, pf);
            fputs("\r\n", pf);
        }
        if (fclose(pf) != 0) die("cannot write", path);
    }
    if (dump) {   /* the dump's player indices: RANK_MOVES_DUMP.players.csv (index,file,color,test) */
        if (fclose(dump) != 0) die("cannot write the move dump", NULL);
#ifdef OWNERSHIP_SIGNALS
        if (maps && fclose(maps) != 0) die("cannot write the maps", NULL);
        if (maps5 && fclose(maps5) != 0) die("cannot write the maps", NULL);
#endif
        char path[4096];
        snprintf(path, sizeof path, "%s.players.csv", dump_path);
        FILE *pf = fopen(path, "wb");
        if (!pf) die("cannot write", path);
        fputs("index,file,color,test\r\n", pf);
        for (i32 k = 0; k < n_players; k++)
            if (players[k].n_moves) fprintf(pf, "%d,%s,%c,%d\r\n", k, players[k].file, players[k].color, players[k].test);
        if (fclose(pf) != 0) die("cannot write", path);
    }
    if (dump && getenv("RANK_MOVES_DUMP_ONLY")) return 0;   /* MM2's grader: the dump is all it needs */
    const char *model_path = getenv("RANK_MOVES_MODEL");
    if (model_path && *model_path) { apply_grzq(model_path, argv[1]); return 0; }
    /* RANK_MOVES_SUBSET=1: the raws are meant to cover only some of the labelled games (a re-analysed subset) */
    if (with_moves * 2 < n_labelled && !getenv("RANK_MOVES_SUBSET")) die("fewer than half the labelled players have moves (wrong raws?)", NULL);

    for (i32 k = 0; k < n_players; k++) {
        Player *p = &players[k];
        if (!p->n_moves || p->test) continue;
        rank_players[p->fold][p->rank - RANK_LO]++;
        for (i32 m = 0; m < p->n_moves; m++)
            for (i32 v = 0; v < VERSIONS; v++)
                if (!(v == REPEAT_VERSION && p->moves[m].repeat)) counts[v][p->fold][p->rank - RANK_LO][p->moves[m].phase][p->moves[m].cell[v]]++;
    }
    bool usable[FOLDS + 1][NR];
    for (i32 f = 0; f <= FOLDS; f++) {   /* each fold's training mix of ranks */
        f64 all = 0;
        for (i32 r = 0; r < NR; r++) {
            fprior[f][r] = 0;
            for (i32 g = 0; g < FOLDS; g++) if (g != f) fprior[f][r] += (f64)rank_players[g][r];
            usable[f][r] = fprior[f][r] >= 20;
            all += fprior[f][r];
        }
        for (i32 r = 0; r < NR; r++) fprior[f][r] = all > 0 && usable[f][r] ? fprior[f][r] / all : 0;
    }

    /* the moves' base table: per player, cells version and phase (0 overall), each rank's log-likelihood from the
       other folds' table */
    ll = xrealloc(NULL, (size_t)n_players * VERSIONS * (PH + 1) * NR * sizeof *ll);
    /* --test: every test move's cell and its pull, log P(cell | 9d) - log P(cell | 6d) by the table of all training
       games: > 0 reads as 9d-like play, < 0 as 6d-like (it explains a low phase grade) */
    char explain_path[4096];
    snprintf(explain_path, sizeof explain_path, "%s.explain.csv", argv[1]);
    FILE *explain = n_players > n_labelled ? fopen(explain_path, "wb") : NULL;
    if (explain) fputs("file,color,version,move,phase,level,loss_bin,human,pull_9d_vs_6d\r\n", explain);
    static f64 tab[NR][PH][CELLS];
    for (i32 v = 0; v < VERSIONS; v++) {
        i32 nc = n_cells(v);
        for (i32 f = 0; f <= FOLDS; f++) {   /* fold FOLDS: the test games, by every training game */
            memset(tab, 0, sizeof tab);
            for (i32 r = 0; r < NR; r++)
                for (i32 g = 0; g < FOLDS; g++) {
                    if (g == f) continue;
                    for (i32 ph = 0; ph < PH; ph++)
                        for (i32 c = 0; c < nc; c++) tab[r][ph][c] += counts[v][g][r][ph][c];
                }
            for (i32 ph = 0; ph < PH; ph++) {
                static f64 mix[CELLS];
                f64 mix_n = 0;
                memset(mix, 0, sizeof mix);
                for (i32 r = 0; r < NR; r++) for (i32 c = 0; c < nc; c++) { mix[c] += tab[r][ph][c]; mix_n += tab[r][ph][c]; }
                for (i32 r = 0; r < NR; r++) {
                    f64 n_r = 0;
                    for (i32 c = 0; c < nc; c++) n_r += tab[r][ph][c];
                    for (i32 c = 0; c < nc; c++) {
                        f64 bg = (mix[c] + 0.5) / (mix_n + 0.5 * nc);
                        logp[r][ph][c] = log((tab[r][ph][c] + ALPHA * bg) / (n_r + ALPHA));
                    }
                }
            }
            if (v == SAVE_VERSION && f == FOLDS) memcpy(saved_logp, logp, sizeof logp);   /* every training game's table */
            for (i32 k = 0; k < n_players; k++) {
                Player *p = &players[k];
                if (p->fold != f) continue;
                f32 *out = ll + (((size_t)k * VERSIONS + v) * (PH + 1)) * NR;
                f64 acc[PH + 1][NR];
                memset(acc, 0, sizeof acc);
                for (i32 m = 0; m < p->n_moves; m++) {
                    if (v == REPEAT_VERSION && p->moves[m].repeat) continue;   /* a repeated mistake counts once */
                    i32 ph = p->moves[m].phase, c = p->moves[m].cell[v];
                    for (i32 r = 0; r < NR; r++) { acc[1 + ph][r] += logp[r][ph][c]; acc[0][r] += logp[r][ph][c]; }
                    if (explain && p->test) {
                        i32 hn = v == 1 || v == 4 ? HUM : v == 5 ? HUM_NEW : 1, zqc = c / hn;
                        fprintf(explain, "%s,%c,%d,%d,%s,%d,%d,%d,%.3f\r\n", p->file, p->color, v, p->moves[m].turn + 1,
                                PHASE_NAMES[1 + ph], zqc / LOSS_BINS + 1, zqc % LOSS_BINS, hn > 1 ? c % hn : -1,
                                logp[9 - RANK_LO][ph][c] - logp[6 - RANK_LO][ph][c]);
                    }
                }
                for (i32 q = 0; q <= PH; q++)
                    for (i32 r = 0; r < NR; r++) out[q * NR + r] = usable[f][r] ? (f32)acc[q][r] : -INFINITY;
            }
        }
    }

    /* the report table's base table: each measure cut into tenths (per phase, over all labelled players), and per
       rank and phase how often a game falls in each tenth; a game's log-likelihood = the sum over its measures */
    tll = xrealloc(NULL, (size_t)n_players * (PH + 1) * NR * sizeof *tll);
    static f32 edges[PH + 1][TM][TBINS - 1];
    {
        f32 *vals = xrealloc(NULL, (size_t)n_players * sizeof *vals);
        for (i32 q = 0; q <= PH; q++)
            for (i32 m = 0; m < TM; m++) {
                i32 n = 0;
                for (i32 k = 0; k < n_players; k++) {
                    f32 x = tval[((size_t)k * (PH + 1) + q) * TM + m];
                    if (!isnan(x) && !players[k].test) vals[n++] = x;
                }
                qsort(vals, (size_t)n, sizeof *vals, cmp_f32);
                for (i32 b = 0; b < TBINS - 1; b++) edges[q][m][b] = n ? vals[(size_t)n * (b + 1) / TBINS] : 0;
            }
        free(vals);
    }
    static f64 th[NR][PH + 1][TM][TBINS];
    for (i32 f = 0; f <= FOLDS; f++) {
        memset(th, 0, sizeof th);
        for (i32 k = 0; k < n_players; k++) {
            const Player *p = &players[k];
            if (p->fold == f || !p->n_moves || p->test) continue;
            for (i32 q = 0; q <= PH; q++)
                for (i32 m = 0; m < TM; m++) {
                    f32 x = tval[((size_t)k * (PH + 1) + q) * TM + m];
                    if (isnan(x)) continue;
                    i32 b = 0;
                    while (b < TBINS - 1 && x > edges[q][m][b]) b++;
                    th[p->rank - RANK_LO][q][m][b]++;
                }
        }
        for (i32 k = 0; k < n_players; k++) {
            const Player *p = &players[k];
            if (p->fold != f) continue;
            f32 *out = tll + (size_t)k * (PH + 1) * NR;
            for (i32 q = 0; q <= PH; q++)
                for (i32 r = 0; r < NR; r++) {
                    f64 s = 0;
                    for (i32 m = 0; m < TM; m++) {
                        f32 x = tval[((size_t)k * (PH + 1) + q) * TM + m];
                        if (isnan(x)) continue;
                        i32 b = 0;
                        while (b < TBINS - 1 && x > edges[q][m][b]) b++;
                        f64 n_r = 0, mix = 0, mix_n = 0;
                        for (i32 j = 0; j < TBINS; j++) n_r += th[r][q][m][j];
                        for (i32 rr = 0; rr < NR; rr++) { mix += th[rr][q][m][b]; for (i32 j = 0; j < TBINS; j++) mix_n += th[rr][q][m][j]; }
                        f64 bg = (mix + 0.5) / (mix_n + 0.5 * TBINS);
                        s += log((th[r][q][m][b] + 20.0 * bg) / (n_r + 20.0));
                    }
                    out[q * NR + r] = (f32)s;
                }
        }
    }

    /* per model and phase: T (and T2 for the table) and w by the mean error over all held-out games; then grade,
       report, write */
    static const char *GROUPS[5] = {"all", "15k-1k", "1d-6d", "7d-9d", "Pro / Top pro"};
    char test_path[4096];
    snprintf(test_path, sizeof test_path, "%s.test.csv", argv[1]);
    FILE *test_out = n_players > n_labelled ? fopen(test_path, "wb") : NULL;
    if (n_players > n_labelled && !test_out) die("cannot write", test_path);
    if (test_out) {
        fputs("file,color,model", test_out);
        for (i32 q = 0; q <= PH; q++) fprintf(test_out, ",%s,%s_sd", PHASE_NAMES[q], PHASE_NAMES[q]);
        fputs("\r\n", test_out);
    }
    for (i32 model = 0; model < MODELS; model++) {
        char path[4096];
        snprintf(path, sizeof path, "%s.%s.csv", argv[1], MODEL_NAMES[model]);
        FILE *out = fopen(path, "wb");
        if (!out) die("cannot write", path);
        fputs("file,color,declared", out);
        for (i32 q = 0; q <= PH; q++) fprintf(out, ",m_%s,m_%s_sd", PHASE_NAMES[q], PHASE_NAMES[q]);
        fputs("\r\n", out);
        f64 bt[PH + 1], bt2[PH + 1];
        i32 bw[PH + 1];
        for (i32 q = 0; q <= PH; q++) {
            f64 best = INFINITY;
            for (i32 w = 0; w < 2; w++)
                for (i32 ti = 0; ti < NT; ti++)
                    for (i32 t2 = 0; t2 < (MODEL_TABLE[model] ? NT2 : 1); t2++) {
                        f64 abs_sum = 0, mean, sd;
                        i64 n = 0;
                        for (i32 k = 0; k < n_players; k++)
                            if (players[k].n_moves && !players[k].test && has_phase(&players[k], q) && grade(k, model, q, TS[ti], TS2[t2], w, &mean, &sd)) {
                                abs_sum += fabs(mean - players[k].rank);
                                n++;
                            }
                        f64 mae = n ? abs_sum / n : INFINITY;
                        if (mae < best) { best = mae; bt[q] = TS[ti]; bt2[q] = TS2[t2]; bw[q] = w; }
                    }
        }
        Err err[PH + 1][5];
        memset(err, 0, sizeof err);
        for (i32 k = 0; k < n_players; k++) {
            const Player *p = &players[k];
            if (!p->n_moves) continue;
            if (p->test) {
                fprintf(test_out, "%s,%c,%s", p->file, p->color, MODEL_NAMES[model]);
                for (i32 q = 0; q <= PH; q++) {
                    f64 mean, sd;
                    if (has_phase(p, q) && grade(k, model, q, bt[q], bt2[q], bw[q], &mean, &sd)) fprintf(test_out, ",%.2f,%.2f", mean, sd);
                    else fputs(",,", test_out);
                }
                fputs("\r\n", test_out);
                continue;
            }
            fprintf(out, "%s,%c,%d", p->file, p->color, p->rank);
            for (i32 q = 0; q <= PH; q++) {
                f64 mean, sd;
                if (!has_phase(p, q) || !grade(k, model, q, bt[q], bt2[q], bw[q], &mean, &sd)) { fputs(",,", out); continue; }
                fprintf(out, ",%.3f,%.3f", mean, sd);
                i32 g = p->rank <= 0 ? 1 : p->rank <= 6 ? 2 : p->rank <= 9 ? 3 : 4;
                err_add(&err[q][0], mean - p->rank);
                err_add(&err[q][g], mean - p->rank);
            }
            fputs("\r\n", out);
        }
        if (fclose(out) != 0) die("cannot write", path);
        const char *save_path = getenv("RANK_MOVES_SAVE");
        if (model == SAVE_MODEL && save_path && *save_path) save_grzq(save_path, bt, bw);
        printf("== %s, %d-fold, held-out games -> %s\n", MODEL_NAMES[model], FOLDS, path);
        for (i32 q = 0; q <= PH; q++) {
            printf(" %s (T %.0f", PHASE_NAMES[q], bt[q]);
            if (MODEL_TABLE[model]) printf(", table T %.1f", bt2[q]);
            printf(", prior %s):\n", bw[q] ? "training mix" : "none");
            for (i32 g = 0; g < 5; g++) {
                const Err *e = &err[q][g];
                if (!e->n) continue;
                printf("  %-15s %6.0f players: mean error %.2f ranks, RMSE %.2f, bias %+.2f, within 1 rank %.0f%%\n", GROUPS[g], e->n,
                       e->abs / e->n, sqrt(e->sq / e->n), e->sum / e->n, 100 * e->within / e->n);
            }
        }
        fflush(stdout);
    }
    if (test_out && fclose(test_out) != 0) die("cannot write", test_path);
    if (explain && fclose(explain) != 0) die("cannot write", explain_path);
    return 0;
}

