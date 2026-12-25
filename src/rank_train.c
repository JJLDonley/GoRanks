/* rank_train: the rank graph (curves + weights) and the grades, in C. Same model as the earlier Python version (archived).
 *
 *   rank_train OUT.json --report REP.csv... --engine ER.csv... [--extra VOL.csv...] [--levels LV.csv...]
 *                       [--grade PERF.csv] [--detail DETAIL.csv]
 *
 * Every input may be many files (one per batch): a rebuild merges the batches' small per-game tables, it never
 * re-reads the per-move data. REP: report rows (only level "game" is read), ER: engine_rank rows (qualities),
 * VOL: volatility rows (one per phase), LV: per-move levels (move quality per phase).
 *
 * For each measure and declared rank the curve point is the median of the training games (per server when it has
 * MIN_GAMES games, else the pooled median), made monotone; a measure's weight is (slope / within-rank spread)^2.
 * Training games: server kgs / ogs / fox, players at most 2 ranks apart, declared 15k .. Top pro (-14 .. 11);
 * AI (12) is a fixed default above them.
 * Build: cc -O2 -std=c17 -o rank_train rank_train.c -lm
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200112L   /* fileno, posix_fadvise: a read table's pages are not kept in the file cache */
#endif
#include "platform.h"   /* the OS-specific calls (first: it sets the feature macros) */
#include "platform.h"   /* the OS-specific calls (first: it sets the feature macros) */
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "phase_rule.h"

typedef int32_t i32;
typedef int64_t i64;
typedef uint64_t u64;
typedef double f64;

#define AI_LEVEL 12.0
#define MIN_GAMES 15
#define MAX_RANK_GAP 2
#define RANK_LO (-14)
#define RANK_HI 11       /* Top pro: the last rank with a data point (AI, 12, is the fixed default) */
#define RANKS (RANK_HI - RANK_LO + 1)
#define CORE 7            /* the measures that make the Performance Rank */
#define MEASURES 22
#define PHASES 4          /* overall, opening, middle, end */
#define MAX_SERVERS 8
#define NONE NAN

static const char *KEYS[MEASURES] = {
    "accuracy", "match_pct", "top1", "mean_loss", "critical_top1", "hard_found_pct", "move_quality",
    "difficulty_9d", "score_swing", "lead_changes", "steadiness", "max_loss",
    "pl_0", "pl_1", "pl_2", "pl_3", "pl_4", "wl_0", "wl_1", "wl_2", "wl_3", "wl_4"};
static const char *LABELS[MEASURES] = {
    "Accuracy", "Match %", "Best Move %", "Avg Point Loss", "Key Moment Top Move %", "Key Move Found %", "Move quality",
    "Game Difficulty (9d) %", "Score swing", "Lead changes", "Steadiness", "Biggest loss",
    "< 0.5 pts", "0.5–" "2 pts", "2–" "5 pts", "5–" "10 pts", "10+ pts",
    "< 2 %", "2–" "5 %", "5–" "10 %", "10–" "20 %", "20 %+"};
/* direction (+1: higher is better; 0: from the data) and the AI default at rank 12: fixed values (90 %+, 0.1 points
   lost per move), not the median of the AI games in the data */
static const i32 SIGNS[MEASURES] = {+1, +1, +1, -1, +1, +1, +1};
static const f64 ANCHORS[MEASURES] = {90.0, 90.0, 0.9, 0.1, 0.9, 90.0, AI_LEVEL};
static const char *PHASE_NAMES[PHASES] = {"overall", "opening", "middle", "end"};
static const char *TRAIN_SERVERS[] = {"kgs", "ogs", "fox"};

typedef struct {
    bool has;               /* a report game row of this phase */
    i32 order;              /* position of that row among the phase's rows */
    i32 server;
    f64 declared;           /* rank value, NONE when unknown */
    f64 v[MEASURES];
    f64 positions;          /* the volatility table's positions (rank_nn --loss-shares: loss counts per position) */
} PhaseRow;

typedef struct {
    char *file;
    char color;
    PhaseRow p[PHASES];
    f64 quality;            /* whole-game move quality (engine_rank) */
    f64 level_sum[PHASES];  /* per-phase move quality from the levels */
    i32 level_n[PHASES];
} Player;

static Player *players;
static i32 n_players, cap_players;
static i32 *slots;
static u64 n_slots;
static char server_names[MAX_SERVERS][16];
static i32 n_servers;
static i32 phase_rows[PHASES];

static void die(const char *what, const char *detail) {
    fprintf(stderr, "rank_train: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    exit(1);
}

static void *xrealloc(void *p, size_t n) {
    p = realloc(p, n);
    if (!p) die("out of memory", NULL);
    return p;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    return memcpy(xrealloc(NULL, n), s, n);
}

static u64 hash_key(const char *file, char color) {
    u64 h = 1469598103934665603ULL;
    for (const char *c = file; *c; c++) h = (h ^ (unsigned char)*c) * 1099511628211ULL;
    return (h ^ (unsigned char)color) * 1099511628211ULL;
}

static void rehash(void) {
    n_slots = n_slots ? n_slots * 2 : 1 << 16;
    slots = xrealloc(slots, n_slots * sizeof *slots);
    for (u64 k = 0; k < n_slots; k++) slots[k] = -1;
    for (i32 k = 0; k < n_players; k++) {
        u64 at = hash_key(players[k].file, players[k].color) & (n_slots - 1);
        while (slots[at] >= 0) at = (at + 1) & (n_slots - 1);
        slots[at] = k;
    }
}

static i32 find_player(const char *file, char color, bool add) {
    if ((u64)n_players * 2 >= n_slots) rehash();
    u64 at = hash_key(file, color) & (n_slots - 1);
    while (slots[at] >= 0) {
        Player *p = &players[slots[at]];
        if (p->color == color && strcmp(p->file, file) == 0) return slots[at];
        at = (at + 1) & (n_slots - 1);
    }
    if (!add) return -1;
    if (n_players == cap_players) {
        cap_players = cap_players ? cap_players * 2 : 4096;
        players = xrealloc(players, (size_t)cap_players * sizeof *players);
    }
    Player *p = &players[n_players];
    memset(p, 0, sizeof *p);
    p->file = xstrdup(file);
    p->color = color;
    p->quality = NONE;
    slots[at] = n_players;
    return n_players++;
}

static i32 server_id(const char *name) {
    for (i32 k = 0; k < n_servers; k++)
        if (strcmp(server_names[k], name) == 0) return k;
    if (n_servers == MAX_SERVERS) die("too many servers", name);
    snprintf(server_names[n_servers], sizeof server_names[0], "%s", name);
    return n_servers++;
}

static const char *train_only;   /* --train-servers a,b: only these servers train (the rest are graded only) */

static bool curve_server(i32 server) {   /* a server with rank curves of its own */
    for (size_t k = 0; k < sizeof TRAIN_SERVERS / sizeof *TRAIN_SERVERS; k++)
        if (strcmp(server_names[server], TRAIN_SERVERS[k]) == 0) return true;
    return false;
}

static i32 label_top;   /* below: the highest declared rank that trains */

static bool train_server(i32 server) {
    /* the curves: servers with curves of their own; the networks with AI labels (--label-top 12): every server listed
       in --train-servers (pro and CGOS games are where the Top pro and AI games are) */
    if (!curve_server(server) && !(label_top > RANK_HI && train_only)) return false;
    if (!train_only) return true;
    size_t n = strlen(server_names[server]);
    for (const char *s = train_only; s; s = strchr(s, ',') ? strchr(s, ',') + 1 : NULL)
        if (strncmp(s, server_names[server], n) == 0 && (s[n] == 0 || s[n] == ',')) return true;
    return false;
}

/* 1k = 0, 1d = 1, Pro / Top pro / AI (or 1p / 2p / 3p) = 10 / 11 / 12; NONE when unreadable (rank_gap.rank_value) */
static f64 rank_value(const char *text) {
    char t[64];
    size_t n = 0;
    while (*text == ' ') text++;
    for (; *text && n + 1 < sizeof t; text++) t[n++] = (char)(*text >= 'A' && *text <= 'Z' ? *text + 32 : *text);
    while (n && t[n - 1] == ' ') n--;
    t[n] = 0;
    if (strcmp(t, "pro") == 0) return 10;
    if (strcmp(t, "top pro") == 0) return 11;
    if (strcmp(t, "ai") == 0) return 12;
    i64 num = 0;
    size_t digits = 0;
    for (size_t k = 0; k < n; k++)
        if (t[k] >= '0' && t[k] <= '9') { num = num * 10 + (t[k] - '0'); digits++; }
    size_t at = digits;
    while (at < n && t[at] == ' ') at++;
    char unit = at < n ? t[at] : 0;
    if (!digits || (unit != 'k' && unit != 'd' && unit != 'p')) return NONE;
    if (unit == 'k') return (f64)(1 - num);
    if (unit == 'd') return (f64)num;
    return 9.0 + (f64)(num < 1 ? 1 : num > 3 ? 3 : num);
}

/* ---- CSV (the tables have no quoted fields; a quoted field is still read as one) ---- */

typedef struct {
    FILE *f;
    char *line;
    size_t cap;
    char **field;
    i32 n, cap_fields;
    char **header;
    i32 n_header;
} Csv;

static bool csv_read(Csv *c) {
    size_t len = 0;
    for (;;) {   /* one whole line, however long */
        if (c->cap < len + 4096) c->line = xrealloc(c->line, c->cap = (c->cap ? c->cap * 2 : 1 << 16));
        if (!fgets(c->line + len, (int)(c->cap - len), c->f)) {
            if (!len) return false;
            break;
        }
        len += strlen(c->line + len);
        if (len && c->line[len - 1] == '\n') break;
    }
    while (len && (c->line[len - 1] == '\n' || c->line[len - 1] == '\r')) c->line[--len] = 0;
    c->n = 0;
    char *s = c->line;
    for (;;) {
        if (c->n == c->cap_fields) {
            c->cap_fields = c->cap_fields ? c->cap_fields * 2 : 128;
            c->field = xrealloc(c->field, (size_t)c->cap_fields * sizeof *c->field);
        }
        if (*s == '"') {
            char *out = ++s, *start = out;
            while (*s && !(*s == '"' && s[1] != '"')) { if (*s == '"') s++; *out++ = *s++; }
            if (*s) s++;
            char *next = *s ? s + 1 : NULL;
            bool more = *s == ',';
            *out = 0;
            c->field[c->n++] = start;
            if (!more) break;
            s = next;
        } else {
            c->field[c->n++] = s;
            char *comma = strchr(s, ',');
            if (!comma) break;
            *comma = 0;
            s = comma + 1;
        }
    }
    return true;
}

static void csv_open(Csv *c, const char *path) {
    memset(c, 0, sizeof *c);
    c->f = fopen(path, "rb");
    if (!c->f) die("cannot open", path);
    if (!csv_read(c)) { c->n_header = 0; return; }
    c->n_header = c->n;
    c->header = xrealloc(NULL, (size_t)c->n * sizeof *c->header);
    for (i32 k = 0; k < c->n; k++) {
        const char *name = c->field[k];
        if (k == 0 && (unsigned char)name[0] == 0xEF) name += 3;   /* a byte-order mark */
        c->header[k] = xstrdup(name);
    }
}

static void csv_close(Csv *c) {
    /* the tables are read once: let the OS drop their pages (WSL keeps file cache as Windows memory) */
    plat_drop_cache(fileno(c->f));
    fclose(c->f);
    for (i32 k = 0; k < c->n_header; k++) free(c->header[k]);
    free(c->header);
    free(c->field);
    free(c->line);
}

static i32 csv_col(const Csv *c, const char *name) {
    for (i32 k = 0; k < c->n_header; k++)
        if (strcmp(c->header[k], name) == 0) return k;
    return -1;
}

static const char *csv_get(const Csv *c, i32 col) { return col >= 0 && col < c->n ? c->field[col] : ""; }

static f64 number(const char *text) { return *text ? strtod(text, NULL) : NONE; }

static i32 phase_id(const char *name) {
    for (i32 k = 0; k < PHASES; k++)
        if (strcmp(PHASE_NAMES[k], name) == 0) return k;
    return -1;
}

/* ---- loading ---- */

static void load_report(const char *path) {
    Csv c;
    csv_open(&c, path);
    i32 level = csv_col(&c, "level"), phase = csv_col(&c, "phase"), game = csv_col(&c, "game");
    i32 server = csv_col(&c, "server"), rank = csv_col(&c, "rank"), cols[MEASURES];
    if (c.n_header && (level < 0 || phase < 0 || game < 0 || server < 0 || rank < 0)) die("not a report table", path);
    for (i32 k = 0; k < MEASURES; k++) cols[k] = k < CORE - 1 || k == CORE ? csv_col(&c, KEYS[k]) : -1;
    while (csv_read(&c)) {
        if (strcmp(csv_get(&c, level), "game") != 0) continue;
        i32 ph = phase_id(csv_get(&c, phase));
        char *name = (char *)csv_get(&c, game), *space = strrchr(name, ' ');
        if (ph < 0 || !space) continue;
        *space = 0;
        i32 at = find_player(name, space[1], true);   /* first: adding a player may move the array */
        PhaseRow *row = &players[at].p[ph];
        if (!row->has) row->order = phase_rows[ph]++;
        row->has = true;
        row->server = server_id(csv_get(&c, server));
        row->declared = rank_value(csv_get(&c, rank));
        /* experiment (the pros' place on the scale): GORANKS_PRO_AT / GORANKS_TOP_AT, the label Pro / Top pro train at
           instead of 10 / 11 (GORANKS_SKIP_PRO: they do not train at all, see eligible) */
        if (row->declared == 10 || row->declared == 11) {
            const char *to = getenv(row->declared == 10 ? "GORANKS_PRO_AT" : "GORANKS_TOP_AT");
            if (to && *to && !getenv("GORANKS_SKIP_PRO")) row->declared = strtod(to, NULL);
        }
        for (i32 k = 0; k < MEASURES; k++) row->v[k] = cols[k] >= 0 ? number(csv_get(&c, cols[k])) : NONE;
    }
    csv_close(&c);
}

static void load_engine(const char *path) {
    Csv c;
    csv_open(&c, path);
    i32 file = csv_col(&c, "file"), color = csv_col(&c, "color"), qualities = csv_col(&c, "qualities");
    while (csv_read(&c)) {
        f64 sum = 0;
        i32 n = 0;
        for (const char *s = csv_get(&c, qualities); *s;) {
            char *end;
            f64 q = strtod(s, &end);
            if (end == s) break;
            sum += q < -14.0 ? -14.0 : q;
            n++;
            s = *end == ';' ? end + 1 : end;
        }
        if (n) {
            i32 at = find_player(csv_get(&c, file), csv_get(&c, color)[0], true);
            players[at].quality = sum / n;
        }
    }
    csv_close(&c);
}

static void load_levels(const char *path) {
    Csv c;
    csv_open(&c, path);
    i32 file = csv_col(&c, "file"), color = csv_col(&c, "color"), move = csv_col(&c, "move"), level = csv_col(&c, "level");
    /* GORANK_PHASES=length (phase_rule.h): the phase of a move is by its game's length, engine_rank's fifth value */
    i32 length = phases_by_length() ? csv_col(&c, "game_moves") : -1;
    if (phases_by_length() && c.n_header && length < 0) die("GORANK_PHASES=length needs levels made under it (no game_moves column)", path);
    while (csv_read(&c)) {
        i64 mv = strtol(csv_get(&c, move), NULL, 10);
        i32 ph = mv >= 1 && mv <= 60 ? 1 : mv >= 61 && mv <= 150 ? 2 : mv >= 151 ? 3 : -1;
        if (length >= 0 && mv >= 1) ph = 1 + phase_rule(mv, strtol(csv_get(&c, length), NULL, 10));
        if (ph < 0) continue;
        f64 lv = strtod(csv_get(&c, level), NULL);
        i32 at = find_player(csv_get(&c, file), csv_get(&c, color)[0], true);
        Player *p = &players[at];
        p->level_sum[ph] += lv < -14.0 ? -14.0 : lv;
        p->level_n[ph]++;
    }
    csv_close(&c);
}

static void load_extra(const char *path) {   /* after the reports: only players with a game row of that phase */
    Csv c;
    csv_open(&c, path);
    i32 file = csv_col(&c, "file"), color = csv_col(&c, "color"), phase = csv_col(&c, "phase"), cols[MEASURES],
        positions = csv_col(&c, "positions");
    for (i32 k = 0; k < MEASURES; k++) cols[k] = k > CORE ? csv_col(&c, KEYS[k]) : -1;   /* not Game Difficulty */
    while (csv_read(&c)) {
        i32 ph = phase < 0 ? 0 : phase_id(csv_get(&c, phase));
        i32 at = ph < 0 ? -1 : find_player(csv_get(&c, file), csv_get(&c, color)[0], false);
        if (at < 0 || !players[at].p[ph].has) continue;
        if (positions >= 0) players[at].p[ph].positions = number(csv_get(&c, positions));
        for (i32 k = 0; k < MEASURES; k++)
            if (cols[k] >= 0) players[at].p[ph].v[k] = number(csv_get(&c, cols[k]));
    }
    csv_close(&c);
}

/* ---- the model ---- */

typedef struct { f64 *v; i32 n, cap; } List;
typedef struct { i32 rank; f64 value; } Point;
typedef struct { Point pts[RANKS]; i32 n; } Curve;
typedef struct {
    bool present;                    /* false: the measure has no pooled point in this phase */
    Curve pooled, server[MAX_SERVERS];
    i32 server_order[MAX_SERVERS], n_server_order;   /* servers in the order the training games bring them */
} MeasureCurves;

static i32 signs[MEASURES];
static f64 anchors[MEASURES], weights[MEASURES], spreads[MEASURES];
static f64 phase_weights[PHASES][MEASURES];   /* each phase's own separation: its rank is read with these */
static MeasureCurves curves[PHASES][MEASURES];
static i32 *order[PHASES];          /* the phase's players in report order */
static bool *wide;                  /* players whose game has ranks more than MAX_RANK_GAP apart */

static void push(List *l, f64 x) {
    if (l->n == l->cap) {
        l->cap = l->cap ? l->cap * 2 : 64;
        l->v = xrealloc(l->v, (size_t)l->cap * sizeof *l->v);
    }
    l->v[l->n++] = x;
}

static int compare_f64(const void *a, const void *b) {
    f64 x = *(const f64 *)a, y = *(const f64 *)b;
    return (x > y) - (x < y);
}

static f64 median(f64 *v, i32 n) {   /* sorts v */
    qsort(v, (size_t)n, sizeof *v, compare_f64);
    return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

static f64 pstdev(const f64 *v, i32 n) {
    f64 mean = 0, ss = 0;
    for (i32 k = 0; k < n; k++) mean += v[k];
    mean /= n;
    for (i32 k = 0; k < n; k++) ss += (v[k] - mean) * (v[k] - mean);
    return sqrt(ss / n);
}

static void monotone(Curve *c) {   /* points are in rank order: a higher rank never reads worse */
    f64 best = -INFINITY;
    for (i32 k = 0; k < c->n; k++) {
        if (c->pts[k].value > best) best = c->pts[k].value;
        c->pts[k].value = best;
    }
}

/* Cross-validation: the games are dealt into n_folds by file name (both players of a game in the same fold), and
   the fold `holdout` does not train, so its players are graded by a model that never saw them. */
static i32 n_folds;
static _Thread_local i32 holdout = -1;   /* per thread: rank_mm trains several models at once (--multi) */
static i32 *fold_override;   /* a fold per player index (folds by player, not by game); NULL: by file */

static i32 fold_of(const Player *p) {
    if (fold_override) return fold_override[p - players];
    /* a re-analysis of a game (its file "TAG~FILE", e.g. v100~: another visit count) shares the game's fold */
    const char *f = strchr(p->file, '~') ? strchr(p->file, '~') + 1 : p->file;
    return n_folds > 1 ? (i32)((hash_key(f, 0) >> 16) % (u64)n_folds) : 0;
}

/* rank_nn / rank_mm --player-folds PLAYERS.csv (file,color,player: rank_moves' OUT.players.csv): folds by player, the
   server and the name, instead of by game file (2026-12-07: a model that can learn a player's habits must not train
   on their other games when it grades one); a side without a name keeps its file's fold. After the reports and
   --folds. */
static void player_folds(const char *path) {
    if (n_folds < 2) die("--player-folds needs --folds 2 or more", NULL);
    fold_override = xrealloc(NULL, (size_t)n_players * sizeof *fold_override);
    for (i32 k = 0; k < n_players; k++) fold_override[k] = (i32)((hash_key(players[k].file, 0) >> 16) % (u64)n_folds);
    Csv c;
    csv_open(&c, path);
    i32 file = csv_col(&c, "file"), color = csv_col(&c, "color"), name = csv_col(&c, "player"), moved = 0;
    while (csv_read(&c)) {
        i32 at = find_player(csv_get(&c, file), csv_get(&c, color)[0], false);
        if (at < 0 || !*csv_get(&c, name)) continue;
        char key[512];
        const PhaseRow *r = &players[at].p[0];
        snprintf(key, sizeof key, "%s|%s", r->has ? server_names[r->server] : "", csv_get(&c, name));
        fold_override[at] = (i32)((hash_key(key, 0) >> 16) % (u64)n_folds);
        moved++;
    }
    csv_close(&c);
    fprintf(stderr, "player folds: %d of %d sides by player name\n", moved, n_players);
}

/* The highest declared rank that trains: Top pro for the curves (AI is their fixed default); the networks may take
   AI games too (rank_nn --label-top 12: without them a network cannot grade a game above Top pro) */
static i32 label_top = RANK_HI;   /* (declared above train_server) */
static i32 ai_weight = 1;   /* rank_nn --ai-weight W: each AI game trains the network W times an epoch */
static i32 input_keys = MEASURES;   /* rank_nn --inputs N: the network sees only the first N measures */
static bool mono_net;   /* rank_nn --monotone 1: a better game is never graded lower (rank_nn.c) */
static bool loss_shares;   /* rank_nn --loss-shares 1: pl_* / wl_* as shares of the positions, monotone (rank_nn.c) */

static bool eligible(const Player *p, i32 at, i32 ph) {   /* a training game, were its fold not held out */
    const PhaseRow *r = &p->p[ph];
    static i32 skip_pro = -1;   /* GORANKS_SKIP_PRO: Pro and Top pro games are graded, never trained on */
    if (skip_pro < 0) skip_pro = getenv("GORANKS_SKIP_PRO") != NULL;
    if (skip_pro && (r->declared == 10 || r->declared == 11)) return false;
    /* GORANKS_SKIP_RANKS="9,10,11": these declared ranks are graded, never trained on */
    static f64 skip[16];
    static i32 skips = -1;
    if (skips < 0) {
        i32 n = 0;
        for (const char *s = getenv("GORANKS_SKIP_RANKS"); s && *s && n < 16;) {
            char *end;
            f64 v = strtod(s, &end);
            if (end == s) break;
            skip[n++] = v;
            s = *end == ',' ? end + 1 : end;
        }
        skips = n;
    }
    for (i32 k = 0; k < skips; k++)
        if (r->declared == skip[k]) return false;
    /* GORANKS_ONLY_RANKS="9,10": only these declared ranks train (e.g. a Pro-vs-9d classifier) */
    static f64 only[16];
    static i32 onlys = -1;
    if (onlys < 0) {
        i32 n = 0;
        for (const char *s = getenv("GORANKS_ONLY_RANKS"); s && *s && n < 16;) {
            char *end;
            f64 v = strtod(s, &end);
            if (end == s) break;
            only[n++] = v;
            s = *end == ',' ? end + 1 : end;
        }
        onlys = n;
    }
    if (onlys > 0) {
        bool in = false;
        for (i32 k = 0; k < onlys; k++) in |= r->declared == only[k];
        if (!in) return false;
    }
    return r->has && train_server(r->server) && !wide[at] && !isnan(r->declared)
           && r->declared >= RANK_LO && r->declared <= label_top;
}

/* GRMM_TRAIN_UNTAGGED=1: train on the original analyses only (not the TAG~FILE re-analyses), still grading those held out */
static bool trains(const Player *p, i32 at, i32 ph) {
    static i32 untagged = -1;
    if (untagged < 0) untagged = getenv("GRMM_TRAIN_UNTAGGED") != NULL;
    if (untagged && strchr(p->file, '~')) return false;
    return eligible(p, at, ph) && !(holdout >= 0 && fold_of(p) == holdout);
}

/* How far the estimates are from the declared ranks: all players, and by part of the scale. */
#define GROUPS 5
static const char *GROUP_NAMES[GROUPS] = {"all", "15k-1k", "1d-6d", "7d-9d", "Pro / Top pro"};
typedef struct { i64 n, within; f64 abs_sum, sq_sum, sum; } Errors;

static void errors_add(Errors *e, f64 declared, f64 estimate) {
    const i32 groups[2] = {0, declared <= 0 ? 1 : declared <= 6 ? 2 : declared <= 9 ? 3 : 4};
    f64 d = estimate - declared;
    for (i32 k = 0; k < 2; k++) {
        Errors *g = &e[groups[k]];
        g->n++;
        g->within += fabs(d) <= 1.0;
        g->abs_sum += fabs(d);
        g->sq_sum += d * d;
        g->sum += d;
    }
}

static void errors_print(const Errors *e, const char *title) {
    printf("%s\n", title);
    for (i32 k = 0; k < GROUPS; k++)
        if (e[k].n)
            printf("  %-14s %6lld players: mean error %.2f ranks, RMSE %.2f, bias %+.2f, within 1 rank %.0f%%\n",
                   GROUP_NAMES[k], (long long)e[k].n, e[k].abs_sum / (f64)e[k].n, sqrt(e[k].sq_sum / (f64)e[k].n),
                   e[k].sum / (f64)e[k].n, 100.0 * (f64)e[k].within / (f64)e[k].n);
}

static f64 value_of(const Player *p, i32 ph, i32 key) {
    if (key == CORE - 1)   /* move quality: the whole game's, or the phase's from the levels (at least 5 moves) */
        return ph == 0 ? p->quality : p->level_n[ph] >= 5 ? p->level_sum[ph] / p->level_n[ph] : NONE;
    return p->p[ph].v[key];
}

/* The curves of one measure in one phase; with `weigh`, also its sign (when from the data), weight and spread. */
static void build_measure(i32 ph, i32 key, bool weigh) {
    static List pooled[RANKS], per[MAX_SERVERS][RANKS];
    MeasureCurves *mc = &curves[ph][key];
    memset(mc, 0, sizeof *mc);
    for (i32 r = 0; r < RANKS; r++) {
        pooled[r].n = 0;
        for (i32 s = 0; s < MAX_SERVERS; s++) per[s][r].n = 0;
    }
    bool seen[MAX_SERVERS] = {false};
    for (i32 k = 0; k < phase_rows[ph]; k++) {
        const Player *p = &players[order[ph][k]];
        f64 x = value_of(p, ph, key);
        if (!trains(p, order[ph][k], ph) || isnan(x)) continue;
        i32 r = (i32)p->p[ph].declared - RANK_LO, s = p->p[ph].server;
        if (r >= RANKS) continue;   /* AI games (--label-top 12) train the networks only; the curves end at Top pro */
        push(&pooled[r], x);
        push(&per[s][r], x);
        if (!seen[s]) { seen[s] = true; mc->server_order[mc->n_server_order++] = s; }
    }
    if (weigh && signs[key] == 0) {   /* the trend of the medians from the weakest to the strongest ranks */
        f64 meds[RANKS];
        i32 n = 0;
        for (i32 r = 0; r < RANKS; r++)
            if (pooled[r].n >= MIN_GAMES) meds[n++] = median(pooled[r].v, pooled[r].n);
        i32 third = n / 3 > 1 ? n / 3 : 1;
        f64 lo = 0, hi = 0;
        for (i32 k = 0; k < third && k < n; k++) { lo += meds[k]; hi += meds[n - third + k]; }
        signs[key] = n && hi > lo ? 1 : -1;
    }
    f64 sign = signs[key], pooled_pt[RANKS], sds[RANKS];
    i32 n_sds = 0, first = -1, last = -1;
    for (i32 r = 0; r < RANKS; r++) {
        pooled_pt[r] = NONE;
        for (i32 k = 0; k < pooled[r].n; k++) pooled[r].v[k] *= sign;
        if (pooled[r].n < MIN_GAMES) continue;
        sds[n_sds++] = pstdev(pooled[r].v, pooled[r].n);
        pooled_pt[r] = median(pooled[r].v, pooled[r].n);
        mc->pooled.pts[mc->pooled.n++] = (Point){r + RANK_LO, pooled_pt[r]};
        if (first < 0) first = r;
        last = r;
    }
    if (first < 0) {   /* no rank with enough games: no curve */
        if (weigh) { weights[key] = 0; spreads[key] = 1.0; }
        return;
    }
    mc->present = true;
    monotone(&mc->pooled);
    for (i32 n = 0; n < mc->n_server_order; n++) {
        i32 s = mc->server_order[n];
        Curve *c = &mc->server[s];
        for (i32 r = 0; r < RANKS; r++) {
            if (!per[s][r].n) continue;
            for (i32 k = 0; k < per[s][r].n; k++) per[s][r].v[k] *= sign;
            f64 pt = per[s][r].n >= MIN_GAMES ? median(per[s][r].v, per[s][r].n) : pooled_pt[r];
            if (!isnan(pt)) c->pts[c->n++] = (Point){r + RANK_LO, pt};
        }
        monotone(c);
    }
    {   /* reliability: how many within-rank spreads one rank's step is (for the whole game, and per phase) */
        f64 slope = (pooled_pt[last] - pooled_pt[first]) / (last - first > 1 ? last - first : 1);
        f64 sd = n_sds ? median(sds, n_sds) : 1.0;
        phase_weights[ph][key] = sd > 0 ? (slope / sd) * (slope / sd) : 0.0;
        if (weigh) { spreads[key] = sd; weights[key] = phase_weights[ph][key]; }
    }
}

static i32 n_measures;   /* CORE, or all of them with --extra */

static void build(bool extra) {
    n_measures = extra ? MEASURES : CORE;
    for (i32 ph = 0; ph < PHASES; ph++) {
        free(order[ph]);   /* build() runs once per fold in a cross-validation */
        order[ph] = xrealloc(NULL, (size_t)(phase_rows[ph] + 1) * sizeof **order);
        for (i32 k = 0; k < n_players; k++)
            if (players[k].p[ph].has) order[ph][players[k].p[ph].order] = k;
    }
    free(wide);
    wide = xrealloc(NULL, (size_t)n_players + 1);
    for (i32 k = 0; k < n_players; k++) {   /* from the whole-game rows, as rank_gap.wide_gap_files */
        const Player *p = &players[k];
        i32 other = p->p[0].has ? find_player(p->file, p->color == 'B' ? 'W' : 'B', false) : -1;
        wide[k] = false;
        if (other >= 0 && players[other].p[0].has && !isnan(p->p[0].declared) && !isnan(players[other].p[0].declared))
            wide[k] = fabs(p->p[0].declared - players[other].p[0].declared) > MAX_RANK_GAP;
    }
    for (i32 k = 0; k < n_players; k++)   /* a file is wide for both players, in every phase */
        if (!wide[k]) {
            i32 other = find_player(players[k].file, players[k].color == 'B' ? 'W' : 'B', false);
            if (other >= 0 && wide[other]) wide[k] = true;
        }
    for (i32 key = 0; key < MEASURES; key++) {
        signs[key] = SIGNS[key];
        anchors[key] = ANCHORS[key];
    }
    for (i32 key = 0; key < n_measures; key++) build_measure(0, key, true);
    for (i32 ph = 1; ph < PHASES; ph++)   /* display only: the same medians per phase, with the whole game's signs */
        for (i32 key = 0; key < MEASURES; key++) {
            bool wanted = key <= CORE || extra;   /* the core measures and Game Difficulty; the rest with --extra */
            if (signs[key] == 0) signs[key] = 1;
            if (wanted) build_measure(ph, key, false);
        }
}

/* ---- output ---- */

static void put_number(FILE *f, f64 x) {   /* the shortest text that reads back as x, as Python writes floats */
    if (x == floor(x) && fabs(x) < 1e16) { fprintf(f, "%.1f", x); return; }
    char text[40];
    for (i32 digits = 1; digits <= 17; digits++) {
        snprintf(text, sizeof text, "%.*g", digits, x);
        if (strtod(text, NULL) == x) break;
    }
    fputs(text, f);
}

static void put_string(FILE *f, const char *s) {   /* JSON, non-ASCII as \uXXXX (the labels' en dash) */
    fputc('"', f);
    for (const unsigned char *c = (const unsigned char *)s; *c; c++) {
        if (*c == '"' || *c == '\\') fprintf(f, "\\%c", *c);
        else if (*c >= 0xE0 && c[1] && c[2]) { fprintf(f, "\\u%04x", ((*c & 0x0F) << 12) | ((c[1] & 0x3F) << 6) | (c[2] & 0x3F)); c += 2; }
        else if (*c >= 0xC0 && c[1]) { fprintf(f, "\\u%04x", ((*c & 0x1F) << 6) | (c[1] & 0x3F)); c += 1; }
        else fputc(*c, f);
    }
    fputc('"', f);
}

static void indent(FILE *f, i32 depth) {
    fputc('\n', f);
    for (i32 k = 0; k < depth; k++) fputc(' ', f);
}

static void put_curve(FILE *f, const Curve *c, i32 depth) {
    if (!c->n) { fputs("[]", f); return; }
    fputc('[', f);
    for (i32 k = 0; k < c->n; k++) {
        indent(f, depth + 1); fputc('[', f);
        indent(f, depth + 2); fprintf(f, "%d,", c->pts[k].rank);
        indent(f, depth + 2); put_number(f, c->pts[k].value);
        indent(f, depth + 1); fputs(k + 1 < c->n ? "]," : "]", f);
    }
    indent(f, depth); fputc(']', f);
}

static void put_measure_curves(FILE *f, const MeasureCurves *mc, i32 depth) {
    fputc('{', f);
    indent(f, depth + 1); fputs("\"pooled\": ", f); put_curve(f, &mc->pooled, depth + 1);
    for (i32 n = 0; n < mc->n_server_order; n++) {
        fputc(',', f);
        indent(f, depth + 1); put_string(f, server_names[mc->server_order[n]]); fputs(": ", f);
        put_curve(f, &mc->server[mc->server_order[n]], depth + 1);
    }
    indent(f, depth); fputc('}', f);
}

static void put_phase(FILE *f, i32 ph, i32 depth) {
    bool any = false;
    fputc('{', f);
    for (i32 key = 0; key < MEASURES; key++) {
        if (!curves[ph][key].present) continue;
        if (any) fputc(',', f);
        any = true;
        indent(f, depth + 1); put_string(f, KEYS[key]); fputs(": ", f);
        put_measure_curves(f, &curves[ph][key], depth + 1);
    }
    if (any) indent(f, depth);
    fputc('}', f);
}

static i32 trained_games(void) {   /* files with a training player: counted at B, or at W when B does not train */
    i32 n = 0;
    for (i32 k = 0; k < n_players; k++) {
        if (!trains(&players[k], k, 0)) continue;
        i32 other = players[k].color == 'B' ? -1 : find_player(players[k].file, 'B', false);
        if (other < 0 || !trains(&players[other], other, 0)) n++;
    }
    return n;
}

static void write_model(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    char created[32];
    time_t now = time(NULL);
    strftime(created, sizeof created, "%Y-%m-%d %H:%M", localtime(&now));
    fputs("{\n \"kind\": \"goranks_rank_graph\",\n \"version\": 3,\n \"phase_curves\": {", f);
    for (i32 ph = 1; ph < PHASES; ph++) {
        indent(f, 2); put_string(f, PHASE_NAMES[ph]); fputs(": ", f);
        put_phase(f, ph, 2);
        if (ph + 1 < PHASES) fputc(',', f);
    }
    fprintf(f, "\n },\n \"created\": \"%s\",\n \"trained_on_games\": %d,\n \"ai_level\": ", created, trained_games());
    put_number(f, AI_LEVEL);
    fputs(",\n \"measures\": [", f);
    for (i32 key = 0; key < n_measures; key++) {
        indent(f, 2); fputc('{', f);
        indent(f, 3); fputs("\"key\": ", f); put_string(f, KEYS[key]); fputc(',', f);
        indent(f, 3); fputs("\"label\": ", f); put_string(f, LABELS[key]); fputc(',', f);
        indent(f, 3); fprintf(f, "\"sign\": %d,", signs[key]);
        indent(f, 3); fputs("\"anchor\": ", f); put_number(f, signs[key] * anchors[key]); fputc(',', f);
        indent(f, 3); fputs("\"weight\": ", f); put_number(f, weights[key]); fputc(',', f);
        indent(f, 3); fputs("\"spread\": ", f); put_number(f, spreads[key]); fputc(',', f);
        indent(f, 3); fprintf(f, "\"grade\": %s", key < CORE ? "true" : "false");
        indent(f, 2); fputs(key + 1 < n_measures ? "}," : "}", f);
    }
    /* Each phase's own measure weights (grade_phases reads a phase with them): stored so that a saved model grades
       phases exactly as it did when it was built (src/rank_grade.c). */
    fputs("\n ],\n \"phase_weights\": {", f);
    for (i32 ph = 1; ph < PHASES; ph++) {
        indent(f, 2); put_string(f, PHASE_NAMES[ph]); fputs(": {", f);
        for (i32 key = 0; key < n_measures; key++) {
            put_string(f, KEYS[key]); fputs(": ", f); put_number(f, phase_weights[ph][key]);
            if (key + 1 < n_measures) fputs(", ", f);
        }
        fputs(ph + 1 < PHASES ? "}," : "}", f);
    }
    fputs("\n },\n \"curves\": {", f);
    for (i32 key = 0; key < n_measures; key++) {
        indent(f, 2); put_string(f, KEYS[key]); fputs(": ", f);
        put_measure_curves(f, &curves[0][key], 2);
        if (key + 1 < n_measures) fputc(',', f);
    }
    fputs("\n }\n}", f);
    fclose(f);
}

/* ---- grading ---- */

/* The rank at which the curve reaches x (larger = better). Above the strongest rank: linear up to the AI anchor at
   AI_LEVEL; below the weakest: extended along the first step. */
static f64 read_curve(const Curve *c, f64 x, f64 anchor) {
    const Point *p = c->pts;
    i32 n = c->n;
    if (x >= p[n - 1].value) {
        if (anchor <= p[n - 1].value) return p[n - 1].rank;
        f64 up = p[n - 1].rank + (AI_LEVEL - p[n - 1].rank) * (x - p[n - 1].value) / (anchor - p[n - 1].value);
        return up < AI_LEVEL ? up : AI_LEVEL;
    }
    if (x <= p[0].value) {
        f64 step = n > 1 ? (p[1].value - p[0].value) / (p[1].rank - p[0].rank > 1 ? p[1].rank - p[0].rank : 1) : 0;
        return p[0].rank - (step > 0 ? (p[0].value - x) / step : 0.0);
    }
    for (i32 k = 0; k + 1 < n; k++)
        if (p[k].value <= x && x <= p[k + 1].value)
            return p[k + 1].value == p[k].value ? p[k + 1].rank
                   : p[k].rank + (x - p[k].value) / (p[k + 1].value - p[k].value) * (p[k + 1].rank - p[k].rank);
    return p[n - 1].rank;
}

static i32 fallback_server(void) {   /* tournament games: the Fox curves when there are any, else KGS */
    i32 fallback = -1;
    for (i32 s = 0; s < n_servers; s++)
        if (strcmp(server_names[s], "fox") == 0 && curves[0][0].server[s].n) fallback = s;
    if (fallback < 0)
        for (i32 s = 0; s < n_servers; s++)
            if (strcmp(server_names[s], "kgs") == 0) fallback = s;
    return fallback;
}

/* One player on the curves: each measure's own estimate, their weighted mean and spread. False: nothing to grade. */
static bool grade_player(const Player *p, i32 ph, i32 fallback, f64 *est, f64 *mean_out, f64 *sd_out) {
    if (!p->p[ph].has) return false;
    const f64 *w = ph ? phase_weights[ph] : weights;   /* a phase: the measures that separate ranks in that phase */
    i32 server = curve_server(p->p[ph].server) ? p->p[ph].server : fallback;
    f64 total = 0, mean = 0, var = 0;
    for (i32 key = 0; key < n_measures; key++) {
        f64 x = value_of(p, ph, key);
        const MeasureCurves *mc = &curves[ph][key];
        const Curve *c = server >= 0 && mc->server[server].n ? &mc->server[server] : &mc->pooled;
        est[key] = NONE;
        if (isnan(x) || !c->n) continue;
        est[key] = read_curve(c, signs[key] * x, signs[key] * anchors[key]);
        if (est[key] < -20.0) est[key] = -20.0;
        if (key < CORE && w[key] > 0) { total += w[key]; mean += w[key] * est[key]; }
    }
    if (total <= 0) return false;
    mean /= total;
    for (i32 key = 0; key < CORE; key++)
        if (!isnan(est[key]) && w[key] > 0) var += w[key] * (est[key] - mean) * (est[key] - mean);
    *mean_out = mean;
    *sd_out = sqrt(var / total);
    return true;
}

static void grade(const char *path, const char *detail_path) {
    FILE *f = fopen(path, "wb"), *d = detail_path ? fopen(detail_path, "wb") : NULL;
    if (!f) die("cannot write", path);
    if (detail_path && !d) die("cannot write", detail_path);
    fputs("file,color,declared,performance,performance_sd,profile_rank,disagreement\r\n", f);
    if (d) {
        fputs("file,color", d);
        for (i32 key = 0; key < n_measures; key++) fprintf(d, ",%s", KEYS[key]);
        fputs(",move_quality_raw\r\n", d);
    }
    i32 fallback = fallback_server(), graded = 0;
    for (i32 k = 0; k < phase_rows[0]; k++) {
        const Player *p = &players[order[0][k]];
        f64 est[MEASURES], mean, sd;
        if (!grade_player(p, 0, fallback, est, &mean, &sd)) continue;
        fprintf(f, "%s,%c,", p->file, p->color);
        if (!isnan(p->p[0].declared)) fprintf(f, "%d", (i32)p->p[0].declared);
        fprintf(f, ",%.2f,%.2f,,\r\n", mean, sd > 0.3 ? sd : 0.3);
        graded++;
        if (!d) continue;
        fprintf(d, "%s,%c", p->file, p->color);
        for (i32 key = 0; key < n_measures; key++) {
            if (isnan(est[key])) fputc(',', d); else fprintf(d, ",%.2f", est[key]);
        }
        if (isnan(p->quality)) fputs(",\r\n", d); else fprintf(d, ",%.2f\r\n", p->quality);
    }
    fclose(f);
    if (d) fclose(d);
    printf("graded %d players -> %s\n", graded, path);
}

/* One line for the progress log: training games, players per rank (fewest - most), the grade weights in percent. */
static void summary(void) {
    i32 count[64] = {0}, lo = 0, hi = 0;
    f64 total = 0;
    for (i32 k = 0; k < phase_rows[0]; k++) {
        f64 d = players[order[0][k]].p[0].declared;
        if (!isnan(d) && d >= -40 && d < 24) count[(i32)d + 40]++;
    }
    for (i32 k = 0; k < 64; k++)
        if (count[k]) { if (!lo || count[k] < lo) lo = count[k]; if (count[k] > hi) hi = count[k]; }
    for (i32 key = 0; key < CORE; key++) total += weights[key];
    printf("summary: %d games; players per rank %d-%d; weights:", trained_games(), lo, hi);
    for (i32 key = 0; key < CORE; key++) printf("%s %s %.0f%%", key ? "," : "", LABELS[key], total > 0 ? 100 * weights[key] / total : 0.0);
    putchar('\n');
}

/* The level played in each part of the game (Overall, Opening, Middle and Endgame ratings): the
   phase's measures read off that phase's own curves, combined with the whole game's weights. One row per player
   and phase (file, color, phase, rank_v3), the shape of the viewer's measure tables. */
#define PHASE_SHARE 0.3

static void grade_phases(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write", path);
    i32 fallback = fallback_server(), graded = 0;
    fputs("file,color,phase,rank_v3\r\n", f);
    for (i32 ph = 0; ph < PHASES; ph++)
        for (i32 k = 0; k < phase_rows[ph]; k++) {
            const Player *p = &players[order[ph][k]];
            f64 est[MEASURES], mean, sd, whole, whole_sd;
            if (!grade_player(p, ph, fallback, est, &mean, &sd)) continue;
            /* About 30 moves are too few to rank a phase on its own: the phase's reading moves the player's
               whole-game rank by PHASE_SHARE of the difference (the most accurate
               share on the Fox games was 0.2-0.3 for the opening and lower for the middle and endgame). */
            if (ph && grade_player(p, 0, fallback, est, &whole, &whole_sd)) mean = whole + PHASE_SHARE * (mean - whole);
            fprintf(f, "%s,%c,%s,%.2f\r\n", p->file, p->color, PHASE_NAMES[ph], mean);
            graded++;
        }
    fclose(f);
    printf("graded %d player phases -> %s\n", graded, path);
}

/* The curves' error on games they were not built from: each fold graded by curves built without it. With
   rank_train --oof OOF.csv, each held-out side's grade too (file,color,declared,rank). */
static FILE *cv_oof;
static void cross_validate(bool extra, Errors *errors) {
    for (holdout = 0; holdout < n_folds; holdout++) {
        build(extra);
        i32 fallback = fallback_server();
        for (i32 k = 0; k < phase_rows[0]; k++) {
            i32 at = order[0][k];
            const Player *p = &players[at];
            f64 est[MEASURES], mean, sd;
            if (eligible(p, at, 0) && fold_of(p) == holdout && grade_player(p, 0, fallback, est, &mean, &sd)) {
                errors_add(errors, p->p[0].declared, mean);
                if (cv_oof) fprintf(cv_oof, "%s,%c,%.0f,%.3f\n", p->file, p->color, p->p[0].declared, mean);
            }
        }
    }
    holdout = -1;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fputs("usage: rank_train OUT.json --report REP.csv... --engine ER.csv... [--extra VOL.csv...]\n"
              "                  [--levels LV.csv...] [--grade PERF.csv] [--detail DETAIL.csv]\n"
              "                  [--train-servers fox,kgs] [--folds 5] [--oof OOF.csv]\n", stderr);
        return 2;
    }
    const char *grade_path = NULL, *detail_path = NULL, *phases_path = NULL;
    bool extra = false;
    /* reports first (the other tables attach to their players), then the rest in the order given */
    for (i32 pass = 0; pass < 2; pass++) {
        const char *kind = "";
        for (i32 k = 2; k < argc; k++) {
            if (strncmp(argv[k], "--", 2) == 0) { kind = argv[k]; continue; }
            bool report = strcmp(kind, "--report") == 0;
            if (report != (pass == 0)) continue;
            if (report) load_report(argv[k]);
            else if (strcmp(kind, "--engine") == 0) load_engine(argv[k]);
            else if (strcmp(kind, "--levels") == 0) load_levels(argv[k]);
            else if (strcmp(kind, "--extra") == 0) { load_extra(argv[k]); extra = true; }
            else if (strcmp(kind, "--grade") == 0) grade_path = argv[k];
            else if (strcmp(kind, "--detail") == 0) detail_path = argv[k];
            else if (strcmp(kind, "--grade-phases") == 0) phases_path = argv[k];
            else if (strcmp(kind, "--train-servers") == 0) train_only = argv[k];
            else if (strcmp(kind, "--folds") == 0) n_folds = (i32)strtol(argv[k], NULL, 10);
            else if (strcmp(kind, "--oof") == 0) {
                if (!(cv_oof = fopen(argv[k], "wb"))) die("cannot write", argv[k]);
                fputs("file,color,declared,rank\n", cv_oof);
            }
            else die("unknown option", kind);
        }
    }
    if (!phase_rows[0]) die("no game rows in the reports", NULL);
    if (cv_oof && n_folds < 2) die("--oof needs the folds (--folds 2 or more)", NULL);
    if (n_folds > 1) {
        Errors errors[GROUPS] = {0};
        char title[96];
        cross_validate(extra, errors);
        snprintf(title, sizeof title, "V3 rank curves, %d-fold cross-validation by game:", n_folds);
        errors_print(errors, title);
        if (cv_oof && fclose(cv_oof) != 0) die("cannot write the held-out grades", NULL);
    }
    build(extra);
    write_model(argv[1]);
    printf("rank graph -> %s: %d training games; weights", argv[1], trained_games());
    for (i32 key = 0; key < n_measures; key++) printf("%s %s %.2f", key ? "," : "", LABELS[key], weights[key]);
    putchar('\n');
    summary();
    if (grade_path) grade(grade_path, detail_path);
    if (phases_path) grade_phases(phases_path);
    return 0;
}
