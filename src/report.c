/* report: the layered report (rank band -> rank -> game, each overall / opening / middle / end) from the per-move
 * tables, in C. The same rows as the earlier Python version's CSV (archived), byte for byte; no HTML.
 *
 *   report OUT.csv MOVES.csv...
 *
 * MOVES.csv: ai_scores' per-move tables, one or many (one per batch), read as a stream in the order given: memory
 * holds only the totals, never the moves. Thresholds: GORANK_ERROR (an error: the move lost that many points,
 * default 2) and GORANK_DIFFICULTY (a Tough Spot is "found" below it, default GORANK_ERROR).
 *
 * Left out entirely: a game with a player outside 15k-9d (except the Fox professional games: Pro / Top pro / AI) and
 * moves of games that are not fully analysed. A game whose players are more than 2 ranks apart keeps its own rows
 * but stays out of every band and rank total.
 * Build: cc -O2 -std=c17 -o report report.c -lm
 */
#include "platform.h"   /* the OS-specific calls (first: it sets the feature macros) */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int32_t i32;
typedef int64_t i64;
typedef uint64_t u64;
typedef double f64;

#define AREAS 9
#define PHASES 4
#define BANDS 10
#define MAX_RANK_GAP 2
#define BEST_LOSS 0.1    /* Best Move %: a move losing at most this many points counts as a best move */
#define MIN_RANK (-14)   /* 15k */

static const char *AREA_NAMES[AREAS] = {"corner-tl", "corner-tr", "corner-bl", "corner-br", "side-top", "side-bottom",
                                        "side-left", "side-right", "center"};
static const char *PHASE_NAMES[PHASES] = {"overall", "opening", "middle", "end"};
/* Pro = Pro and Top pro; AI its own band (the Pro band does not include AI) */
static const char *BAND_NAMES[BANDS] = {"K1", "K2", "K3", "K4", "K5", "D1-3", "D4-6", "D7-9", "Pro", "AI"};
static const char *ERA_NAMES[] = {"", "all", "pre", "early", "cur"};
static const char *SERVER_NAMES[] = {"all", "kgs", "pro", "ext", "fox", "ogs", "cgos"};
static const char *COLOR_NAMES[] = {"all", "B", "W"};
enum { ERA_NONE, ERA_ALL, ERA_PRE, ERA_EARLY, ERA_CUR };
enum { SERVER_ALL, SERVER_KGS, SERVER_PRO, SERVER_EXT, SERVER_FOX, SERVER_OGS, SERVER_CGOS };   /* cgos: AI games */
enum { LEVEL_BAND, LEVEL_RANK, LEVEL_GAME };
static const char *LEVEL_NAMES[] = {"band", "rank", "game"};

static f64 error_points = 2.0, difficulty_points = 2.0, difficulty_wr = 0.025;   /* wr: GORANK_DIFFICULTY_WR */

static void die(const char *what, const char *detail) {
    fprintf(stderr, "report: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    exit(1);
}

static void *xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) die("out of memory", NULL);
    return p;
}

static void *xcalloc(size_t n, size_t size) {
    void *p = calloc(n ? n : 1, size);
    if (!p) die("out of memory", NULL);
    return p;
}

/* ---- a set of small integers that keeps the order they were added in ---- */

typedef struct { i32 *items, n, cap, *slot, n_slot; } IntSet;

static i32 set_add(IntSet *s, i32 x, bool *added) {   /* the position of x */
    *added = false;
    if (!s->slot) {
        for (i32 k = 0; k < s->n; k++)
            if (s->items[k] == x) return k;
    } else {
        u64 at = ((u64)(uint32_t)x * 0x9E3779B97F4A7C15ULL) >> 32 & (u64)(s->n_slot - 1);
        while (s->slot[at] >= 0) {
            if (s->items[s->slot[at]] == x) return s->slot[at];
            at = (at + 1) & (u64)(s->n_slot - 1);
        }
    }
    if (s->n == s->cap) {
        s->cap = s->cap ? s->cap * 2 : 1;
        s->items = xrealloc(s->items, (size_t)s->cap * sizeof *s->items);
    }
    s->items[s->n++] = x;
    *added = true;
    if (s->n > 16 && s->n * 2 > s->n_slot) {   /* past a handful: a hash index */
        s->n_slot = s->n_slot ? s->n_slot * 2 : 64;
        s->slot = xrealloc(s->slot, (size_t)s->n_slot * sizeof *s->slot);
        for (i32 k = 0; k < s->n_slot; k++) s->slot[k] = -1;
        for (i32 k = 0; k < s->n; k++) {
            u64 at = ((u64)(uint32_t)s->items[k] * 0x9E3779B97F4A7C15ULL) >> 32 & (u64)(s->n_slot - 1);
            while (s->slot[at] >= 0) at = (at + 1) & (u64)(s->n_slot - 1);
            s->slot[at] = k;
        }
    } else if (s->slot) {
        u64 at = ((u64)(uint32_t)x * 0x9E3779B97F4A7C15ULL) >> 32 & (u64)(s->n_slot - 1);
        while (s->slot[at] >= 0) at = (at + 1) & (u64)(s->n_slot - 1);
        s->slot[at] = s->n - 1;
    }
    return s->n - 1;
}

/* ---- the totals of one cell of the report ---- */

typedef struct { f64 value; i64 count; } RankCount;
typedef struct { i32 move; bool ai; } AiMove;

typedef struct {
    i64 n, top1, crit, crit_top1, assisted, match, hawk_n;
    i64 pos_n, same_area, dir_err, loc_err, resolved, low_value;
    i64 area_played[AREAS], area_best[AREAS], area_same[AREAS];
    i64 f_faced, f_err, f_tenuki, f_made, f_induced, shape_n, same_shape, bad_shape;
    i64 ev, hard, hard_found, errors, perr_n;
    f64 acc_sum, loss, llr, perr_sum, perr_comp, hard_9d, coverage;
    IntSet games, files, tough;     /* player-games, their files, player-games with a Tough Spot */
    i32 *tough_n, *tough_found, cap_tough;
    RankCount *drank;               /* difficulty rank -> moves */
    i32 n_drank;
    AiMove *ai_moves;               /* counted moves of the one player-game; dropped at the second */
    i32 n_ai, cap_ai;
    i64 seq;                        /* creation order: rows that sort equal keep it */
} Cell;

static i64 next_seq;

static Cell *new_cell(void) {
    Cell *c = xcalloc(1, sizeof *c);
    c->coverage = 1.0;
    c->seq = next_seq++;
    return c;
}

/* ---- the per-move row, by column ---- */

typedef struct {
    const char *file, *color, *declared, *date, *move, *phase, *engine_rank, *accuracy, *area, *area_best, *same_area,
        *direction_error, *local_error, *resolved_play, *low_value_area, *forced_faced, *forced_error,
        *forced_tenuki_error, *forcing_made, *forcing_induced_error, *same_shape, *bad_shape, *match, *loss,
        *p_assisted, *critical, *llr, *counted, *coverage, *complete, *p_err_9d, *difficulty_rank, *wr_loss;
} Row;

static i32 area_id(const char *name) {
    for (i32 k = 0; k < AREAS; k++)
        if (strcmp(AREA_NAMES[k], name) == 0) return k;
    return -1;
}

static bool is(const char *text, const char *value) { return strcmp(text, value) == 0; }

static void cell_add(Cell *c, const Row *r, i32 game, i32 file) {
    bool added;
    c->n++;
    set_add(&c->games, game, &added);
    if (added) set_add(&c->files, file, &added);
    if (c->games.n > 1 && c->ai_moves) { free(c->ai_moves); c->ai_moves = NULL; c->n_ai = c->cap_ai = 0; }
    bool top = is(r->engine_rank, "0");
    /* Best Move %: KataGo's first choice or a move as good (losing <= BEST_LOSS points: equal
       moves count, else an AI matching another engine scores 66 %). Key Moment Top Move % stays the first choice. */
    c->top1 += top || (*r->loss && strtod(r->loss, NULL) <= BEST_LOSS);
    if (*r->same_area) {
        i32 played = area_id(r->area), best = area_id(r->area_best);
        c->pos_n++;
        c->same_area += is(r->same_area, "1");
        c->dir_err += is(r->direction_error, "1");
        c->loc_err += is(r->local_error, "1");
        c->resolved += is(r->resolved_play, "1");
        c->low_value += is(r->low_value_area, "1");
        if (played >= 0) c->area_played[played]++;
        if (best >= 0) { c->area_best[best]++; c->area_same[best] += is(r->same_area, "1"); }
    }
    if (*r->same_shape) {
        c->shape_n++;
        c->same_shape += is(r->same_shape, "1");
        c->bad_shape += is(r->bad_shape, "1");
    }
    if (*r->forced_faced) {
        c->f_faced += is(r->forced_faced, "1");
        c->f_err += is(r->forced_error, "1");
        c->f_tenuki += is(r->forced_tenuki_error, "1");
        c->f_made += is(r->forcing_made, "1");
        c->f_induced += is(r->forcing_induced_error, "1");
    }
    if (*r->accuracy) {
        c->hawk_n++;
        c->acc_sum += strtod(r->accuracy, NULL);
        c->match += is(r->match, "1");
    }
    f64 loss = *r->loss ? strtod(r->loss, NULL) : 0;
    if (*r->loss) {
        c->loss += loss < 0.0 ? 0.0 : loss > 30.0 ? 30.0 : loss;
        c->errors += loss >= error_points;
    }
    if (is(r->counted, "1")) {   /* AI-use evidence only from counted moves */
        c->llr += strtod(r->llr, NULL);
        c->ev++;
        bool ai = (*r->p_assisted ? strtod(r->p_assisted, NULL) : 0.0) > 0.5;
        c->assisted += ai;
        if (c->games.n == 1) {
            if (c->n_ai == c->cap_ai) {
                c->cap_ai = c->cap_ai ? c->cap_ai * 2 : 64;
                c->ai_moves = xrealloc(c->ai_moves, (size_t)c->cap_ai * sizeof *c->ai_moves);
            }
            c->ai_moves[c->n_ai++] = (AiMove){(i32)strtol(r->move, NULL, 10), ai};
        }
    }
    f64 coverage = *r->coverage ? strtod(r->coverage, NULL) : 1.0;   /* not given: complete */
    if (coverage < c->coverage) c->coverage = coverage;
    if (*r->p_err_9d) {
        f64 pe = strtod(r->p_err_9d, NULL), t = c->perr_sum + pe;   /* the sum is compensated (Neumaier) */
        c->perr_n++;
        c->perr_comp += fabs(c->perr_sum) >= fabs(pe) ? (c->perr_sum - t) + pe : (pe - t) + c->perr_sum;
        c->perr_sum = t;
        if (pe >= 0.5) {   /* a Tough Spot: a 9d errs here at least half the time */
            /* found: the played move lost less than a 9d's error: in win rate when the table has it (wr_loss, difficulty
               in win rate), else in points */
            bool found = *r->wr_loss ? strtod(r->wr_loss, NULL) < difficulty_wr : *r->loss && loss < difficulty_points;
            c->hard++;
            c->hard_found += found;
            i32 at = set_add(&c->tough, game, &added);
            if (c->tough.n > c->cap_tough) {
                i32 was = c->cap_tough;
                c->cap_tough = c->cap_tough ? c->cap_tough * 2 : 1;
                c->tough_n = xrealloc(c->tough_n, (size_t)c->cap_tough * sizeof *c->tough_n);
                c->tough_found = xrealloc(c->tough_found, (size_t)c->cap_tough * sizeof *c->tough_found);
                for (i32 k = was; k < c->cap_tough; k++) c->tough_n[k] = c->tough_found[k] = 0;
            }
            c->tough_n[at]++;
            c->tough_found[at] += found;
            c->hard_9d += 1.0 - pe;
        }
    }
    if (*r->difficulty_rank) {
        f64 value = strtod(r->difficulty_rank, NULL);
        i32 k = 0;
        while (k < c->n_drank && c->drank[k].value != value) k++;
        if (k == c->n_drank) {
            c->drank = xrealloc(c->drank, (size_t)(c->n_drank + 1) * sizeof *c->drank);
            c->drank[c->n_drank++] = (RankCount){value, 0};
        }
        c->drank[k].count++;
    }
    if (is(r->critical, "1")) {
        c->crit++;
        c->crit_top1 += top;
    }
}

/* ---- ranks ---- */

/* 1k = 0, 1d = 1, 1p / 2p / 3p (or Pro / Top pro / AI) = 10 / 11 / 12; false when unreadable. Fox writes 级 and 段. */
static bool rank_value(const char *text, i32 *value) {
    char t[96];
    size_t n = 0;
    for (const unsigned char *c = (const unsigned char *)text; *c && n + 1 < sizeof t;) {
        if (c[0] == 0xE7 && c[1] == 0xBA && c[2] == 0xA7) { t[n++] = 'k'; c += 3; }        /* 级 */
        else if (c[0] == 0xE6 && c[1] == 0xAE && c[2] == 0xB5) { t[n++] = 'd'; c += 3; }   /* 段 */
        else { t[n++] = (char)(*c >= 'A' && *c <= 'Z' ? *c + 32 : *c); c++; }
    }
    size_t from = 0;
    while (from < n && t[from] == ' ') from++;
    while (n > from && t[n - 1] == ' ') n--;
    t[n] = 0;
    const char *s = t + from;
    n -= from;
    if (is(s, "pro")) { *value = 10; return true; }
    if (is(s, "top pro")) { *value = 11; return true; }
    if (is(s, "ai")) { *value = 12; return true; }
    i64 num = 0;
    size_t digits = 0;
    for (size_t k = 0; k < n; k++)
        if (s[k] >= '0' && s[k] <= '9') { if (num < 100000) num = num * 10 + (s[k] - '0'); digits++; }
    size_t at = digits;
    while (at < n && s[at] == ' ') at++;
    char unit = at < n ? s[at] : 0;
    if (!digits || (unit != 'k' && unit != 'd' && unit != 'p')) return false;
    *value = unit == 'k' ? (i32)(1 - num) : unit == 'd' ? (i32)num : 9 + (i32)(num < 1 ? 1 : num > 3 ? 3 : num);
    return true;
}

static i32 band_of(i32 v) {
    if (v >= 12) return 9;   /* AI */
    if (v >= 10) return 8;   /* Pro, Top pro */
    if (v >= 1) return v <= 3 ? 5 : v <= 6 ? 6 : 7;
    i32 k = 1 - v;
    return k <= 3 ? 4 : k <= 6 ? 3 : k <= 9 ? 2 : k <= 12 ? 1 : 0;
}

static void rank_label(char *out, size_t size, i64 v) {
    if (v >= 10) snprintf(out, size, "%s", v == 11 ? "Top pro" : v == 12 ? "AI" : "Pro");
    else if (v >= 1) snprintf(out, size, "%lldd", (long long)v);
    else snprintf(out, size, "%lldk", (long long)(1 - v));
}

static bool starts(const char *text, const char *prefix) { return strncmp(text, prefix, strlen(prefix)) == 0; }

static i32 server_of(const char *file) {
    if ((file[0] == 'k' || file[0] == 'K') && (file[1] == 'g' || file[1] == 'G') && (file[2] == 's' || file[2] == 'S'))
        return SERVER_KGS;
    return starts(file, "kd_") ? SERVER_PRO : starts(file, "ext_") ? SERVER_EXT : starts(file, "fox_") ? SERVER_FOX
           : starts(file, "cgos_") ? SERVER_CGOS : SERVER_OGS;
}

static i32 era_of(const char *date) {   /* pre-AI <= 2015, early AI 2016-18, current 2019+ */
    for (i32 k = 0; k < 4; k++)
        if (date[k] < '0' || date[k] > '9') return ERA_NONE;
    return strncmp(date, "2015", 4) <= 0 ? ERA_PRE : strncmp(date, "2018", 4) <= 0 ? ERA_EARLY : ERA_CUR;
}

/* ---- files and player-games ---- */

typedef struct {
    char *name;
    bool has[2], known[2];   /* a first row of Black / White, and whether its rank was readable */
    i32 declared[2];
    bool wide, weak;
    i32 era[2], server[2];   /* of the player-game's rows that count (the last one) */
    bool rows[2];
    i32 band[2], rank[2];
    Cell *cell[2][PHASES];
    bool graded[2];          /* GORANK_RANK_BY: the side has a model grade */
    i32 grade[2];            /* GORANK_RANK_BY: that grade, rounded to a rank (-14 .. 12) */
} File;

static File *files;
static i32 n_files, cap_files, *file_slot;
static u64 n_file_slot;

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    return memcpy(xrealloc(NULL, n), s, n);
}

static u64 hash_text(const char *s) {
    u64 h = 1469598103934665603ULL;
    for (; *s; s++) h = (h ^ (unsigned char)*s) * 1099511628211ULL;
    return h;
}

static i32 file_id(const char *name) {
    if ((u64)n_files * 2 >= n_file_slot) {
        n_file_slot = n_file_slot ? n_file_slot * 2 : 1 << 16;
        file_slot = xrealloc(file_slot, n_file_slot * sizeof *file_slot);
        for (u64 k = 0; k < n_file_slot; k++) file_slot[k] = -1;
        for (i32 k = 0; k < n_files; k++) {
            u64 at = hash_text(files[k].name) & (n_file_slot - 1);
            while (file_slot[at] >= 0) at = (at + 1) & (n_file_slot - 1);
            file_slot[at] = k;
        }
    }
    u64 at = hash_text(name) & (n_file_slot - 1);
    while (file_slot[at] >= 0) {
        if (strcmp(files[file_slot[at]].name, name) == 0) return file_slot[at];
        at = (at + 1) & (n_file_slot - 1);
    }
    if (n_files == cap_files) {
        cap_files = cap_files ? cap_files * 2 : 4096;
        files = xrealloc(files, (size_t)cap_files * sizeof *files);
    }
    memset(&files[n_files], 0, sizeof *files);
    files[n_files].name = xstrdup(name);
    file_slot[at] = n_files;
    return n_files++;
}

/* ---- band / rank cells: the whole data, and per era, server and colour ---- */

typedef struct { u64 key; Cell *cell; } TotalSlot;
static TotalSlot *totals;
static u64 n_total_slots;
static i32 n_totals;

static u64 total_key(bool split, i32 era, i32 server, i32 color, i32 level, i32 band, i32 rank, i32 phase) {
    return 1 + ((u64)split | (u64)era << 1 | (u64)server << 4 | (u64)color << 8 | (u64)level << 10 | (u64)band << 12
                | (u64)(rank + 20) << 16 | (u64)phase << 24);
}

static Cell *total_cell(u64 key) {
    if ((u64)n_totals * 2 >= n_total_slots) {
        TotalSlot *old = totals;
        u64 old_n = n_total_slots;
        n_total_slots = n_total_slots ? n_total_slots * 2 : 1 << 12;
        totals = xcalloc(n_total_slots, sizeof *totals);
        for (u64 k = 0; k < old_n; k++) {
            if (!old[k].key) continue;
            u64 at = old[k].key * 0x9E3779B97F4A7C15ULL >> 20 & (n_total_slots - 1);
            while (totals[at].key) at = (at + 1) & (n_total_slots - 1);
            totals[at] = old[k];
        }
        free(old);
    }
    u64 at = key * 0x9E3779B97F4A7C15ULL >> 20 & (n_total_slots - 1);
    while (totals[at].key) {
        if (totals[at].key == key) return totals[at].cell;
        at = (at + 1) & (n_total_slots - 1);
    }
    totals[at] = (TotalSlot){key, new_cell()};
    n_totals++;
    return totals[at].cell;
}

/* ---- CSV input (no quoted fields in these tables; a quoted field is still read as one) ---- */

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
    for (;;) {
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
            bool more = *s == ',';
            char *next = s + 1;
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
    if (!csv_read(c)) return;
    c->n_header = c->n;
    c->header = xrealloc(NULL, (size_t)c->n * sizeof *c->header);
    for (i32 k = 0; k < c->n; k++) {
        const char *name = c->field[k];
        if (k == 0 && (unsigned char)name[0] == 0xEF) name += 3;   /* a byte-order mark */
        c->header[k] = xstrdup(name);
    }
}

static void csv_close(Csv *c) {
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

static const char *csv_get(const Csv *c, i32 col, const char *missing) {
    return col < 0 ? missing : col < c->n ? c->field[col] : "";
}

/* ---- the two passes ---- */

static bool profile_mode;   /* --profile (see main) */
#define NO_RANK (-1000)     /* a player whose rank is not readable: game rows only */
static bool pros_mode;      /* --pros: pro ranks (1p...) count in any game, e.g. a player graded against pros */

static void first_pass(const char *path) {   /* per file: both players' ranks, and whether it is in range */
    Csv c;
    csv_open(&c, path);
    i32 file = csv_col(&c, "file"), color = csv_col(&c, "color"), declared = csv_col(&c, "declared");
    if (c.n_header && (file < 0 || color < 0 || declared < 0)) die("not a per-move table", path);
    while (csv_read(&c)) {
        const char *name = csv_get(&c, file, "");
        i32 at = file_id(name), side = csv_get(&c, color, "")[0] == 'W', v = 0;
        bool known = rank_value(csv_get(&c, declared, ""), &v);
        File *f = &files[at];
        if (!f->has[side]) { f->has[side] = true; f->known[side] = known; f->declared[side] = v; }
        if (starts(name, "ext_") && !profile_mode) f->wide = true;   /* tournament games from outside the data: graded only */
        i32 value = known ? v : 0;
        bool pro_game = server_of(name) == SERVER_PRO || starts(name, "fox_pro_") || starts(name, "fox_top_") || starts(name, "cgos_") || pros_mode;
        if (!(value >= MIN_RANK && value <= 9) && !(pro_game && value >= 10)) f->weak = true;
    }
    csv_close(&c);
}

/* GORANK_RANK_BY=FILE (file,color,phase,grade: a model's grades): each side is filed under its overall grade,
   rounded to a rank (15k .. AI), instead of its declared rank, so the band and rank totals are the model's view of
   the ranks. Which games count (15k-9d, pros and AI; players at most 2 ranks apart) still follows the declared
   ranks; a side without a grade stays out of the totals. */
static bool rank_by;
static void load_rank_by(const char *path) {
    Csv c;
    csv_open(&c, path);
    i32 file = csv_col(&c, "file"), color = csv_col(&c, "color"), phase = csv_col(&c, "phase");
    if (file < 0 || color < 0 || phase < 0 || c.n_header < 4) die("not a grades file (file,color,phase,grade)", path);
    i32 grade = c.n_header - 1;
    while (csv_read(&c)) {
        if (!is(csv_get(&c, phase, ""), "overall")) continue;
        const char *g = csv_get(&c, grade, "");
        if (!*g) continue;
        File *f = &files[file_id(csv_get(&c, file, ""))];
        i32 side = csv_get(&c, color, "")[0] == 'W', v = (i32)lround(strtod(g, NULL));
        f->graded[side] = true;
        f->grade[side] = v < MIN_RANK ? MIN_RANK : v > 12 ? 12 : v;
    }
    csv_close(&c);
    rank_by = true;
}

static void second_pass(const char *path) {
    Csv c;
    csv_open(&c, path);
#define COL(name) i32 col_##name = csv_col(&c, #name)
    COL(file); COL(color); COL(declared); COL(date); COL(move); COL(phase); COL(engine_rank); COL(accuracy); COL(area);
    COL(area_best); COL(same_area); COL(direction_error); COL(local_error); COL(resolved_play); COL(low_value_area);
    COL(forced_faced); COL(forced_error); COL(forced_tenuki_error); COL(forcing_made); COL(forcing_induced_error);
    COL(same_shape); COL(bad_shape); COL(match); COL(loss); COL(p_assisted); COL(critical); COL(llr); COL(counted);
    COL(coverage); COL(complete); COL(p_err_9d); COL(difficulty_rank); COL(wr_loss);
#undef COL
    if (c.n_header && (col_phase < 0 || col_engine_rank < 0 || col_loss < 0 || col_critical < 0 || col_llr < 0
                       || col_move < 0))
        die("not a per-move table", path);
    Row r;
    while (csv_read(&c)) {
#define GET(name, missing) r.name = csv_get(&c, col_##name, missing)
        GET(file, ""); GET(color, ""); GET(declared, ""); GET(date, ""); GET(move, ""); GET(phase, "");
        GET(engine_rank, ""); GET(accuracy, ""); GET(area, ""); GET(area_best, ""); GET(same_area, "");
        GET(direction_error, ""); GET(local_error, ""); GET(resolved_play, ""); GET(low_value_area, "");
        GET(forced_faced, ""); GET(forced_error, ""); GET(forced_tenuki_error, ""); GET(forcing_made, "");
        GET(forcing_induced_error, ""); GET(same_shape, ""); GET(bad_shape, ""); GET(match, ""); GET(loss, "");
        GET(p_assisted, ""); GET(critical, ""); GET(llr, ""); GET(counted, "1"); GET(coverage, "");
        GET(complete, "1"); GET(p_err_9d, ""); GET(difficulty_rank, ""); GET(wr_loss, "");
#undef GET
        i32 at = file_id(r.file), v, side = r.color[0] == 'W', phase = -1;
        File *f = &files[at];
        /* A player without a readable rank is still estimated:
           they get their own game rows, so they can be graded; with no rank to file them under, they stay out of
           the per-rank and per-band totals. */
        bool ranked = rank_value(r.declared, &v);
        if (!ranked) v = 0;
        if (rank_by) { ranked = f->graded[side]; v = ranked ? f->grade[side] : 0; }
        if (f->weak || !is(r.complete, "1")) continue;
        for (i32 k = 1; k < PHASES; k++)
            if (is(r.phase, PHASE_NAMES[k])) phase = k;
        if (phase < 0) die("unknown phase", r.phase);
        i32 band = band_of(v), era = era_of(r.date), server = server_of(r.file), game = at * 2 + side;
        f->rows[side] = true;
        f->era[side] = era;
        f->server[side] = server;
        f->band[side] = band;
        f->rank[side] = ranked ? v : NO_RANK;
        const i32 phases[2] = {0, phase}, eras[2] = {ERA_ALL, era}, servers[2] = {SERVER_ALL, server};
        const i32 colors[2] = {0, 1 + side};
        for (i32 p = 0; p < 2; p++) {
            i32 ph = phases[p];
            if (!f->wide && ranked) {
                for (i32 e = 0; e < (era == ERA_NONE ? 1 : 2); e++)
                    for (i32 s = 0; s < 2; s++)
                        for (i32 k = 0; k < 2; k++) {
                            if (e == 0 && s == 0 && k == 0) continue;   /* that is the whole-data total */
                            cell_add(total_cell(total_key(true, eras[e], servers[s], colors[k], LEVEL_BAND, band, 0, ph)), &r, game, at);
                            cell_add(total_cell(total_key(true, eras[e], servers[s], colors[k], LEVEL_RANK, band, v, ph)), &r, game, at);
                        }
                cell_add(total_cell(total_key(false, ERA_ALL, SERVER_ALL, 0, LEVEL_BAND, band, 0, ph)), &r, game, at);
                cell_add(total_cell(total_key(false, ERA_ALL, SERVER_ALL, 0, LEVEL_RANK, band, v, ph)), &r, game, at);
            }
            f = &files[at];
            if (!f->cell[side][ph]) f->cell[side][ph] = new_cell();
            cell_add(f->cell[side][ph], &r, game, at);
        }
    }
    csv_close(&c);
}

/* ---- output ---- */

typedef struct {
    Cell *cell;
    i32 level, era, server, color, band, rank, phase;
    const char *file;    /* the game: "<file> <colour>" */
    bool split;
} OutRow;

static int compare_rows(const void *pa, const void *pb) {
    const OutRow *a = pa, *b = pb;
    if (a->band != b->band) return a->band < b->band ? -1 : 1;
    i32 ra = a->level == LEVEL_BAND ? 0 : a->rank, rb = b->level == LEVEL_BAND ? 0 : b->rank;
    if (ra != rb) return ra < rb ? -1 : 1;
    if ((a->level != LEVEL_BAND) != (b->level != LEVEL_BAND)) return a->level == LEVEL_BAND ? -1 : 1;
    if (a->file || b->file) {   /* "" (a total) before any game; games by "<file> <colour>" */
        if (!a->file) return -1;
        if (!b->file) return 1;
        const unsigned char *x = (const unsigned char *)a->file, *y = (const unsigned char *)b->file;
        while (*x && *x == *y) { x++; y++; }
        i32 cx = *x ? *x : ' ', cy = *y ? *y : ' ';   /* the name is followed by " B" / " W" */
        if (*x || *y) { if (cx != cy) return cx < cy ? -1 : 1; if (!*x != !*y) return !*x ? -1 : 1; }
        else if (a->color != b->color) return a->color < b->color ? -1 : 1;
    }
    if (a->phase != b->phase) return a->phase < b->phase ? -1 : 1;
    if (a->split != b->split) return a->split ? 1 : -1;   /* whole-data cells come first, then by creation */
    return a->cell->seq < b->cell->seq ? -1 : a->cell->seq > b->cell->seq;
}

/* round(x, digits) as Python prints it: correctly rounded, trailing zeros dropped, at least one decimal */
static void put_round(FILE *f, f64 x, i32 digits) {
    char text[64];
    snprintf(text, sizeof text, "%.*f", digits, x);
    size_t n = strlen(text);
    while (n > 2 && text[n - 1] == '0' && text[n - 2] != '.') n--;
    text[n] = 0;
    fputs(text, f);
}

static void put_pct(FILE *f, i64 a, i64 b) {
    if (b) put_round(f, (f64)(100 * a) / (f64)b, 1);
}

static int compare_rank_count(const void *a, const void *b) {
    f64 x = ((const RankCount *)a)->value, y = ((const RankCount *)b)->value;
    return (x > y) - (x < y);
}

static int compare_ai_move(const void *a, const void *b) {
    const AiMove *x = a, *y = b;
    return x->move != y->move ? (x->move < y->move ? -1 : 1) : (i32)x->ai - (i32)y->ai;
}

static void put_metrics(FILE *f, Cell *c) {
    i64 n = c->n > 1 ? c->n : 1;
    fprintf(f, "%d,%d,%lld,", c->files.n, c->games.n, (long long)c->n);
    put_round(f, (f64)c->top1 / (f64)n, 3); fputc(',', f);
    if (c->hawk_n) put_round(f, c->acc_sum / (f64)c->hawk_n, 1);
    fputc(',', f);
    if (c->pos_n) {
        fprintf(f, "%lld,", (long long)c->pos_n);
        put_pct(f, c->same_area, c->pos_n); fputc(',', f);
        put_pct(f, c->dir_err, c->pos_n); fputc(',', f);
        put_pct(f, c->loc_err, c->pos_n); fputc(',', f);
        put_pct(f, c->resolved, c->pos_n); fputc(',', f);
        put_pct(f, c->low_value, c->pos_n); fputc(',', f);
        fprintf(f, "%lld,", (long long)c->f_faced);
        put_pct(f, c->f_err, c->f_faced); fputc(',', f);
        put_pct(f, c->f_tenuki, c->f_faced); fputc(',', f);
        fprintf(f, "%lld,", (long long)c->f_made);
        put_pct(f, c->f_induced, c->f_made); fputc(',', f);
        put_pct(f, c->same_shape, c->shape_n); fputc(',', f);
        put_pct(f, c->bad_shape, c->shape_n); fputc(',', f);
        for (i32 a = 0; a < AREAS; a++) {
            put_pct(f, c->area_played[a], c->pos_n); fputc(',', f);
            put_pct(f, c->area_best[a], c->pos_n); fputc(',', f);
            put_pct(f, c->area_same[a], c->area_best[a]); fputc(',', f);
        }
    } else {
        for (i32 k = 0; k < 13 + 3 * AREAS; k++) fputc(',', f);
    }
    if (c->hawk_n) put_round(f, (f64)(100 * c->match) / (f64)c->hawk_n, 1);
    fputc(',', f);
    put_round(f, c->loss / (f64)n, 2); fputc(',', f);
    put_round(f, (f64)(100 * c->errors) / (f64)n, 1);
    fprintf(f, ",%lld,", (long long)c->crit);
    if (c->crit) put_round(f, (f64)c->crit_top1 / (f64)c->crit, 3);
    fputc(',', f);
    if (c->ev) put_round(f, c->llr / (f64)c->ev, 3);
    fprintf(f, ",%lld,", (long long)c->assisted);
    if (c->ev) put_round(f, (f64)(100 * c->assisted) / (f64)c->ev, 1);
    fputc(',', f);
    if (c->perr_n) put_round(f, 100 * (c->perr_sum + c->perr_comp) / (f64)c->perr_n, 1);
    fputc(',', f);
    put_round(f, (f64)c->hard / (f64)(c->games.n > 1 ? c->games.n : 1), 1);
    fprintf(f, ",%lld,%lld,", (long long)c->hard, (long long)c->hard_found);
    put_round(f, (f64)(100 * c->hard) / (f64)n, 1); fputc(',', f);
    if (c->tough.n) {   /* the average of each game's found share: summed like Python's sum() (compensated) */
        f64 sum = (f64)c->tough_found[0] / (f64)c->tough_n[0], comp = 0.0;
        for (i32 k = 1; k < c->tough.n; k++) {
            f64 x = (f64)c->tough_found[k] / (f64)c->tough_n[k], t = sum + x;
            comp += fabs(sum) >= fabs(x) ? (sum - t) + x : (x - t) + sum;
            sum = t;
        }
        if (comp != 0.0 && isfinite(comp)) sum += comp;
        put_round(f, 100 * sum / (f64)c->tough.n, 1);
    }
    fputc(',', f);
    if (c->hard) put_round(f, 100 * c->hard_9d / (f64)c->hard, 1);
    fputc(',', f);
    if (c->n_drank) {   /* the difficulty rank at the 90th percentile of the moves */
        qsort(c->drank, (size_t)c->n_drank, sizeof *c->drank, compare_rank_count);
        i64 total = 0, seen = 0;
        for (i32 k = 0; k < c->n_drank; k++) total += c->drank[k].count;
        i64 index = (i64)(0.9 * (f64)(total - 1));
        for (i32 k = 0; k < c->n_drank; k++) {
            seen += c->drank[k].count;
            if (seen > index) {
                char label[24];
                rank_label(label, sizeof label, (i64)nearbyint(c->drank[k].value));
                fputs(label, f);
                break;
            }
        }
    }
    fputc(',', f);
    if (c->games.n == 1) {
        i32 best = 0, best_from = 0, best_to = 0, run = 0, run_from = 0;   /* the longest AI-like run */
        qsort(c->ai_moves, (size_t)c->n_ai, sizeof *c->ai_moves, compare_ai_move);
        for (i32 k = 0; k < c->n_ai; k++) {
            if (!c->ai_moves[k].ai) { run = 0; continue; }
            if (!run) run_from = c->ai_moves[k].move;
            if (++run > best) { best = run; best_from = run_from; best_to = c->ai_moves[k].move; }
        }
        if (best) fprintf(f, "%d\xE2\x80\x93%d (%d move%s)", best_from, best_to, best, best == 1 ? "" : "s");
        fprintf(f, ",%d,", c->coverage >= 1.0);
        put_round(f, c->coverage, 3);
    } else {
        fputs(",,", f);
    }
    fputs("\r\n", f);
}

int main(int argc, char **argv) {
    /* --profile: one player's (or a chosen set of) games, every one counted in the totals: tournament games
       (ext_) are not set aside as they are in the training tables (the rank-gap rule still applies) */
    for (i32 k = 1; k < argc; k++)
        if (strcmp(argv[k], "--pros") == 0) {
            pros_mode = true;
            for (i32 j = k; j + 1 < argc; j++) argv[j] = argv[j + 1];
            argc--;
            break;
        }
    for (i32 k = 1; k < argc; k++)
        if (strcmp(argv[k], "--profile") == 0) {
            profile_mode = true;
            for (i32 j = k; j + 1 < argc; j++) argv[j] = argv[j + 1];
            argc--;
            break;
        }
    if (argc < 3) {
        fputs("usage: report OUT.csv MOVES.csv... [--profile]\n", stderr);
        return 2;
    }
    const char *e = getenv("GORANK_ERROR"), *d = getenv("GORANK_DIFFICULTY");
    if (e && *e) error_points = strtod(e, NULL);
    difficulty_points = d && *d ? strtod(d, NULL) : error_points;
    const char *dw = getenv("GORANK_DIFFICULTY_WR");
    if (dw && *dw) difficulty_wr = strtod(dw, NULL);
    for (i32 k = 2; k < argc; k++) first_pass(argv[k]);
    for (i32 k = 0; k < n_files && !profile_mode; k++) {   /* players more than MAX_RANK_GAP ranks apart (a training
        rule; a profile counts every game of its player, whoever the opponent) */
        File *f = &files[k];
        if (f->has[0] && f->has[1] && f->known[0] && f->known[1] && abs(f->declared[0] - f->declared[1]) > MAX_RANK_GAP)
            f->wide = true;
    }
    const char *rb = getenv("GORANK_RANK_BY");
    if (rb && *rb) load_rank_by(rb);
    for (i32 k = 2; k < argc; k++) second_pass(argv[k]);

    i64 n_rows = n_totals, at = 0;
    for (i32 k = 0; k < n_files; k++)
        for (i32 side = 0; side < 2; side++)
            for (i32 ph = 0; ph < PHASES; ph++) n_rows += files[k].cell[side][ph] != NULL;
    if (!n_rows) die("no rows to report", NULL);
    OutRow *rows = xcalloc((size_t)n_rows, sizeof *rows);
    for (u64 k = 0; k < n_total_slots; k++) {
        if (!totals[k].key) continue;
        u64 key = totals[k].key - 1;
        rows[at++] = (OutRow){.cell = totals[k].cell, .split = key & 1, .era = (i32)(key >> 1 & 7),
                              .server = (i32)(key >> 4 & 15), .color = (i32)(key >> 8 & 3), .level = (i32)(key >> 10 & 3),
                              .band = (i32)(key >> 12 & 15), .rank = (i32)(key >> 16 & 255) - 20, .phase = (i32)(key >> 24 & 3)};
    }
    for (i32 k = 0; k < n_files; k++)
        for (i32 side = 0; side < 2; side++)
            for (i32 ph = 0; ph < PHASES; ph++)
                if (files[k].cell[side][ph])
                    rows[at++] = (OutRow){.cell = files[k].cell[side][ph], .level = LEVEL_GAME, .era = files[k].era[side],
                                          .server = files[k].server[side], .color = 1 + side, .band = files[k].band[side],
                                          .rank = files[k].rank[side], .phase = ph, .file = files[k].name};
    qsort(rows, (size_t)n_rows, sizeof *rows, compare_rows);

    FILE *f = fopen(argv[1], "wb");
    if (!f) die("cannot write", argv[1]);
    static char buffer[1 << 20];
    setvbuf(f, buffer, _IOFBF, sizeof buffer);
    fputs("level,era,server,color,band,rank,game,phase,games,player_games,moves,top1,accuracy,pos_moves,same_area_pct,"
          "direction_err_per100,local_err_per100,resolved_pct,low_value_pct,forced_faced,forced_error_pct,"
          "forced_tenuki_pct,forcing_made,forcing_induced_pct,same_shape_pct,bad_shape_pct", f);
    for (i32 a = 0; a < AREAS; a++)
        fprintf(f, ",area_%s_played,area_%s_best,area_%s_same", AREA_NAMES[a], AREA_NAMES[a], AREA_NAMES[a]);
    fputs(",match_pct,mean_loss,error_rate,critical,critical_top1,mean_llr,engine_like_moves,engine_like_pct,"
          "difficulty_9d,hard_positions,hard_total,hard_found,hard_per_100,hard_found_pct,hard_9d_pct,difficulty_p90,"
          "ai_like_span,complete,coverage\r\n", f);
    for (i64 k = 0; k < n_rows; k++) {
        const OutRow *r = &rows[k];
        char rank[24] = "";
        if (r->level != LEVEL_BAND && r->rank != NO_RANK) rank_label(rank, sizeof rank, r->rank);
        if (r->level == LEVEL_GAME)   /* an unranked player: no rank and no band */
            fprintf(f, "game,%s,%s,%s,%s,%s,%s %s,%s,", ERA_NAMES[r->era], SERVER_NAMES[r->server], COLOR_NAMES[r->color],
                    r->rank == NO_RANK ? "" : BAND_NAMES[r->band], rank, r->file, COLOR_NAMES[r->color], PHASE_NAMES[r->phase]);
        else
            fprintf(f, "%s,%s,%s,%s,%s,%s,,%s,", LEVEL_NAMES[r->level], ERA_NAMES[r->era], SERVER_NAMES[r->server],
                    COLOR_NAMES[r->color], BAND_NAMES[r->band], rank, PHASE_NAMES[r->phase]);
        put_metrics(f, r->cell);
    }
    fclose(f);
    printf("%lld rows -> %s\n", (long long)n_rows, argv[1]);
    return 0;
}
