/* common.h: what the model graders (models/<NAME>/grade.c) and the training driver (train/train.c) share:
 * locating the built tools and the model folders, running a tool, the scoring step every model reads, CSV
 * reading, a string-keyed table, and rank labels. Linux / WSL (POSIX). Header-only: include it once per program.
 *
 * Layout: the tools are built into BIN (the Makefile's bin/, or GORANK_BIN); the models are read from
 * BIN/../models/<NAME> (or GORANK_MODELS/<NAME>).
 *
 * Ranks: 1 = 1d ... 9 = 9d, 0 = 1k, -14 = 15k; 10 = pro, 11 = top pro, 12 = AI. */
#ifndef GORANKS_COMMON_H
#define GORANKS_COMMON_H
#include "platform.h"   /* the OS-specific calls: Linux / WSL and Windows */
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

static char G_BIN[PATH_MAX], G_MODELS[PATH_MAX + 64];

static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("error: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

/* a formatted, heap-allocated string */
static char *fmt(const char *f, ...) {
    va_list ap, ap2;
    va_start(ap, f);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, f, ap);
    va_end(ap);
    char *s = malloc((size_t)n + 1);
    if (!s) die("out of memory");
    vsnprintf(s, (size_t)n + 1, f, ap2);
    va_end(ap2);
    return s;
}

static bool file_exists(const char *path) { struct stat st; return stat(path, &st) == 0; }

/* BIN: GORANK_BIN, else this program's own folder; MODELS: GORANK_MODELS, else models/ in the repo (BIN = build/win or bin) */
static void paths_init(void) {
    const char *b = getenv("GORANK_BIN");
    if (b && *b) snprintf(G_BIN, sizeof G_BIN, "%s", b);
    else {
        if (!plat_exe_path(G_BIN, sizeof G_BIN)) die("cannot find this program's folder (set GORANK_BIN)");
        char *slash = strrchr(G_BIN, '/');
        if (slash) *slash = 0;
    }
    const char *m = getenv("GORANK_MODELS");
    if (m && *m) snprintf(G_MODELS, sizeof G_MODELS, "%s", m);
    else {
        char tmp[PATH_MAX + 64];
        snprintf(tmp, sizeof tmp, "%s/../../models", G_BIN);
        if (!file_exists(fmt("%s/LS2-C-0ZQ", tmp))) snprintf(tmp, sizeof tmp, "%s/../models", G_BIN);
        if (!plat_realpath(tmp, G_MODELS, sizeof G_MODELS)) snprintf(G_MODELS, sizeof G_MODELS, "%s", tmp);
    }
}
/* the data folder: GORANK_DATA, else data/ beside the repo (C:/GoRankData/private and C:/GoRankData/data, since 2026-12-17),
   else gorank-data/ inside the repo, else ~/gorank-data. Needs paths_init. */
static void data_dir(char *out, size_t size) {
    const char *d = getenv("GORANK_DATA");
    if (d && *d) { snprintf(out, size, "%s", d); return; }
    static const char *AT[] = {"../../../data", "../../data", "../../gorank-data", "../gorank-data"};
    for (int i = 0; i < 4; i++) {
        char runs[PATH_MAX + 64], dir[PATH_MAX + 64];
        snprintf(dir, sizeof dir, "%s/%s", G_BIN, AT[i]);
        snprintf(runs, sizeof runs, "%s/sets", dir);   /* any folder may be called data: ours has sets/, the downloads runs/ */
        if (!plat_is_dir(runs)) snprintf(runs, sizeof runs, "%s/runs", dir);
        if (plat_is_dir(runs) && plat_realpath(dir, out, size)) return;
    }
    const char *home = getenv("HOME");
    snprintf(out, size, "%s/gorank-data", home && *home ? home : ".");
}
/* a place in the data folder by its name in the downloads; where data/ is sorted into sets/ and tables/ (docs/DATA.md), the place there */
static char *data_place(const char *d, const char *rel) {
    static const char *AT[][2] = {{"runs/fox_sections/scored", "tables/CLEAN-B18-1000-PR1000-16/scored"}, {"runs/stage1/rounds_vast/timeline", "tables/MIXED-B18-1000-PR300-94/rounds/timeline"},
        {"runs/fox_sections", "sets/CLEAN-B18-1000-PR1000-16"}, {"runs/stage1", "sets/MIXED-B18-1000-PR300-94"}, {"kpmc", "sets/KPMC-B18-1000-8E/2025"},
        {"model-artifacts/rank-curves-v5", "tables/CLEAN-B18-1000-PR1000-16/rank-curves-v5"}, {"model-artifacts/rank-curves-v3", "tables/MIXED-B18-1000-PR300-94/rank-curves-v3"},
        {"builds/viewer-sections", "tables/CLEAN-B18-1000-PR1000-16/viewer-sections"}, {"added_games", "collect/added_games"}};
    if (plat_is_dir(fmt("%s/sets", d))) for (size_t i = 0; i < sizeof AT / sizeof *AT; i++) {
        size_t n = strlen(AT[i][0]);
        if (!strncmp(rel, AT[i][0], n)) return fmt("%s/%s%s", d, AT[i][1], rel + n);
    }
    return fmt("%s/%s", d, rel);
}
/* ---- a dataset with one file a game (docs/DATA.md): SET/analysis/GAME.data.grpk, and SET/games.list with "OLD FILE<tab>GAME" lines in the
   order training reads them ---- */
typedef struct { char **from, **path; size_t n; } SetGames;
static SetGames set_games(const char *set) {   /* n = 0: the set has no games.list (the downloads' layout) */
    SetGames g = {0};
    FILE *f = fopen(fmt("%s/games.list", set), "rb");
    if (!f) return g;
    char *line = NULL;
    size_t cap = 0, room = 0;
    while (plat_getline(&line, &cap, f) >= 0) {
        line[strcspn(line, "\r\n")] = 0;
        char *tab = strchr(line, '\t');
        if (!tab) continue;
        *tab = 0;
        if (g.n == room) {
            room = room ? room * 2 : 4096;
            g.from = realloc(g.from, room * sizeof *g.from);
            g.path = realloc(g.path, room * sizeof *g.path);
            if (!g.from || !g.path) die("out of memory");
        }
        g.from[g.n] = strdup(line);
        g.path[g.n++] = fmt("%s/analysis/%s.data.grpk", set, tab + 1);
    }
    fclose(f);
    free(line);
    if (g.n && !file_exists(g.path[0])) die("%s is missing (named in %s/games.list)", g.path[0], set);
    return g;
}
/* the first game that came from the old file FROM (games.list is sorted by it); g.n when none did */
static size_t set_games_from(const SetGames *g, const char *from) {
    size_t lo = 0, hi = g->n;
    while (lo < hi) { size_t m = (lo + hi) / 2; if (strcmp(g->from[m], from) < 0) lo = m + 1; else hi = m; }
    return lo < g->n && strcmp(g->from[lo], from) == 0 ? lo : g->n;
}
static char *tool(const char *name) {   /* BIN/name (name.exe on Windows) */
    char *p = fmt("%s/%s" PLAT_EXE, G_BIN, name);
    if (!file_exists(p)) die("%s is missing: run make", p);
    return p;
}
static char *model_file(const char *model, const char *name) {
    char *p = fmt("%s/%s/%s", G_MODELS, model, name);
    if (!file_exists(p)) die("%s is missing", p);
    return p;
}

/* ---- running a tool: an argument list, run with stdout + stderr appended to a log (or inherited) ---- */
typedef struct { char **v; int n, cap; } Args;
static void args_add(Args *a, const char *s) {
    if (a->n + 2 > a->cap) {
        a->cap = a->cap ? a->cap * 2 : 32;
        a->v = realloc(a->v, (size_t)a->cap * sizeof *a->v);
        if (!a->v) die("out of memory");
    }
    a->v[a->n++] = strdup(s);
    a->v[a->n] = NULL;
}
/* args_addl(&a, "x", "y", NULL) */
static void args_addl(Args *a, ...) {
    va_list ap;
    va_start(ap, a);
    for (const char *s; (s = va_arg(ap, const char *));) args_add(a, s);
    va_end(ap);
}
static void args_free(Args *a) { for (int i = 0; i < a->n; i++) free(a->v[i]); free(a->v); *a = (Args){0}; }

/* runs a.v[0]; LOG: append its output there (NULL: this program's stderr). Dies when it fails. */
static void run(Args *a, const char *log) {
    if (plat_run(a->v, log) != 0) die("%s failed%s%s", a->v[0], log ? ": see " : "", log ? log : "");
    args_free(a);
}

/* the scoring thresholds the released models were trained at: an error loses 0.5+ points; a 9d's error drops the
   win rate 2.5 %+. RAWIN_SKIP: each game's first copy only. */
static void thresholds(void) {
    plat_setenv("GORANK_ERROR", "0.5");
    plat_setenv("GORANK_DIFFICULTY", "0.7");
    plat_setenv("GORANK_DIFFICULTY_UNIT", "winrate");
    plat_setenv("GORANK_DIFFICULTY_WR", "0.025");
}

/* ---- a work folder: --work DIR keeps it; otherwise a temporary one, removed at exit ---- */
static char G_WORK[PATH_MAX];
static bool G_KEEP;
static void work_cleanup(void) { if (!G_KEEP && G_WORK[0]) plat_rm_tree(G_WORK); }
/* takes "--work DIR" out of argv; returns the new argc */
static int work_init(int argc, char **argv) {
    int o = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--work") == 0 && i + 1 < argc) {
            snprintf(G_WORK, sizeof G_WORK, "%s", argv[++i]);
            G_KEEP = true;
            plat_mkdir(G_WORK);
        } else argv[o++] = argv[i];
    }
    if (!G_KEEP) {
        snprintf(G_WORK, sizeof G_WORK, "%s/goranks.XXXXXX", plat_temp_dir());
        if (!plat_mkdtemp(G_WORK)) die("cannot make a work folder in %s", plat_temp_dir());
        atexit(work_cleanup);
    }
    return o;
}
static char *work(const char *name) { return fmt("%s/%s", G_WORK, name); }

/* ---- the scoring every model reads: per-move table, engine rank + move levels, volatility, the report ---- */
enum { SCORE_MOVES = 1, SCORE_ENGINE = 2, SCORE_VOLATILITY = 4, SCORE_ALL = 7 };
static void score(int what, int n_raw, char **raws) {
    thresholds();
    plat_setenv("RAWIN_SKIP", PLAT_DEVNULL);
    char *log = work("score.log");
    Args a = {0};
    args_add(&a, tool("ai_scores")); args_add(&a, work("scores.csv"));
    for (int i = 0; i < n_raw; i++) args_add(&a, raws[i]);
    args_addl(&a, "--moves", work("moves.csv"), NULL);
    run(&a, log);
    if (what & SCORE_ENGINE) {
        args_add(&a, tool("engine_rank")); args_add(&a, work("engine_rank.csv"));
        for (int i = 0; i < n_raw; i++) args_add(&a, raws[i]);
        args_addl(&a, "--levels", work("levels.csv"), NULL);
        run(&a, log);
    }
    if (what & SCORE_VOLATILITY) {
        args_add(&a, tool("volatility")); args_add(&a, work("volatility.csv"));
        for (int i = 0; i < n_raw; i++) args_add(&a, raws[i]);
        run(&a, log);
    }
    args_addl(&a, tool("report"), work("report.csv"), work("moves.csv"), "--pros", NULL);
    run(&a, log);
}
/* the four game tables a network reads (rank_grade, rank_phase_grade, rank_mm2) */
static void add_tables(Args *a) {
    args_addl(a, "--report", work("report.csv"), "--engine", work("engine_rank.csv"), "--extra", work("volatility.csv"),
              "--levels", work("levels.csv"), NULL);
}

/* ---- CSV (no quoted fields): the header's names, then one row at a time, split in place ---- */
typedef struct {
    FILE *f;
    char *line;
    size_t cap;
    char *h[512];
    int nh;
    char *v[512];
    int n;
} Csv;
static int csv_split(char *s, char **out, int max) {
    s[strcspn(s, "\r\n")] = 0;
    int n = 0;
    for (char *p = s;;) {
        if (n < max) out[n++] = p;
        char *c = strchr(p, ',');
        if (!c) break;
        *c = 0;
        p = c + 1;
    }
    return n;
}
static void csv_open(Csv *c, const char *path) {
    memset(c, 0, sizeof *c);
    if (!(c->f = fopen(path, "rb"))) die("cannot read %s", path);
    if (plat_getline(&c->line, &c->cap, c->f) < 0) die("%s is empty", path);
    char *copy = strdup(c->line);
    c->nh = csv_split(copy, c->h, 512);
}
static bool csv_next(Csv *c) {
    if (plat_getline(&c->line, &c->cap, c->f) < 0) return false;
    c->n = csv_split(c->line, c->v, 512);
    return c->n > 0 && c->v[0][0];
}
static int csv_col(Csv *c, const char *name) {
    for (int i = 0; i < c->nh; i++) if (strcmp(c->h[i], name) == 0) return i;
    die("no column %s", name);
    return -1;
}
static const char *csv_get(Csv *c, int col) { return col < c->n ? c->v[col] : ""; }
static void csv_close(Csv *c) { fclose(c->f); free(c->line); free(c->h[0]); }

/* ---- a string-keyed table: key -> index (insertion order) ---- */
typedef struct { char **keys; int *slot; int n, cap, scap; } Keys;
static uint64_t key_hash(const char *s) { uint64_t h = 1469598103934665603ull; while (*s) h = (h ^ (uint8_t)*s++) * 1099511628211ull; return h; }
static int keys_find(Keys *k, const char *s, bool add) {
    if (k->scap == 0 || (add && 2 * (k->n + 1) > k->scap)) {
        int ns = k->scap ? k->scap * 2 : 1024;
        int *sl = malloc((size_t)ns * sizeof *sl);
        for (int i = 0; i < ns; i++) sl[i] = -1;
        for (int i = 0; i < k->n; i++) {
            uint64_t h = key_hash(k->keys[i]) & (uint64_t)(ns - 1);
            while (sl[h] >= 0) h = (h + 1) & (uint64_t)(ns - 1);
            sl[h] = i;
        }
        free(k->slot);
        k->slot = sl;
        k->scap = ns;
    }
    uint64_t h = key_hash(s) & (uint64_t)(k->scap - 1);
    while (k->slot[h] >= 0) {
        if (strcmp(k->keys[k->slot[h]], s) == 0) return k->slot[h];
        h = (h + 1) & (uint64_t)(k->scap - 1);
    }
    if (!add) return -1;
    if (k->n == k->cap) { k->cap = k->cap ? k->cap * 2 : 1024; k->keys = realloc(k->keys, (size_t)k->cap * sizeof *k->keys); }
    k->keys[k->n] = strdup(s);
    k->slot[h] = k->n;
    return k->n++;
}

/* ---- ranks ---- */
static const char *const PHASES[4] = {"overall", "opening", "middle", "end"};
static int phase_index(const char *s) { for (int i = 0; i < 4; i++) if (strcmp(s, PHASES[i]) == 0) return i; return -1; }
/* the nearest rank's name: 5k, 3d, pro, top pro, AI */
static const char *rank_label(double r, char buf[16]) {
    if (r >= 11.5) return "AI";
    if (r >= 10.5) return "top pro";
    if (r >= 9.5) return "pro";
    int k = (int)lround(r < -99 ? -99 : r);   /* the labels run 99k .. 9d */
    if (k >= 1) snprintf(buf, 16, "%dd", k);
    else snprintf(buf, 16, "%dk", 1 - k);
    return buf;
}
/* one output row: file,color,phase,rank,label[,extra] (extra: NAN = none, else 2 decimals) */
static void emit(const char *file, const char *color, const char *phase, double rank, double extra) {
    char b[16];
    printf("%s,%s,%s,%.2f,%s", file, color, phase, rank, rank_label(rank, b));
    if (!isnan(extra)) printf(",%.2f", extra);
    putchar('\n');
}
/* RAW arguments: at least one, all readable */
static void check_raws(int n, char **raws, const char *usage) {
    if (n < 1) { fputs(usage, stderr); exit(2); }
    for (int i = 0; i < n; i++) if (!file_exists(raws[i])) die("cannot read %s", raws[i]);
}
#endif
