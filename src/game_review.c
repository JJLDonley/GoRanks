/* game_review: everything a game page shows, for one game, in one step: the analysis, the tables, the grader's grades
 * and the page's data, made the way the KPMC game pages are made (archive: kpmc_tables.sh, kpmc_build2.js). For a
 * program that shows the page itself (Gifu).
 *
 *   game_review OUT_DIR GAME.sgf [--visits 1000] [--katago PROGRAM] [--model NETWORK] [--human-model NETWORK]
 *               [--config ANALYSIS.cfg] [--overrides a=b,c=d] [--raw RAW.jsonl.gz] [--save REVIEW.json] [--save-raw RAW.jsonl.gz]
 *
 * Steps, each named on stdout as it starts ("stage analyse", "stage tables", "stage grade", "stage page", then
 * "done OUT_DIR/review.json"):
 *   analyse   analyse (KataGo's analysis engine): every move at --visits, the 17 human profiles, ownership ->
 *             OUT_DIR/raw.jsonl.gz. --raw RAW: skip this step and read RAW (an analysis made earlier); GAME.sgf is then
 *             not read and may be "-".
 *             While it runs: "progress N H" on stdout, about twice a second: N = positions KataGo has searched so
 *             far (the game's moves + 1 in all), H = human-profile answers so far (17 a position in all; KataGo
 *             may give all of them before the first search). Read from KataGo's own log (OUT_DIR/analysis_logs,
 *             every answer logged for the count; the folder is removed when the step is done).
 *   tables    ai_scores, report, engine_rank, volatility, phase_quality, viewer_export -> OUT_DIR/page
 *   grade     the grader (models/grader.txt) -> OUT_DIR/grades.csv
 *   page      OUT_DIR/review.json:
 *               {"version":1, "grader":"<the grader's name>", "visits":N, "network":"<file>", "file":"<game>", "komi":"7.5",
 *                "info":{PB,PW,BR,WR,KM,RU,RE,...},
 *                "grades":{"B":{"overall":[rank,pm|null],"opening":[..],"middle":[..],"end":[..]},"W":{..}},
 *                "rows":{"B":{"overall":{..measures..},"opening":{..},"middle":{..},"end":{..}},"W":{..}},
 *                "moves":{"B":[{move,phase,played,engine_best,loss,p_err_9d,p_assisted,found,area,...}],"W":[..]},   (MOVE_KEEP)
 *                "levels":{"B":[[move,quality],..],"W":[..]},
 *                "highlights":{"B":[[from,to,rank],..],"W":[..]},   (the clean stretches, each graded by the grader itself)
 *                "board":{size,setup,moves,root,own,good},
 *                "evals":[[turn,black_winrate,black_lead,visits,[[move,visits],..]],..]}
 *             grades, rows, moves, levels and board are a KPMC game file's fields (public/data/kpmc/R<n>.js), of the rows and
 *             the moves only what the program shows (ROW_KEEP, MOVE_KEEP); evals is KataGo's own search of every position
 *             (best first, 32 moves at most), for the program's own graphs. Everything else is in the raw analysis.
 *   --save REVIEW.json: the review is written there, not in OUT_DIR; with --save-raw RAW the analysis is moved there too.
 *             OUT_DIR is then only a place to work in: it is removed when the review is written (it stays, with the
 *             logs, when a step fails). A program that keeps many games keeps these two files a game, no folder.
 * KataGo: the arguments, else GORANK_KATAGO, GORANK_CONFIG, GORANK_MODEL, GORANK_HUMAN_MODEL, GORANK_OVERRIDES
 * (analyse's variables). reportAnalysisWinratesAs=BLACK, logToStderr=false, logDir=analysis_logs and
 * logAllResponses=true are always added.
 * The tools are read from this program's folder, the models from ../models (common.h). The grader is the model named on
 * the first line of ../models/grader.txt (MS7-S-0QP); its program is that name in lower case, and answers two calls:
 *   <grader> --work DIR RAW                       -> file,color,phase,rank,label,pm
 *   <grader> --work DIR --stretches LIST.csv      -> file,color,from,to,moves,rank   (LIST: file,color,from,to)
 * Another model is put in by adding its program and its folder in models/ and naming it in grader.txt (the second line
 * names the programs it runs, for package_gifu.sh): nothing that calls game_review changes. Every tool's output
 * is kept in OUT_DIR (analyse.log, tables.log, grade.log). On Windows the tools and KataGo end with this program,
 * also when it is ended from outside.
 *
 * Build: make build/win/game_review.exe */
#include "common.h"
#include <dirent.h>
#include <unistd.h>
#ifndef _WIN32
#include <pthread.h>
#endif
#include <yyjson.h>
#include <zlib.h>

static const char USAGE[] = "usage: game_review OUT_DIR GAME.sgf [--visits 1000] [--katago PROGRAM] [--model NETWORK] [--human-model NETWORK]"
                            " [--config ANALYSIS.cfg] [--overrides a=b,c=d] [--raw RAW.jsonl.gz] [--save REVIEW.json] [--save-raw RAW.jsonl.gz]\n";
static const char PROFILES[] = "rank_20k,rank_17k,rank_14k,rank_11k,rank_8k,rank_5k,rank_3k,rank_1k,rank_1d,rank_2d,rank_3d,rank_4d,rank_5d,"
                               "rank_6d,rank_7d,rank_8d,rank_9d";
/* a row's fields the page of one game does not show (kpmc_build2.js) */
static const char *const DROP[] = {"level", "era", "server", "band", "rank", "game", "file", "id", "games", "player_games", "performance",
                                   "performance_sd", "performance_split", "x_rank_v3", "x_rank_v5cal", "external", "player", "opponent",
                                   "difficulty_p90", "complete", "coverage", "date", NULL};
/* what the program shows of a phase's row and of a move (Gifu: core/game_review.c); the rest stays in the raw analysis */
static const char *const ROW_KEEP[] = {"color", "phase", "moves", "top1", "accuracy", "match_pct", "mean_loss", "critical_top1", "difficulty_9d",
                                       "hard_positions", "hard_found_pct", "engine_like_pct", NULL};
static const char *const MOVE_KEEP[] = {"move", "phase", "played", "engine_best", "engine_rank", "loss", "accuracy", "p_err_9d", "p_assisted",
                                        "counted", "decided", "liked", "area", "area_best", "same_area", "direction_error", "local_error",
                                        "resolved_play", "low_value_area", "forced_faced", "forced_error", NULL};
enum { EVAL_TOP = 32 };

/* ---- operating system ---- */
/* Windows: every program this one starts (and KataGo under them) ends when this one ends, however it ends */
static void children_end_with_me(void) {
#ifdef _WIN32
    HANDLE job = CreateJobObjectA(NULL, NULL);
    if (!job) return;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info;
    memset(&info, 0, sizeof info);
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof info);
    AssignProcessToJobObject(job, GetCurrentProcess());   /* the handle stays open until this program ends */
#endif
}

static void stage(const char *name) { printf("stage %s\n", name); fflush(stdout); }

/* ---- progress of the analysis ---- */
/* KataGo logs every answer (logAllResponses) to a file in LOG_DIR. An answer to the search of a position is the
   only kind with an ownership map, an answer for a human profile the only kind with a policy. The watcher counts
   both while analyse runs and prints "progress N H". */
static const char LOG_DIR[] = "analysis_logs", SEARCHED[] = "\"ownership\":", PROFILED[] = "\"policy\":";
static volatile int WATCHING;

static void watch_log(void) {
    char path[PATH_MAX] = "", tail[sizeof SEARCHED] = "", *buf = malloc(1 << 16);
    long at = 0;
    int n = 0, h = 0, shown = -1;
    size_t keep = 0, need = sizeof SEARCHED - 1, need_h = sizeof PROFILED - 1;   /* need > need_h */
    if (!buf) return;
    while (WATCHING) {
        plat_sleep_ms(500);
        if (!path[0]) {   /* KataGo makes its log when it starts */
            DIR *d = opendir(LOG_DIR);
            struct dirent *e;
            while (d && (e = readdir(d)) != NULL) {
                size_t len = strlen(e->d_name);
                if (len > 4 && !strcmp(e->d_name + len - 4, ".log")) snprintf(path, sizeof path, "%s/%s", LOG_DIR, e->d_name);
            }
            if (d) closedir(d);
            if (!path[0]) continue;
        }
        FILE *f = fopen(path, "rb");
        if (!f) continue;
        if (fseek(f, at, SEEK_SET) == 0) {
            size_t got;
            while ((got = fread(buf + keep, 1, (1 << 16) - keep - 1, f)) > 0) {
                at += (long)got;
                size_t len = keep + got;
                buf[len] = 0;
                /* a match can lie across two reads: the last need - 1 bytes are read again with the next ones, and
                   only matches that begin before them are counted now */
                size_t end = len < need - 1 ? 0 : len - (need - 1);
                for (char *p = buf; p < buf + end && (p = memchr(p, '"', end - (size_t)(p - buf))) != NULL; p++) {
                    if (!memcmp(p, SEARCHED, need)) n++;
                    else if (!memcmp(p, PROFILED, need_h)) h++;
                }
                keep = len - end;
                memmove(tail, buf + end, keep);
                memcpy(buf, tail, keep);
            }
        }
        fclose(f);
        if (n + h != shown) { printf("progress %d %d\n", n, h); fflush(stdout); shown = n + h; }
    }
    free(buf);
}
#ifdef _WIN32
static DWORD WINAPI watch_main(LPVOID arg) { (void)arg; watch_log(); return 0; }
#else
static void *watch_main(void *arg) { (void)arg; watch_log(); return NULL; }
#endif

static char *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read %s", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) die("cannot read %s", path);
    fclose(f);
    s[n] = 0;
    if (len) *len = (size_t)n;
    return s;
}
static char *slurp_gz(const char *path, size_t *len) {
    gzFile g = gzopen(path, "rb");
    if (!g) die("cannot read %s", path);
    size_t cap = 1 << 22, n = 0;
    char *s = malloc(cap);
    if (!s) die("out of memory");
    for (;;) {
        if (n + (1 << 20) + 1 > cap) { cap *= 2; s = realloc(s, cap); if (!s) die("out of memory"); }
        int r = gzread(g, s + n, 1 << 20);
        if (r < 0) die("cannot read %s (cut short or damaged)", path);
        if (r == 0) break;
        n += (size_t)r;
    }
    gzclose(g);
    s[n] = 0;
    if (len) *len = n;
    return s;
}
/* the JSON value that starts at s (what follows it is not read) */
static yyjson_doc *json_at(char *s, size_t len, const char *what) {
    yyjson_read_err err;
    yyjson_doc *d = yyjson_read_opts(s, len, YYJSON_READ_STOP_WHEN_DONE, NULL, &err);
    if (!d) die("%s is not readable: %s", what, err.msg);
    return d;
}
static const char *base_name(const char *p) {
    const char *b = p;
    for (const char *c = p; *c; c++) if (*c == '/' || *c == '\\') b = c + 1;
    return b;
}
static void absolute(const char *in, char *out, size_t size) {
    if (!plat_realpath(in, out, size)) snprintf(out, size, "%s", in);
    plat_slashes(out);
}
static void run_to(Args *a, const char *out, const char *log) {
    if (plat_run_io(a->v, out, log) != 0) die("%s failed: see %s", a->v[0], log);
    args_free(a);
}

/* ---- the page's data ---- */
typedef struct { yyjson_mut_doc *doc; yyjson_mut_val *root; } Out;

static yyjson_mut_val *side_obj(Out *o, yyjson_mut_val *parent, const char *color) {   /* parent[color], made when missing */
    yyjson_mut_val *v = yyjson_mut_obj_get(parent, color);
    if (!v) { v = yyjson_mut_obj(o->doc); yyjson_mut_obj_add(parent, yyjson_mut_strcpy(o->doc, color), v); }
    return v;
}
static bool dropped(const char *key) {
    for (int i = 0; DROP[i]; i++) if (!strcmp(key, DROP[i])) return true;
    return false;
}
static bool kept(const char *const *list, const char *key) {
    for (int i = 0; list[i]; i++) if (!strcmp(key, list[i])) return true;
    return false;
}

/* the grader: its name (models/grader.txt, first line) and its program (the name in lower case) */
static const char *grader_name(void) {
    static char name[64];
    if (*name) return name;
    char *path = fmt("%s/grader.txt", G_MODELS);
    FILE *f = fopen(path, "r");
    if (!f || !fgets(name, sizeof name, f)) die("%s is missing or empty: it names the grader", path);
    fclose(f);
    name[strcspn(name, " \t\r\n")] = 0;
    if (!*name) die("%s names no grader", path);
    return name;
}
static char *grader_tool(void) {
    char low[64];
    size_t n = strlen(grader_name());
    for (size_t i = 0; i <= n; i++) low[i] = (char)tolower((unsigned char)grader_name()[i]);
    return tool(low);
}

/* the grader's rows: file,color,phase,rank,label,pm */
static void add_grades(Out *o, const char *path) {
    yyjson_mut_val *grades = yyjson_mut_obj(o->doc);
    yyjson_mut_obj_add_val(o->doc, o->root, "grades", grades);
    Csv c;
    csv_open(&c, path);
    int n = 0;
    while (csv_next(&c)) {
        if (c.n < 4 || !*c.v[3] || phase_index(c.v[2]) < 0) continue;
        double rank = atof(c.v[3]);
        if (isnan(rank)) continue;
        yyjson_mut_val *pair = yyjson_mut_arr(o->doc);
        yyjson_mut_arr_add_real(o->doc, pair, rank);
        if (c.n > 5 && *c.v[5]) yyjson_mut_arr_add_real(o->doc, pair, atof(c.v[5]));
        else yyjson_mut_arr_add_null(o->doc, pair);
        yyjson_mut_obj_add(side_obj(o, grades, c.v[1]), yyjson_mut_strcpy(o->doc, c.v[2]), pair);
        n++;
    }
    csv_close(&c);
    if (!n) fprintf(stderr, "note: no grade for this game (a phase needs 20 of the player's moves)\n");
}

/* the per-move levels: file,color,move,level */
static void add_levels(Out *o, const char *path) {
    yyjson_mut_val *levels = yyjson_mut_obj(o->doc);
    yyjson_mut_obj_add_val(o->doc, o->root, "levels", levels);
    yyjson_mut_val *side[2] = {yyjson_mut_arr(o->doc), yyjson_mut_arr(o->doc)};
    yyjson_mut_obj_add_val(o->doc, levels, "B", side[0]);
    yyjson_mut_obj_add_val(o->doc, levels, "W", side[1]);
    Csv c;
    csv_open(&c, path);
    while (csv_next(&c)) {
        if (c.n < 4 || (*c.v[1] != 'B' && *c.v[1] != 'W')) continue;
        yyjson_mut_val *pair = yyjson_mut_arr(o->doc);
        yyjson_mut_arr_add_int(o->doc, pair, atoi(c.v[2]));
        double level = atof(c.v[3]);
        if (level == floor(level)) yyjson_mut_arr_add_int(o->doc, pair, (int64_t)level);   /* as the page's file writes it */
        else yyjson_mut_arr_add_real(o->doc, pair, level);
        yyjson_mut_arr_append(side[*c.v[1] == 'W'], pair);
    }
    csv_close(&c);
}

/* The clean stretches of each player, graded by the grader itself: a player's moves in a row (5 or more) with none
 * losing over 1 point; KataGo's first choice never ends one. The program shows them as highlights. */
enum { HL_MIN = 5 };
static const double HL_LOSS = 1.0;
static void add_highlights(Out *o, const char *file) {
    yyjson_mut_val *moves = yyjson_mut_obj_get(o->root, "moves"), *hl = yyjson_mut_obj(o->doc);
    yyjson_mut_obj_add_val(o->doc, o->root, "highlights", hl);
    yyjson_mut_val *side[2] = {yyjson_mut_arr(o->doc), yyjson_mut_arr(o->doc)};
    yyjson_mut_obj_add_val(o->doc, hl, "B", side[0]);
    yyjson_mut_obj_add_val(o->doc, hl, "W", side[1]);
    char *list = work("stretches.csv"), *graded = work("stretches_graded.csv");
    FILE *f = fopen(list, "wb");
    if (!f) die("cannot write %s", list);
    fputs("file,color,from,to\n", f);
    int found = 0;
    for (int s = 0; s < 2; s++) {
        yyjson_mut_val *arr = yyjson_mut_obj_get(moves, s ? "W" : "B"), *m;
        size_t i, n, len = yyjson_mut_arr_size(arr);
        int *num = malloc((len + 1) * sizeof *num);
        bool *clean = malloc((len + 1) * sizeof *clean);
        if (!num || !clean) die("no memory");
        yyjson_mut_arr_foreach(arr, i, n, m) {
            yyjson_mut_val *er = yyjson_mut_obj_get(m, "engine_rank"), *loss = yyjson_mut_obj_get(m, "loss");
            num[i] = (int)yyjson_mut_get_int(yyjson_mut_obj_get(m, "move"));
            clean[i] = (yyjson_mut_is_num(er) && yyjson_mut_get_num(er) == 0) || (yyjson_mut_is_num(loss) && yyjson_mut_get_num(loss) <= HL_LOSS);
        }
        size_t start = 0;
        for (size_t k = 0; k <= len; k++) {
            bool next_turn = k > 0 && k < len && num[k] == num[k - 1] + 2, cl = k < len && clean[k];
            if (cl && (k == start || next_turn)) continue;
            if (k - start >= HL_MIN) { fprintf(f, "%s,%s,%d,%d\n", file, s ? "W" : "B", num[start], num[k - 1]); found++; }
            start = cl ? k : k + 1;   /* a clean move after a gap in the turns starts the next stretch */
        }
        free(num);
        free(clean);
    }
    fclose(f);
    if (!found) return;
    Args a = {0};
    args_addl(&a, grader_tool(), "--work", work("grade"), "--stretches", list, NULL);
    run_to(&a, graded, work("grade.log"));
    Csv c;
    csv_open(&c, graded);
    while (csv_next(&c)) {
        if (c.n < 6 || (*c.v[1] != 'B' && *c.v[1] != 'W') || !*c.v[5]) continue;
        yyjson_mut_val *h = yyjson_mut_arr(o->doc);
        yyjson_mut_arr_add_int(o->doc, h, atoi(c.v[2]));
        yyjson_mut_arr_add_int(o->doc, h, atoi(c.v[3]));
        yyjson_mut_arr_add_real(o->doc, h, atof(c.v[5]));
        yyjson_mut_arr_append(side[*c.v[1] == 'W'], h);
    }
    csv_close(&c);
}

/* each move's win rate lost (the per-move table): wr[color][move], NAN = none */
static double *WR[2];
static int WR_N;
static void read_wr_loss(const char *path) {
    Csv c;
    csv_open(&c, path);
    int ic = csv_col(&c, "color"), im = csv_col(&c, "move"), iw = csv_col(&c, "wr_loss");
    if (ic < 0 || im < 0 || iw < 0) die("%s has no wr_loss column", path);
    while (csv_next(&c)) {
        int m = atoi(csv_get(&c, im)), side = *csv_get(&c, ic) == 'W';
        if (m < 0) continue;
        if (m >= WR_N) {
            int old = WR_N;
            WR_N = m + 256;
            for (int s = 0; s < 2; s++) {
                WR[s] = realloc(WR[s], (size_t)WR_N * sizeof(double));
                if (!WR[s]) die("out of memory");
                for (int i = old; i < WR_N; i++) WR[s][i] = NAN;
            }
        }
        const char *v = csv_get(&c, iw);
        WR[side][m] = *v ? atof(v) : NAN;
    }
    csv_close(&c);
}

/* viewer_export's game file (window.GR_GAMES["<id>"] = {...};): moves (with "found" at the Tough Spots: the move
   lost under 2.5 % win rate) and the board */
static void add_game(Out *o, const char *path, char *id, size_t id_size) {
    size_t len;
    char *text = slurp(path, &len), *at = strstr(text, "\"] = ");
    if (!at) die("%s is not a game file", path);
    at += 5;
    yyjson_doc *d = json_at(at, len - (size_t)(at - text), path);
    yyjson_val *g = yyjson_doc_get_root(d), *moves = yyjson_obj_get(g, "moves"), *board = yyjson_obj_get(g, "board");
    snprintf(id, id_size, "%s", yyjson_get_str(yyjson_obj_get(g, "file")) ? yyjson_get_str(yyjson_obj_get(g, "file")) : "");
    yyjson_mut_obj_add_strcpy(o->doc, o->root, "file", id);
    yyjson_mut_val *out_moves = yyjson_mut_obj(o->doc);
    yyjson_mut_obj_add_val(o->doc, o->root, "moves", out_moves);
    for (int side = 0; side < 2; side++) {
        const char *color = side ? "W" : "B";
        yyjson_mut_val *list = yyjson_mut_arr(o->doc);
        yyjson_mut_obj_add(out_moves, yyjson_mut_strcpy(o->doc, color), list);
        yyjson_val *src = yyjson_obj_get(moves, color), *m;
        size_t i, n;
        yyjson_arr_foreach(src, i, n, m) {
            yyjson_mut_val *copy = yyjson_mut_obj(o->doc);
            yyjson_val *mk, *mv;
            size_t mi, mn;
            yyjson_obj_foreach(m, mi, mn, mk, mv) {
                if (kept(MOVE_KEEP, yyjson_get_str(mk))) yyjson_mut_obj_add(copy, yyjson_val_mut_copy(o->doc, mk), yyjson_val_mut_copy(o->doc, mv));
            }
            yyjson_val *perr = yyjson_obj_get(m, "p_err_9d");
            int number = (int)yyjson_get_int(yyjson_obj_get(m, "move"));
            if (yyjson_is_num(perr) && yyjson_get_num(perr) >= 0.5) {
                double v = number >= 0 && number < WR_N ? WR[side][number] : NAN;
                yyjson_mut_obj_add_int(o->doc, copy, "found", !isnan(v) && v < 0.025 ? 1 : 0);
            }
            yyjson_mut_arr_append(list, copy);
        }
    }
    if (board) yyjson_mut_obj_add_val(o->doc, o->root, "board", yyjson_val_mut_copy(o->doc, board));
    yyjson_doc_free(d);
    free(text);
}

/* viewer_export's rows (data/rows/r_*.js: Object.assign(window.GR_ROWS, {"<id>":[row, ...]});): rows[color][phase] */
static void add_rows(Out *o, const char *rows_dir, const char *id) {
    yyjson_mut_val *rows = yyjson_mut_obj(o->doc);
    yyjson_mut_obj_add_val(o->doc, o->root, "rows", rows);
    size_t n_files = 0;
    char **files = plat_glob(fmt("%s/r_*.js", rows_dir), &n_files);
    bool komi_set = false;
    for (size_t f = 0; f < n_files; f++) {
        size_t len;
        char *text = slurp(files[f], &len), *at = strstr(text, "Object.assign(window.GR_ROWS, ");
        if (at) {
            at += strlen("Object.assign(window.GR_ROWS, ");
            yyjson_doc *d = json_at(at, len - (size_t)(at - text), files[f]);
            yyjson_val *list = yyjson_obj_get(yyjson_doc_get_root(d), id), *row;
            size_t i, n;
            yyjson_arr_foreach(list, i, n, row) {
                const char *color = yyjson_get_str(yyjson_obj_get(row, "color")), *phase = yyjson_get_str(yyjson_obj_get(row, "phase"));
                if (!color || !phase) continue;
                yyjson_mut_val *out = yyjson_mut_obj(o->doc);
                yyjson_val *k, *v;
                size_t ki, kn;
                yyjson_obj_foreach(row, ki, kn, k, v) {
                    if (dropped(yyjson_get_str(k)) || !kept(ROW_KEEP, yyjson_get_str(k))) continue;
                    yyjson_mut_obj_add(out, yyjson_val_mut_copy(o->doc, k), yyjson_val_mut_copy(o->doc, v));
                }
                yyjson_mut_obj_add(side_obj(o, rows, color), yyjson_mut_strcpy(o->doc, phase), out);
                yyjson_val *komi = yyjson_obj_get(row, "komi");
                if (!komi_set && komi) {   /* as text, the way the page shows it */
                    char b[32];
                    if (yyjson_is_str(komi)) snprintf(b, sizeof b, "%s", yyjson_get_str(komi));
                    else snprintf(b, sizeof b, "%g", yyjson_get_num(komi));
                    yyjson_mut_obj_add_strcpy(o->doc, o->root, "komi", b);
                    komi_set = true;
                }
            }
            yyjson_doc_free(d);
        }
        free(text);
    }
    plat_glob_free(files);
}

/* the raw record: the game's header and KataGo's search of every position */
static void add_raw(Out *o, const char *raw_path, const char *id) {
    size_t len;
    char *text = slurp_gz(raw_path, &len);
    for (char *line = text; line && *line;) {
        char *end = strchr(line, '\n');
        size_t n = end ? (size_t)(end - line) : strlen(line);
        if (n > 2) {
            yyjson_doc *d = json_at(line, n, raw_path);
            yyjson_val *r = yyjson_doc_get_root(d);
            const char *file = yyjson_get_str(yyjson_obj_get(r, "file"));
            if (file && !strcmp(base_name(file), id)) {
                yyjson_val *info = yyjson_obj_get(r, "root");
                if (info) yyjson_mut_obj_add_val(o->doc, o->root, "info", yyjson_val_mut_copy(o->doc, info));
                yyjson_mut_val *evals = yyjson_mut_arr(o->doc);
                yyjson_mut_obj_add_val(o->doc, o->root, "evals", evals);
                size_t n_moves = yyjson_arr_size(yyjson_obj_get(r, "moves"));
                yyjson_val *engine = yyjson_obj_get(r, "engine");
                for (size_t turn = 0; turn <= n_moves; turn++) {
                    char key[24];
                    snprintf(key, sizeof key, "%zu", turn);
                    yyjson_val *e = yyjson_obj_get(engine, key), *root = yyjson_obj_get(e, "root");
                    if (!root) continue;
                    yyjson_mut_val *row = yyjson_mut_arr(o->doc), *top = yyjson_mut_arr(o->doc);
                    yyjson_mut_arr_add_int(o->doc, row, (int64_t)turn);
                    yyjson_mut_arr_add_real(o->doc, row, yyjson_get_num(yyjson_obj_get(root, "winrate")));
                    yyjson_mut_arr_add_real(o->doc, row, yyjson_get_num(yyjson_obj_get(root, "scoreLead")));
                    yyjson_mut_arr_add_int(o->doc, row, (int64_t)yyjson_get_num(yyjson_obj_get(root, "visits")));
                    /* the candidates, best first (KataGo's order) */
                    yyjson_val *list = yyjson_obj_get(e, "moves"), *best[EVAL_TOP];
                    size_t count = yyjson_arr_size(list);
                    int kept = 0;
                    for (int want = 0; kept < EVAL_TOP && (size_t)want < count; want++) {
                        yyjson_val *m;
                        size_t i, mn;
                        yyjson_arr_foreach(list, i, mn, m) {
                            if ((int)yyjson_get_int(yyjson_obj_get(m, "order")) == want) { best[kept++] = m; break; }
                        }
                    }
                    for (int k = 0; k < kept; k++) {
                        yyjson_mut_val *c = yyjson_mut_arr(o->doc);
                        yyjson_mut_arr_add_strcpy(o->doc, c, yyjson_get_str(yyjson_obj_get(best[k], "move")) ? yyjson_get_str(yyjson_obj_get(best[k], "move")) : "");
                        yyjson_mut_arr_add_int(o->doc, c, (int64_t)yyjson_get_num(yyjson_obj_get(best[k], "visits")));
                        yyjson_mut_arr_append(top, c);
                    }
                    yyjson_mut_arr_append(row, top);
                    yyjson_mut_arr_append(evals, row);
                }
                yyjson_doc_free(d);
                free(text);
                return;
            }
            yyjson_doc_free(d);
        }
        line = end ? end + 1 : NULL;
    }
    die("%s has no record of %s", raw_path, id);
}

int main(int argc, char **argv) {
    const char *katago = NULL, *model = NULL, *human = NULL, *config = NULL, *overrides = NULL, *raw_in = NULL, *save = NULL, *save_raw = NULL, *visits = "1000";
    const char *pos[2] = {NULL, NULL};
    int n_pos = 0;
    for (int i = 1; i < argc; i++) {
        const char **opt = !strcmp(argv[i], "--visits") ? &visits : !strcmp(argv[i], "--katago") ? &katago : !strcmp(argv[i], "--model") ? &model
                         : !strcmp(argv[i], "--human-model") ? &human : !strcmp(argv[i], "--config") ? &config
                         : !strcmp(argv[i], "--overrides") ? &overrides : !strcmp(argv[i], "--raw") ? &raw_in
                         : !strcmp(argv[i], "--save") ? &save : !strcmp(argv[i], "--save-raw") ? &save_raw : NULL;
        if (opt) { if (i + 1 >= argc) { fputs(USAGE, stderr); return 2; } *opt = argv[++i]; }
        else if (argv[i][0] == '-' && argv[i][1] == '-') { fputs(USAGE, stderr); return 2; }
        else if (n_pos < 2) pos[n_pos++] = argv[i];
        else { fputs(USAGE, stderr); return 2; }
    }
    if (n_pos != 2 || atoi(visits) < 1) { fputs(USAGE, stderr); return 2; }
    children_end_with_me();
    paths_init();

    if (save_raw && !save) { fputs(USAGE, stderr); return 2; }
    char out[PATH_MAX], sgf[PATH_MAX], raw[PATH_MAX + 32], saved[PATH_MAX] = "", saved_raw[PATH_MAX] = "";
    plat_mkdirs(pos[0]);
    absolute(pos[0], out, sizeof out);
    absolute(pos[1], sgf, sizeof sgf);
    if (save) absolute(save, saved, sizeof saved);
    if (save_raw) absolute(save_raw, saved_raw, sizeof saved_raw);
    if (!plat_is_dir(out)) die("cannot make the folder %s", out);
    if (!raw_in && !file_exists(sgf)) die("cannot read %s", sgf);
    if (raw_in) absolute(raw_in, raw, sizeof raw);
    else snprintf(raw, sizeof raw, "%s/raw.jsonl.gz", out);
    if (raw_in && !file_exists(raw)) die("cannot read %s", raw);
    /* KataGo's settings: paths made whole before the folder changes */
    static char full[4][PATH_MAX];
    const char *given[4] = {katago, model, human, config};
    static const char *const VAR[4] = {"GORANK_KATAGO", "GORANK_MODEL", "GORANK_HUMAN_MODEL", "GORANK_CONFIG"};
    for (int i = 0; i < 4; i++) {
        if (!given[i]) continue;
        absolute(given[i], full[i], sizeof full[i]);
        if (!file_exists(full[i])) die("cannot read %s", full[i]);
        plat_setenv(VAR[i], full[i]);
    }
    const char *ov = overrides ? overrides : getenv("GORANK_OVERRIDES");
    plat_setenv("GORANK_OVERRIDES", fmt("%s%sreportAnalysisWinratesAs=BLACK,logToStderr=false,logDir=%s,logAllResponses=true", ov && *ov ? ov : "",
                                        ov && *ov ? "," : "", LOG_DIR));
    if (chdir(out) != 0) die("cannot enter %s", out);   /* KataGo's own log folder lands here */
    snprintf(G_WORK, sizeof G_WORK, "%s", out);
    G_KEEP = true;

    Args a = {0};
    if (!raw_in) {
        stage("analyse");
        remove(raw);   /* analyse adds to a raw file that is there */
        if (file_exists(raw)) die("cannot replace %s: is another review of this game running?", raw);
        remove(work("analyse.log"));
        plat_rm_tree(work(LOG_DIR));
        args_addl(&a, tool("analyse"), work("features.csv"), sgf, "--profiles", PROFILES, "--visits", visits, "--skip", "0", "--sample", "0",
                  "--raw", raw, "--in-flight", "8", NULL);
        WATCHING = 1;
#ifdef _WIN32
        HANDLE watcher = CreateThread(NULL, 0, watch_main, NULL, 0, NULL);
#else
        pthread_t watcher;
        bool watched = pthread_create(&watcher, NULL, watch_main, NULL) == 0;
#endif
        int failed = plat_run_io(a.v, work("analyse.log"), work("analyse.log"));
        WATCHING = 0;
#ifdef _WIN32
        if (watcher) { WaitForSingleObject(watcher, 5000); CloseHandle(watcher); }
#else
        if (watched) pthread_join(watcher, NULL);
#endif
        if (failed) die("%s failed: see %s", a.v[0], work("analyse.log"));
        args_free(&a);
        plat_rm_tree(work(LOG_DIR));   /* every answer was logged for the count: large, and all of it is in the raw file */
    }
    struct stat st;
    if (stat(raw, &st) != 0 || st.st_size < 64) die("the game was not analysed (19x19 games with moves only): see %s", work("analyse.log"));

    stage("tables");   /* as kpmc_tables.sh */
    thresholds();
    char *log = work("tables.log"), *page = work("page");
    remove(log);
    plat_rm_tree(page);
    plat_mkdirs(page);
#define P(name) fmt("%s/%s", page, name)
    args_addl(&a, tool("ai_scores"), P("scores.csv"), raw, "--moves", P("moves.csv"), NULL); run(&a, log);
    args_addl(&a, tool("report"), P("report.csv"), P("moves.csv"), NULL); run(&a, log);
    args_addl(&a, tool("engine_rank"), P("engine_rank.csv"), raw, "--levels", P("levels.csv"), NULL); run(&a, log);
    args_addl(&a, tool("volatility"), P("volatility.csv"), raw, NULL); run(&a, log);
    args_addl(&a, tool("phase_quality"), P("quality.csv"), P("levels.csv"), NULL); run(&a, log);
    args_addl(&a, tool("viewer_export"), P("report.csv"), P("moves.csv"), "--levels", P("levels.csv"), "--measures",
              fmt("%s,%s", P("quality.csv"), P("volatility.csv")), "--out", P("data"), "--raw", raw, NULL);
    run(&a, log);

    stage("grade");
    remove(work("grades.csv"));
    remove(work("grade.log"));
    plat_rm_tree(work("grade"));
    args_addl(&a, grader_tool(), "--work", work("grade"), raw, NULL);
    run_to(&a, work("grades.csv"), work("grade.log"));

    stage("page");
    size_t n_games = 0;
    char **games = plat_glob(fmt("%s/games/*.js", P("data")), &n_games);
    if (n_games != 1) die("%zu games in %s (one expected): see %s", n_games, P("data"), log);
    Out o;
    o.doc = yyjson_mut_doc_new(NULL);
    o.root = yyjson_mut_obj(o.doc);
    yyjson_mut_doc_set_root(o.doc, o.root);
    yyjson_mut_obj_add_int(o.doc, o.root, "version", 1);
    yyjson_mut_obj_add_strcpy(o.doc, o.root, "grader", grader_name());
    yyjson_mut_obj_add_int(o.doc, o.root, "visits", atoi(visits));
    const char *net = getenv("GORANK_MODEL");
    yyjson_mut_obj_add_strcpy(o.doc, o.root, "network", net ? base_name(net) : "");
    char id[1024];
    read_wr_loss(P("moves.csv"));
    add_game(&o, games[0], id, sizeof id);
    add_rows(&o, fmt("%s/rows", P("data")), id);
    add_grades(&o, work("grades.csv"));
    add_levels(&o, P("levels.csv"));
    add_highlights(&o, id);
    add_raw(&o, raw, id);
    plat_glob_free(games);
#undef P
    char *final = save ? saved : work("review.json"), *part = fmt("%s.part", final);
    yyjson_write_err werr;
    if (!yyjson_mut_write_file(part, o.doc, 0, NULL, &werr)) die("cannot write %s: %s", part, werr.msg);
    remove(final);
    if (plat_rename(part, final) != 0) die("cannot write %s", final);
    if (save) {   /* OUT_DIR was only a place to work in */
        remove(fmt("%s.roots.json", raw));   /* a tool's note beside the analysis it read: not kept */
        if (save_raw && strcmp(raw, saved_raw) != 0) {
            remove(saved_raw);
            if (plat_rename(raw, saved_raw) != 0) die("cannot move the analysis to %s", saved_raw);
        }
        if (chdir("..") != 0) die("cannot leave %s", out);   /* a folder a program stands in cannot be removed */
        plat_rm_tree(out);
    }
    printf("done %s\n", final);
    fflush(stdout);
    return 0;
}
