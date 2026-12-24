/* goranks: one command for one game. Analyses it with KataGo, grades it with every model, prints the grades.
 *
 *   goranks GAME.sgf [--out DIR] [--visits 1000] [--katago PROGRAM] [--model NETWORK] [--human-model NETWORK]
 *                    [--config ANALYSIS.cfg]
 *   goranks --raw RAW.jsonl.gz [--out DIR]          a game analysed before (DIR/raw.jsonl.gz of an earlier run)
 *
 * KataGo: the options, else the variables GORANK_KATAGO, GORANK_MODEL, GORANK_HUMAN_MODEL, GORANK_CONFIG.
 * DIR (default: the game's name with .goranks, in the current folder) gets:
 *   raw.jsonl.gz   KataGo's analysis of every move. Keep it: grading again needs no KataGo
 *   review.json    everything a game page shows (src/game_review.c)
 *   grades.csv     model,file,color,phase,rank,pm: every model's grades
 * and the same grades are printed as a table. A grade above 9d is written as its digits, 12 as AI.
 *
 * The work is done by the programs beside this one: game_review (analysis, tables, review) and one grader per model.
 * Build: make */
#include "common.h"

static const char USAGE[] = "usage: goranks GAME.sgf [--out DIR] [--visits 1000] [--katago PROGRAM] [--model NETWORK]\n"
                            "                        [--human-model NETWORK] [--config ANALYSIS.cfg]\n"
                            "       goranks --raw RAW.jsonl.gz [--out DIR]\n";
/* the models, in the order they are printed: the base scale first */
static const struct { const char *name, *grader; } MODELS[] = {{"RC5-S-0QW", "rc5-s-0qw"}, {"MS7-S-0QP", "ms7-s-0qp"}, {"CB1-J-000", "cb1-j-000"}};
enum { N_MODELS = sizeof MODELS / sizeof *MODELS, MAX_SIDES = 64 };

/* ---- the analysis and the review: game_review, its steps shown as they start ---- */
static void show_step(char *line) {
    static bool counting;
    long n;
    if (sscanf(line, "progress %ld", &n) == 1) { fprintf(stderr, "\r  %ld positions searched", n); counting = true; fflush(stderr); return; }
    if (counting) { fputc('\n', stderr); counting = false; }
    if (!strcmp(line, "stage analyse")) fputs("KataGo is analysing the game ...\n", stderr);
    else if (!strcmp(line, "stage tables")) fputs("Making the tables ...\n", stderr);
    else if (!strcmp(line, "stage grade")) fputs("Grading ...\n", stderr);
}
static void feed(char *buf, long n, char *line, size_t *len) {
    for (long i = 0; i < n; i++) {
        if (buf[i] == '\n') { line[*len] = 0; show_step(line); *len = 0; }
        else if (buf[i] != '\r' && *len < 1022) line[(*len)++] = buf[i];
    }
}
static void review(Args *a, const char *log, const char *made) {
    PlatProc *p = plat_proc_start(a->v, log);
    if (!p) die("cannot start %s", a->v[0]);
    char buf[4096], line[1024];
    size_t len = 0;
    for (;;) {
        long n = plat_proc_read(p, buf, sizeof buf);
        if (n > 0) { feed(buf, n, line, &len); continue; }
        if (n < 0 || !plat_proc_alive(p)) break;
        plat_sleep_ms(100);
    }
    for (long n; (n = plat_proc_read(p, buf, sizeof buf)) > 0;) feed(buf, n, line, &len);   /* what it wrote last */
    line[len] = 0;
    show_step(line);
    plat_proc_end(p, 5000);
    args_free(a);
    if (!file_exists(made)) {
        fprintf(stderr, "error: the game could not be reviewed. The last lines of %s:\n", log);
        FILE *f = fopen(log, "rb");
        if (f) {   /* the reason is at the end of the log: the last 2000 bytes */
            char tail[2001];
            fseek(f, 0, SEEK_END);
            long size = ftell(f);
            fseek(f, size > 2000 ? size - 2000 : 0, SEEK_SET);
            size_t n = fread(tail, 1, 2000, f);
            tail[n] = 0;
            fputs(tail, stderr);
            fclose(f);
        }
        exit(1);
    }
}

/* ---- the grades ---- */
typedef struct { char side[1024]; double rank[N_MODELS][4], pm[N_MODELS][4]; } Side;   /* side: "file,color" */
static Side SIDES[MAX_SIDES];
static int N_SIDES;

static int side_of(const char *file, const char *color) {
    char key[1024];
    snprintf(key, sizeof key, "%s,%s", file, color);
    for (int s = 0; s < N_SIDES; s++) if (!strcmp(SIDES[s].side, key)) return s;
    if (N_SIDES == MAX_SIDES) die("too many games in one analysis file");
    Side *s = &SIDES[N_SIDES];
    snprintf(s->side, sizeof s->side, "%s", key);
    for (int m = 0; m < N_MODELS; m++) for (int p = 0; p < 4; p++) s->rank[m][p] = s->pm[m][p] = NAN;
    return N_SIDES++;
}
static void read_grades(int m, const char *path) {   /* a grader's output: file,color,phase,rank,label,pm */
    Csv c;
    csv_open(&c, path);
    while (csv_next(&c)) {
        int p = c.n >= 4 ? phase_index(c.v[2]) : -1;
        if (p < 0 || !*c.v[3]) continue;
        Side *s = &SIDES[side_of(c.v[0], c.v[1])];
        s->rank[m][p] = atof(c.v[3]);
        if (c.n >= 6 && *c.v[5]) s->pm[m][p] = atof(c.v[5]);
    }
    csv_close(&c);
}
/* a grade as it is shown: one decimal; 12 is AI */
static const char *shown(double r, char *buf, size_t size) {
    if (isnan(r)) return "-";
    if (r >= 11.95) return "AI";
    snprintf(buf, size, "%.1f", r);
    return buf;
}

int main(int argc, char **argv) {
    paths_init();
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);   /* the ± sign */
#endif
    const char *game = NULL, *raw = NULL, *out = NULL, *visits = "1000";
    Args pass = {0};   /* KataGo's options, handed to game_review as they are */
    for (int i = 1; i < argc; i++) {
        const char **opt = !strcmp(argv[i], "--raw") ? &raw : !strcmp(argv[i], "--out") ? &out : !strcmp(argv[i], "--visits") ? &visits : NULL;
        bool katago = !strcmp(argv[i], "--katago") || !strcmp(argv[i], "--model") || !strcmp(argv[i], "--human-model") || !strcmp(argv[i], "--config");
        if (opt || katago) {
            if (i + 1 >= argc) { fputs(USAGE, stderr); return 2; }
            if (opt) *opt = argv[++i];
            else { args_add(&pass, argv[i]); args_add(&pass, argv[++i]); }
        } else if (argv[i][0] == '-' && argv[i][1] == '-') { fputs(USAGE, stderr); return 2; }
        else if (!game) game = argv[i];
        else { fputs(USAGE, stderr); return 2; }
    }
    if (!game == !raw) { fputs(USAGE, stderr); return 2; }   /* one of the two */
    const char *from = game ? game : raw;
    if (!file_exists(from)) die("cannot read %s", from);

    /* the folder everything is written to */
    char dir[PATH_MAX];
    if (out) snprintf(dir, sizeof dir, "%s", out);
    else {
        const char *base = from;
        for (const char *s = from; *s; s++) if (*s == '/' || *s == '\\') base = s + 1;
        int len = (int)strcspn(base, ".");
        snprintf(dir, sizeof dir, "%.*s.goranks", len ? len : (int)strlen(base), base);
    }
    plat_mkdirs(dir);
    if (!plat_is_dir(dir)) die("cannot make the folder %s", dir);
    /* whole paths: the programs started below work in folders of their own */
    char whole[PATH_MAX], whole_from[PATH_MAX];
    if (plat_realpath(dir, whole, sizeof whole)) snprintf(dir, sizeof dir, "%s", whole);
    if (plat_realpath(from, whole_from, sizeof whole_from)) { from = whole_from; if (game) game = from; else raw = from; }
    char *work_dir = strdup(fmt("%s/work", dir)), *review_json = strdup(fmt("%s/review.json", dir));
    char *kept_raw = strdup(game ? fmt("%s/raw.jsonl.gz", dir) : raw), *log = strdup(fmt("%s/goranks.log", dir));
    remove(review_json);
    remove(log);

    /* 1. the analysis (unless it was made before) and the review */
    Args a = {0};
    args_addl(&a, tool("game_review"), work_dir, game ? game : "-", "--visits", visits, "--save", review_json, NULL);
    if (game) args_addl(&a, "--save-raw", kept_raw, NULL);
    else args_addl(&a, "--raw", raw, NULL);
    for (int i = 0; i < pass.n; i++) args_add(&a, pass.v[i]);
    review(&a, log, review_json);

    /* 2. every model's grades of that analysis */
    for (int m = 0; m < N_MODELS; m++) {
        char *csv = strdup(fmt("%s/%s.csv", dir, MODELS[m].grader));
        remove(csv);
        char *call[] = {strdup(tool(MODELS[m].grader)), kept_raw, NULL};
        if (plat_run_io(call, csv, log) != 0) die("%s failed: see %s", MODELS[m].name, log);
        read_grades(m, csv);
        remove(csv);
    }

    /* 3. grades.csv and the table */
    char *all = strdup(fmt("%s/grades.csv", dir));
    FILE *f = fopen(all, "wb");
    if (!f) die("cannot write %s", all);
    fputs("model,file,color,phase,rank,pm\n", f);
    for (int s = 0; s < N_SIDES; s++)
        for (int m = 0; m < N_MODELS; m++)
            for (int p = 0; p < 4; p++) {
                if (isnan(SIDES[s].rank[m][p])) continue;
                fprintf(f, "%s,%s,%s,%.2f,", MODELS[m].name, SIDES[s].side, PHASES[p], SIDES[s].rank[m][p]);
                if (!isnan(SIDES[s].pm[m][p])) fprintf(f, "%.2f", SIDES[s].pm[m][p]);
                fputc('\n', f);
            }
    fclose(f);

    for (int s = 0; s < N_SIDES; s++) {
        char file[sizeof SIDES[s].side];
        strcpy(file, SIDES[s].side);
        char *color = strrchr(file, ',');
        *color++ = 0;
        printf("\n%s, %s\n", file, *color == 'B' ? "Black" : "White");
        printf("  %-10s %12s %12s %12s %12s\n", "", "overall", "opening", "middle", "endgame");
        for (int m = 0; m < N_MODELS; m++) {
            printf("  %-10s", MODELS[m].name);
            for (int p = 0; p < 4; p++) {
                char grade[16], cell[48];
                double pm = SIDES[s].pm[m][p];
                if (isnan(pm)) snprintf(cell, sizeof cell, "%s      ", shown(SIDES[s].rank[m][p], grade, sizeof grade));
                else snprintf(cell, sizeof cell, "%s \xC2\xB1%.1f ", shown(SIDES[s].rank[m][p], grade, sizeof grade), pm);
                /* the ± sign is two bytes and one column wide */
                printf(" %*s", isnan(pm) ? 12 : 13, cell);
            }
            putchar('\n');
        }
    }
    printf("\nGrades: −14 (15 kyu) … 0 (1 kyu), 1 … 9 (dan), 10 and 11 (professional games), AI. Saved in %s\n", dir);
    return 0;
}
