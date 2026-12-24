/* MS7-S-0QP: the self-learning scale that learns and grades by stretches (src/rank_stretch.c). The whole game and each
 * phase, read as rank numbers between the bars of the levels (bars.csv), with a ± from the spread of the game's own stretches.
 *   ms7-s-0qp [--work DIR] RAW... > grades.csv
 * Output: file,color,phase,rank,label,pm. A phase needs 20+ of the side's moves in it.
 *   ms7-s-0qp --work DIR --stretches STRETCHES.csv > stretches.csv
 * The stretches of a game graded before in DIR (file,color,from,to: a player's own moves in a row, by move number).
 * A stretch is graded the way a phase is: from every stretch inside it (rank_stretch_g group), and read between the
 * bars of runs of its own length around its own phase (stretch_bars.csv), so the whole opening as a stretch gets the
 * opening's place. Output: file,color,from,to,moves,rank. */
#define MODEL "MS7-S-0QP"
#include "../../src/common.h"

static const char USAGE[] = "usage: ms7-s-0qp [--work DIR] RAW... > grades.csv\n"
                            "       ms7-s-0qp --work DIR --stretches STRETCHES.csv > stretches.csv\n";

/* every side in the scored games: file,color (from ai_scores' table) */
static void write_sides(const char *path) {
    Csv c;
    csv_open(&c, work("scores.csv"));
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot write %s", path);
    fputs("file,color\n", f);
    while (csv_next(&c)) fprintf(f, "%s,%s\n", c.v[0], c.v[1]);
    fclose(f);
    csv_close(&c);
}
/* rank_moves writes every move's signals of the sides (RANK_MOVES_DUMP): the model's input, 45 values a move */
static void read_moves(const char *dump, int n_raw, char **raws) {
    write_sides(work("sides.csv"));
    FILE *f = fopen(work("no_labels.csv"), "wb");
    if (!f) die("cannot write the work folder");
    fputs("file,color,declared\n", f);
    fclose(f);
    plat_setenv("RANK_MOVES_DUMP", dump);
    plat_setenv("RANK_MOVES_DUMP_ONLY", "1");
    Args a = {0};
    args_addl(&a, tool("rank_moves"), work("rm"), work("no_labels.csv"), work("report.csv"), "--test", work("sides.csv"), NULL);
    for (int i = 0; i < n_raw; i++) args_add(&a, raws[i]);
    run(&a, work("rm.log"));
}

/* bars.csv: phase,level,place: where the typical game of each level stands on the model's own scale, rising with the level */
#define MAXB 40
static double BAR[4][MAXB][2];
static int NB[4];
static bool number(const char *s, double *x) { char *e; *x = strtod(s, &e); return e != s; }
static void load_bars(const char *path) {
    Csv c;
    csv_open(&c, path);
    while (csv_next(&c)) {
        double lv, pl;
        int p = c.n >= 3 ? phase_index(c.v[0]) : -1;
        if (p < 0 || !number(c.v[1], &lv) || !number(c.v[2], &pl) || NB[p] >= MAXB) continue;
        BAR[p][NB[p]][0] = lv; BAR[p][NB[p]][1] = pl; NB[p]++;
    }
    csv_close(&c);
    for (int p = 0; p < 4; p++) if (NB[p] < 2) die("%s: no bars for %s", path, PHASES[p]);
}
/* a place read between the bars */
static double read_bars(double (*b)[2], int n, double x) {
    if (x <= b[0][1]) return b[0][0];
    for (int k = 1; k < n; k++) {
        if (x >= b[k][1] || b[k][1] == b[k - 1][1]) continue;
        return b[k - 1][0] + (b[k][0] - b[k - 1][0]) * (x - b[k - 1][1]) / (b[k][1] - b[k - 1][1]);
    }
    return b[n - 1][0];
}
static double to_rank(int p, double x) { return read_bars(BAR[p], NB[p], x); }

/* stretch_bars.csv: phase (0 opening, 1 middle, 2 end),moves,level,place: where a run of that many moves, around that phase,
 * of the typical game of each level stands; rising with the level */
#define MAXL 24
static double SBAR[3][MAXL][MAXB][2];
static int SNB[3][MAXL], SLEN[MAXL], NLEN;
static void load_stretch_bars(const char *path) {
    Csv c;
    csv_open(&c, path);
    while (csv_next(&c)) {
        double ph, len, lv, pl;
        if (c.n < 4 || !number(c.v[0], &ph) || !number(c.v[1], &len) || !number(c.v[2], &lv) || !number(c.v[3], &pl) || ph < 0 || ph > 2) continue;
        int k = 0;
        while (k < NLEN && SLEN[k] != (int)len) k++;
        if (k == NLEN) { if (NLEN == MAXL) continue; SLEN[NLEN++] = (int)len; }   /* the file lists the lengths rising */
        int p = (int)ph;
        if (SNB[p][k] >= MAXB) continue;
        SBAR[p][k][SNB[p][k]][0] = lv; SBAR[p][k][SNB[p][k]][1] = pl; SNB[p][k]++;
    }
    csv_close(&c);
    if (NLEN < 2) die("%s: no bars", path);
    for (int p = 0; p < 3; p++) if (SNB[p][0] < 2) die("%s: no bars for phase %d", path, p);   /* the longest runs do not fit around every phase */
}
/* a run of n moves around phase p: read on the bars of the two nearest lengths */
static double stretch_rank(int p, int n, double x) {
    int k = 0;
    while (k + 1 < NLEN && SNB[p][k + 1] >= 2 && SLEN[k + 1] <= n) k++;
    double a = read_bars(SBAR[p][k], SNB[p][k], x);
    if (n <= SLEN[k] || k + 1 == NLEN || SNB[p][k + 1] < 2) return a;
    double b = read_bars(SBAR[p][k + 1], SNB[p][k + 1], x);
    return a + (b - a) * (n - SLEN[k]) / (double)(SLEN[k + 1] - SLEN[k]);
}

/* the stretches behind a side's grade (rank_stretch cuts): their spread gives the ± */
typedef struct { char *side; int from; double place; } Cut;
static Cut *CUTS;
static int NCUT;
static void load_cuts(const char *path) {
    Csv c;
    csv_open(&c, path);
    int cap = 0;
    while (csv_next(&c)) {
        double pl;
        if (c.n < 6 || !number(c.v[5], &pl)) continue;
        if (NCUT == cap) { cap = cap ? 2 * cap : 256; CUTS = realloc(CUTS, cap * sizeof *CUTS); if (!CUTS) die("no memory"); }
        CUTS[NCUT].side = strdup(fmt("%s,%s", c.v[0], c.v[1]));
        CUTS[NCUT].from = atoi(c.v[2]);
        CUTS[NCUT].place = pl;
        NCUT++;
    }
    csv_close(&c);
}
/* how far the average of a side's stretches is known: their spread over the root of their number. p 0: all of them */
static double spread(const char *side, int p) {
    double s = 0, ss = 0;
    int n = 0;
    for (int i = 0; i < NCUT; i++) {
        if (strcmp(CUTS[i].side, side) != 0) continue;
        int ph = CUTS[i].from <= 60 ? 1 : CUTS[i].from <= 150 ? 2 : 3;
        if (p && ph != p) continue;
        double r = to_rank(p, CUTS[i].place);
        s += r; ss += r * r; n++;
    }
    if (n < 2) return NAN;
    double v = (ss - s * s / n) / (n - 1);
    return sqrt((v > 0 ? v : 0) / n);
}

/* the level a grade has earned: the bar it has reached (9.7 is 9d, 10.0 is pro) */
static const char *earned(double r, char buf[16]) {
    int k = (int)floor(r + 1e-9);
    if (k >= 12) return "AI";
    if (k == 11) return "top pro";
    if (k == 10) return "pro";
    if (k >= 1) snprintf(buf, 16, "%dd", k);
    else snprintf(buf, 16, "%dk", 1 - k);
    return buf;
}

int main(int argc, char **argv) {
    paths_init();
    argc = work_init(argc, argv);
    if (argc == 3 && strcmp(argv[1], "--stretches") == 0) {
        if (!file_exists(work("moves.f32")) || !file_exists(argv[2])) die("--stretches needs the work folder of a graded game and a list");
        load_stretch_bars(model_file(MODEL, "stretch_bars.csv"));
        Args s = {0};
        args_addl(&s, tool("rank_stretch_g"), "group", model_file(MODEL, "model.bin"), work("moves.f32"), "45", argv[2], work("stretch_places.csv"), NULL);
        run(&s, work("stretch.log"));
        puts("file,color,from,to,moves,rank");
        Csv t;
        csv_open(&t, work("stretch_places.csv"));
        while (csv_next(&t)) {
            double x;
            int ph = t.n >= 7 ? atoi(t.v[5]) : -1, moves = t.n >= 7 ? atoi(t.v[4]) : 0;
            if (ph < 0 || ph > 2 || moves < 1 || !number(t.v[6], &x)) continue;
            printf("%s,%s,%s,%s,%s,%.2f\n", t.v[0], t.v[1], t.v[2], t.v[3], t.v[4], stretch_rank(ph, moves, x));
        }
        csv_close(&t);
        return 0;
    }
    check_raws(argc - 1, argv + 1, USAGE);
    load_bars(model_file(MODEL, "bars.csv"));
    score(SCORE_ALL, argc - 1, argv + 1);
    read_moves(work("moves.f32"), argc - 1, argv + 1);
    Args a = {0};
    args_addl(&a, tool("rank_stretch"), "grade", model_file(MODEL, "model.bin"), work("moves.f32"), "45", work("places.csv"), NULL);
    run(&a, work("grade.log"));
    args_addl(&a, tool("rank_stretch"), "cuts", model_file(MODEL, "model.bin"), work("moves.f32"), "45", work("cuts.csv"), NULL);
    run(&a, work("grade.log"));
    load_cuts(work("cuts.csv"));

    puts("file,color,phase,rank,label,pm");
    Csv c;
    csv_open(&c, work("places.csv"));
    while (csv_next(&c)) {
        if (c.n < 3) continue;
        char *side = strdup(fmt("%s,%s", c.v[0], c.v[1]));
        double all = spread(side, 0);
        for (int p = 0; p < 4 && 2 + p < c.n; p++) {
            double x;
            if (!*c.v[2 + p] || !number(c.v[2 + p], &x)) continue;
            double pm = p ? spread(side, p) : all;
            if (isnan(pm)) pm = all;
            char b[16];
            double r = to_rank(p, x);
            printf("%s,%s,%s,%.2f,%s,%.2f\n", c.v[0], c.v[1], PHASES[p], r, earned(r, b), isnan(pm) ? 0 : pm);
        }
        free(side);
    }
    csv_close(&c);
    return 0;
}
