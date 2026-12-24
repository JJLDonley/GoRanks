/* RC5-S-0QW: the base scale, quality curves without a network and without ranks (README.md). The whole game and each
 * phase, placed on the model's curves (src/rank_curves.c) and read as a grade between the levels (levels.csv).
 *   rc5-s-0qw [--work DIR] RAW... > grades.csv
 * Output: file,color,phase,rank,label,pm. A phase needs 20 of the side's moves in it, the endgame 10 (src/phases.h).
 * This model has no ± (an empty pm). With --work, DIR/places.csv keeps the places on the model's own scale. */
#define MODEL "RC5-S-0QW"
#include "../../src/common.h"

static const char USAGE[] = "usage: rc5-s-0qw [--work DIR] RAW... > grades.csv\n";
#define STRIDE "45"   /* the per-move table: index, phase, 35 signals, 8 cells a row */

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

/* rank_moves writes every move's signals of the sides (RANK_MOVES_DUMP): the model's input */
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

/* levels.csv: phase,level,place: where the average game of each level stands on the model's scale, rising with the
   level */
#define MAXL 40
static double LEVEL[4][MAXL][2];
static int NL[4];
static bool number(const char *s, double *x) { char *e; *x = strtod(s, &e); return e != s; }
static void load_levels(const char *path) {
    Csv c;
    csv_open(&c, path);
    while (csv_next(&c)) {
        double lv, pl;
        int p = c.n >= 3 ? phase_index(c.v[0]) : -1;
        if (p < 0 || !number(c.v[1], &lv) || !number(c.v[2], &pl) || NL[p] >= MAXL) continue;
        LEVEL[p][NL[p]][0] = lv; LEVEL[p][NL[p]][1] = pl; NL[p]++;
    }
    csv_close(&c);
    for (int p = 0; p < 4; p++) if (NL[p] < 2) die("%s: no levels for %s", path, PHASES[p]);
}
/* a place read between the levels: on the straight line between the two it lies between */
static double to_rank(int p, double x) {
    double (*l)[2] = LEVEL[p];
    if (x <= l[0][1]) return l[0][0];
    for (int k = 1; k < NL[p]; k++)
        if (x < l[k][1]) return l[k - 1][0] + (l[k][0] - l[k - 1][0]) * (x - l[k - 1][1]) / (l[k][1] - l[k - 1][1]);
    return l[NL[p] - 1][0];
}

int main(int argc, char **argv) {
    paths_init();
    argc = work_init(argc, argv);
    check_raws(argc - 1, argv + 1, USAGE);
    load_levels(model_file(MODEL, "levels.csv"));

    /* the scoring and the per-move table */
    score(SCORE_ALL, argc - 1, argv + 1);
    read_moves(work("moves.f32"), argc - 1, argv + 1);

    /* the table the model was built on: the phases by the length of the game, then the same mistake made again
       counted once; then the places on its curves */
    Args a = {0};
    args_addl(&a, tool("rank_phases"), work("moves_ph.f32"), work("moves.f32"), STRIDE, NULL);
    run(&a, work("phases.log"));
    args_addl(&a, tool("rank_repeats_zq"), work("moves_ph_rz.f32"), work("moves_ph.f32"), STRIDE, "--keep", "20,20,10", NULL);
    for (int i = 1; i < argc; i++) args_add(&a, argv[i]);
    run(&a, work("repeats.log"));
    args_addl(&a, tool("rank_curves"), "grade", model_file(MODEL, "model.json"), work("moves_ph_rz.f32"), STRIDE, work("places.csv"), NULL);
    run(&a, work("grade.log"));

    puts("file,color,phase,rank,label,pm");
    Csv c;
    csv_open(&c, work("places.csv"));   /* file,color,overall,opening,middle,end */
    while (csv_next(&c)) {
        if (c.n < 6) continue;
        for (int p = 0; p < 4; p++) {
            double x;
            char b[16];
            if (!*c.v[2 + p] || !number(c.v[2 + p], &x)) continue;
            double r = to_rank(p, x);
            printf("%s,%s,%s,%.2f,%s,\n", c.v[0], c.v[1], PHASES[p], r, rank_label(r, b));
        }
    }
    csv_close(&c);
    return 0;
}
