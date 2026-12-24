/* CB1-J-000: two models joined by phase, always run together. Nothing is trained here.
 *   opening, middle : MC2-C-040        (mc2.bin, with its ± per band, pm.json)
 *   endgame         : MS4-M-0QW (wr.bin), on the moves under the repeated-mistake rule (rank_repeats), read as a rank by end.json
 *   overall         : 20 % opening + 40 % middle + 40 % endgame of the three grades as printed; without an endgame grade,
 *                     1/3 opening + 2/3 middle
 *   cb1-j-000 [--work DIR] RAW... > grades.csv
 * Output: file,color,phase,rank,label,pm. A phase needs 20+ of the side's moves in it. The endgame and the overall have no ± yet
 * (an empty pm). See README.md. */
#define MODEL "CB1-J-000"
#include "../../src/common.h"

static const char USAGE[] = "usage: cb1-j-000 [--work DIR] RAW... > grades.csv\n";
#define STRIDE "45"   /* the graders' per-move table: index, phase, 35 signals, 8 cells a row */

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

/* rank_moves writes every move's signals of the sides (RANK_MOVES_DUMP): both models' input */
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

static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot read %s", path);
    static char text[1 << 16];
    size_t n = fread(text, 1, sizeof text - 1, f);
    fclose(f);
    text[n] = 0;
    return text;
}

/* MC2-C-040's ± per band of the grade: {"opening": {"pm": [a, b, c, d]}, ...} */
static double PM[4][4];
static int band(double r) { return r <= 0 ? 0 : r <= 6 ? 1 : r <= 9 ? 2 : 3; }
static void load_pm(const char *path) {
    char *text = read_text(path);
    for (int p = 0; p < 4; p++) {
        char key[32];
        snprintf(key, sizeof key, "\"%s\"", PHASES[p]);
        char *s = strstr(text, key);
        if (!s || !(s = strstr(s, "\"pm\"")) || !(s = strchr(s, '['))) die("%s: no ± for %s", path, PHASES[p]);
        for (int b = 0; b < 4; b++) PM[p][b] = strtod(s + 1, &s);
    }
}

/* MS4-M-0QW's endgame grade -> rank: {"rank": [...], "mean": [...]}, straight lines between the points */
static double END_RANK[64], END_MEAN[64];
static int END_N;
static int load_list(const char *text, const char *key, double *out, const char *path) {
    const char *s = strstr(text, key);
    if (!s || !(s = strchr(s, '['))) die("%s: no %s", path, key);
    int n = 0;
    for (s++; n < 64;) {
        char *e;
        double v = strtod(s, &e);
        if (e == s) break;
        out[n++] = v;
        s = e;
        while (*s == ',' || *s == ' ' || *s == '\n' || *s == '\r' || *s == '\t') s++;
    }
    return n;
}
static void load_end(const char *path) {
    char *text = read_text(path);
    END_N = load_list(text, "\"rank\"", END_RANK, path);
    if (END_N < 2 || load_list(text, "\"mean\"", END_MEAN, path) != END_N) die("%s: the rank and mean lists do not match", path);
}
static double end_rank(double x) {
    const double *m = END_MEAN, *k = END_RANK;
    if (isnan(x)) return NAN;
    if (x <= m[0]) return k[0];
    for (int i = 1; i < END_N; i++)
        if (x < m[i]) return m[i] == m[i - 1] ? k[i] : k[i - 1] + (k[i] - k[i - 1]) * (x - m[i - 1]) / (m[i] - m[i - 1]);
    return k[END_N - 1];
}

/* a grade as it is printed (2 decimals): what the overall is made of, so that it can be checked from the output */
static double printed(double r) {
    char b[64];
    snprintf(b, sizeof b, "%.2f", r);
    return strtod(b, NULL);
}
static void row(const char *side, const char *phase, double r, double pm) {
    char b[16];
    if (isnan(r)) return;
    printf("%s,%s,%.2f,%s,", side, phase, r, rank_label(r, b));
    if (!isnan(pm)) printf("%.2f", pm);
    putchar('\n');
}

int main(int argc, char **argv) {
    paths_init();
    argc = work_init(argc, argv);
    check_raws(argc - 1, argv + 1, USAGE);
    load_pm(model_file(MODEL, "pm.json"));
    load_end(model_file(MODEL, "end.json"));

    /* the scoring and the per-move table both models read */
    score(SCORE_ALL, argc - 1, argv + 1);
    read_moves(work("moves.f32"), argc - 1, argv + 1);

    /* MC2-C-040 */
    Args a = {0};
    args_addl(&a, tool("rank_mc2"), model_file(MODEL, "mc2.bin"), "--apply", NULL);
    add_tables(&a);
    args_addl(&a, "--moves", work("moves.f32"), "--grade", work("grmm.csv"), NULL);
    run(&a, work("grade.log"));

    /* MS4-M-0QW, on the moves under the repeated-mistake rule */
    args_addl(&a, tool("rank_repeats"), work("moves_r2.f32"), work("moves.f32"), STRIDE, NULL);
    for (int i = 1; i < argc; i++) args_add(&a, argv[i]);
    args_addl(&a, "--table", work("repeats.tsv"), NULL);
    run(&a, work("repeats.log"));
    args_addl(&a, tool("rank_wr"), "grade", model_file(MODEL, "wr.bin"), work("moves_r2.f32"), STRIDE, work("wr.csv"), NULL);
    run(&a, work("wr.log"));

    /* the sides in MC2's order; g[side]: opening, middle, endgame */
    Keys sides = {0};
    double (*g)[3] = NULL;
    int cap = 0;
    Csv c;
    csv_open(&c, work("grmm.csv"));
    while (csv_next(&c)) {
        if (c.n < 4) continue;
        char key[1024];
        snprintf(key, sizeof key, "%s,%s", c.v[0], c.v[1]);
        int s = keys_find(&sides, key, true);
        if (s >= cap) {
            int old = cap;
            cap = cap ? cap * 2 : 64;
            while (cap <= s) cap *= 2;
            g = realloc(g, (size_t)cap * sizeof *g);
            if (!g) die("out of memory");
            for (int i = old; i < cap; i++) g[i][0] = g[i][1] = g[i][2] = NAN;
        }
        int p = phase_index(c.v[2]);
        if ((p == 1 || p == 2) && *c.v[3]) g[s][p - 1] = atof(c.v[3]);
    }
    csv_close(&c);
    csv_open(&c, work("wr.csv"));   /* file,color,overall,opening,middle,end */
    while (csv_next(&c)) {
        if (c.n < 6 || !*c.v[5]) continue;
        char key[1024];
        snprintf(key, sizeof key, "%s,%s", c.v[0], c.v[1]);
        int s = keys_find(&sides, key, false);
        if (s >= 0 && s < cap) g[s][2] = end_rank(atof(c.v[5]));
    }
    csv_close(&c);

    puts("file,color,phase,rank,label,pm");
    for (int s = 0; s < sides.n; s++) {
        double o = g[s][0], m = g[s][1], e = g[s][2], all = NAN;
        if (!isnan(o) && !isnan(m))
            all = isnan(e) ? printed(o) / 3 + 2 * printed(m) / 3 : 0.2 * printed(o) + 0.4 * printed(m) + 0.4 * printed(e);
        row(sides.keys[s], "overall", all, NAN);
        row(sides.keys[s], "opening", o, isnan(o) ? NAN : PM[1][band(o)]);
        row(sides.keys[s], "middle", m, isnan(m) ? NAN : PM[2][band(m)]);
        row(sides.keys[s], "end", e, NAN);
    }
    return 0;
}
