/* phase_quality: each player's mean move quality over the whole game and per phase, for the viewer's tables.
 * The same file as the earlier Python version (archived), byte for byte.
 *
 *   phase_quality OUT.csv LEVELS.csv...
 *
 * LEVELS.csv: engine_rank's per-move levels (file, color, move, level), one or many files, read as a stream.
 * OUT.csv: file, color, phase, move_quality_raw: first one "overall" row per player, then the opening (moves 1-60),
 * middle (61-150) and end (151+) rows of every player with at least 5 moves in that phase, in the order the phases
 * first appear in the input. A level below -14 counts as -14.
 * Build: cc -O2 -std=c17 -o phase_quality phase_quality.c -lm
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

#define PHASES 3
static const char *PHASE_NAMES[PHASES] = {"opening", "middle", "end"};

typedef struct { f64 sum, comp; i64 n, seq; } Mean;   /* summed as Python's sum(): compensated (Neumaier) */
typedef struct { char *file, *color; Mean whole, phase[PHASES]; } Player;
typedef struct { i32 player, phase; i64 seq; } Entry;

static Player *players;
static i32 n_players, cap_players, *slots;
static u64 n_slots;
static i64 next_seq;

static void die(const char *what, const char *detail) {
    fprintf(stderr, "phase_quality: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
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

static u64 hash_key(const char *file, const char *color) {
    u64 h = 1469598103934665603ULL;
    for (; *file; file++) h = (h ^ (unsigned char)*file) * 1099511628211ULL;
    h = (h ^ 0xFF) * 1099511628211ULL;
    for (; *color; color++) h = (h ^ (unsigned char)*color) * 1099511628211ULL;
    return h;
}

static i32 find_player(const char *file, const char *color) {
    if ((u64)n_players * 2 >= n_slots) {
        n_slots = n_slots ? n_slots * 2 : 1 << 16;
        slots = xrealloc(slots, n_slots * sizeof *slots);
        for (u64 k = 0; k < n_slots; k++) slots[k] = -1;
        for (i32 k = 0; k < n_players; k++) {
            u64 at = hash_key(players[k].file, players[k].color) & (n_slots - 1);
            while (slots[at] >= 0) at = (at + 1) & (n_slots - 1);
            slots[at] = k;
        }
    }
    u64 at = hash_key(file, color) & (n_slots - 1);
    while (slots[at] >= 0) {
        const Player *p = &players[slots[at]];
        if (strcmp(p->file, file) == 0 && strcmp(p->color, color) == 0) return slots[at];
        at = (at + 1) & (n_slots - 1);
    }
    if (n_players == cap_players) {
        cap_players = cap_players ? cap_players * 2 : 4096;
        players = xrealloc(players, (size_t)cap_players * sizeof *players);
    }
    memset(&players[n_players], 0, sizeof *players);
    players[n_players].file = xstrdup(file);
    players[n_players].color = xstrdup(color);
    slots[at] = n_players;
    return n_players++;
}

static void mean_add(Mean *m, f64 x) {
    if (!m->n++) { m->sum = 0.0 + x; m->seq = next_seq++; return; }
    f64 t = m->sum + x;
    m->comp += fabs(m->sum) >= fabs(x) ? (m->sum - t) + x : (x - t) + m->sum;
    m->sum = t;
}

static f64 mean_of(const Mean *m) {
    f64 sum = m->sum;
    if (m->comp != 0.0 && isfinite(m->comp)) sum += m->comp;
    return sum / (f64)m->n;
}

static void load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) die("cannot open", path);
    static char line[1 << 16];
    i32 col_file = -1, col_color = -1, col_move = -1, col_level = -1;
    bool header = true;
    while (fgets(line, sizeof line, f)) {
        size_t len = strlen(line);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        char *field[16];
        i32 n = 0;
        for (char *s = line; n < 16;) {
            field[n++] = s;
            char *comma = strchr(s, ',');
            if (!comma) break;
            *comma = 0;
            s = comma + 1;
        }
        if (header) {
            header = false;
            for (i32 k = 0; k < n; k++) {
                const char *name = field[k];
                if (k == 0 && (unsigned char)name[0] == 0xEF) name += 3;   /* a byte-order mark */
                if (strcmp(name, "file") == 0) col_file = k;
                else if (strcmp(name, "color") == 0) col_color = k;
                else if (strcmp(name, "move") == 0) col_move = k;
                else if (strcmp(name, "level") == 0) col_level = k;
            }
            if (col_file < 0 || col_color < 0 || col_move < 0 || col_level < 0) die("not a levels table", path);
            continue;
        }
        if (n <= col_file || n <= col_color || n <= col_move || n <= col_level) die("short row in", path);
        i64 move = strtol(field[col_move], NULL, 10);
        f64 level = strtod(field[col_level], NULL);
        if (level < -14.0) level = -14.0;
        i32 at = find_player(field[col_file], field[col_color]);   /* first: adding a player may move the array */
        Player *p = &players[at];
        i32 phase = move >= 1 && move <= 60 ? 0 : move >= 61 && move <= 150 ? 1 : move >= 151 ? 2 : -1;
        if (phase >= 0) mean_add(&p->phase[phase], level);
        mean_add(&p->whole, level);
    }
    fclose(f);
}

static int compare_entries(const void *a, const void *b) {
    i64 x = ((const Entry *)a)->seq, y = ((const Entry *)b)->seq;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fputs("usage: phase_quality OUT.csv LEVELS.csv...\n", stderr);
        return 2;
    }
    for (i32 k = 2; k < argc; k++) load(argv[k]);
    FILE *f = fopen(argv[1], "wb");
    if (!f) die("cannot write", argv[1]);
    static char buffer[1 << 20];
    setvbuf(f, buffer, _IOFBF, sizeof buffer);
    fputs("file,color,phase,move_quality_raw\r\n", f);
    Entry *entries = xrealloc(NULL, (size_t)n_players * PHASES * sizeof *entries);
    i32 n_entries = 0;
    for (i32 k = 0; k < n_players; k++) {
        const Player *p = &players[k];
        fprintf(f, "%s,%s,overall,%.2f\r\n", p->file, p->color, mean_of(&p->whole));
        for (i32 ph = 0; ph < PHASES; ph++)
            if (p->phase[ph].n >= 5) entries[n_entries++] = (Entry){k, ph, p->phase[ph].seq};
    }
    qsort(entries, (size_t)n_entries, sizeof *entries, compare_entries);
    for (i32 k = 0; k < n_entries; k++) {
        const Player *p = &players[entries[k].player];
        fprintf(f, "%s,%s,%s,%.2f\r\n", p->file, p->color, PHASE_NAMES[entries[k].phase],
                mean_of(&p->phase[entries[k].phase]));
    }
    fclose(f);
    printf("move quality per phase -> %s\n", argv[1]);
    return 0;
}
