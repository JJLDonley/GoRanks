/* rank_mc2s: MC2-S-040. MC2-C-040's model as rank_mc2.c makes it (MM2-C-040's network on the 34 per-move signals, attention, the whole-game and
 * per-phase measures, trained on which of two games has the higher declared rank), on the strict clean pool (docs/NAMING.md, data letter S).
 * The one difference in the program: it includes rank_mmg.c, which is rank_mm.c with --seed (two starts) and --cal; its move-grade network is off.
 * Blind as MC2: signal 33 (the result) blanked.
 * gcc -O3 -march=native -std=gnu17 -static -DDUMP_STRIDE=45 -o build/mc2s/rank_mc2s_45.exe src/rank_mc2s.c -lm -lpthread */
#define RANK_BLIND
#define GRMM_BLANK {33}
#define MF 34
#define GRMM_ATTENTION 1
#define GRMM_RANKING 1
#define GRMM_NAME "MC2"
#include "rank_mmg.c"
