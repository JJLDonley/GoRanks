/* rank_mc2: MC2-C-040 (docs/NAMING.md), comparison-trained on MM2-C-040's 34 signals: MM2's network (src/rank_mm.c,
 * attention) trained on which of two games was played better (the higher declared rank) instead of the declared rank
 * itself; the scores turned into ranks afterwards (rank_mm.c GRMM_RANKING 1). Same options and outputs as rank_mm.
 * Build: make (the graders read MM2's dump, stride 2+35+8; training on the 74-value dump: make MM_STRIDE=74, docs/TRAINING.md). */
/* blind (docs/NAMING.md, design 40): the written rank and the result are never inputs, in training or grading: signal 33
   (the result) blanked, and the key-moment measure, picked with the written rank, left out (rank_nn.c) */
#define RANK_BLIND
#define GRMM_BLANK {33}
#define MF 34
#define GRMM_ATTENTION 1
#define GRMM_RANKING 1
#define GRMM_NAME "MC2"
#include "rank_mm.c"
