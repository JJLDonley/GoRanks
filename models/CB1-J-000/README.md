# CB1-J-000: two models joined by phase

MC2-C-040 grades the opening and the middle game, MS4-M-0QW grades the endgame, and the overall is made of those
three grades. Nothing is trained here: both models are used exactly as they were trained, and this program makes sure
they always run together.

Name: combined (CB), version 1, parts trained on different pools (J), nothing removed (0), base design (00).

| grade | from | rule |
|---|---|---|
| opening (moves 1–60) | MC2-C-040 | as trained, with its ± |
| middle (moves 61–150) | MC2-C-040 | as trained, with its ± |
| end (moves 151 on) | MS4-M-0QW | on the moves under the repeated-mistake rule, read as a grade by `end.json` |
| overall | the three above | 20 % opening + 40 % middle + 40 % end; without an end grade, 1/3 opening + 2/3 middle |

## The two models

| | MC2-C-040 | MS4-M-0QW |
|---|---|---|
| learns from | declared ranks: which of two games has the higher one | quality of play: no rank, result, server or player is read |
| trained on | Fox, professional and AI games, analysed at 1,000 visits | games of several servers, professional and AI games, analysed at 100 visits |
| reads | 34 per-move signals, through a network with attention over the moves | each move's points lost, win rate lost and KataGo's ranking, in its situation; the win rate first |
| source | `src/rank_mc2.c` over `src/rank_mm.c`, `src/rank_nn.c` | `src/rank_wr.c` |

**MC2-C-040** never sees a rank as a number. It is shown two games and taught which has the higher declared rank;
from many such pairs it learns a score for a game, and the score is read as a grade by points saved with the model.
Because it was taught by declared ranks, CB1-J-000 is not a quality-of-play model (docs/RULES.md).

**MS4-M-0QW** learns how often each level of quality makes each kind of move in each situation: the win rate lost
first, from the situation alone, then the points lost knowing it, then KataGo's ranking of the move. A phase is graded
at the level that explains its moves best.

## Use

```
bin/cb1-j-000 [--work DIR] RAW.jsonl.gz... > grades.csv
```

```
file,color,phase,rank,label,pm
ext_KPMC2025_R6_Park-Yen.sgf,B,overall,9.82,pro,
ext_KPMC2025_R6_Park-Yen.sgf,B,opening,10.26,pro,1.10
ext_KPMC2025_R6_Park-Yen.sgf,B,middle,9.84,pro,0.98
ext_KPMC2025_R6_Park-Yen.sgf,B,end,9.58,pro,
```

`rank` is the grade (docs/FORMATS.md, "Rank scale"). `pm` is MC2-C-040's ± for the opening and the middle game: 68 %
of the games it was checked on lay within it. The end and the overall have none. `label` is an older column; show
`rank`.

The overall is computed from the three grades as printed, so it can be checked from the output:
`0.2 × opening + 0.4 × middle + 0.4 × end`.

## What one command runs

1. the scored tables and the per-move table (`ai_scores`, `engine_rank`, `volatility`, `report`, `rank_moves`);
2. **MC2-C-040** (`rank_mc2 mc2.bin --apply`): its opening and middle grades are kept;
3. **the repeated-mistake rule** (`rank_repeats`): the same mistake made again counts once. This is the table
   MS4-M-0QW was trained on;
4. **MS4-M-0QW** (`rank_wr grade wr.bin`): its endgame grade, on its own scale;
5. **the endgame as a grade** (`end.json`): each level's average endgame over the model's own 22,885 training sides
   with an endgame, made to rise; a place is read on the straight lines between those 27 points;
6. the overall.

## Files

| file | what |
|---|---|
| `grade.c` | the grader `cb1-j-000` |
| `mc2.bin` | MC2-C-040's weights |
| `pm.json` | MC2-C-040's ± per band of the grade |
| `wr.bin` | MS4-M-0QW's model |
| `end.json` | the reading of MS4-M-0QW's endgame scale as grades |

## Limits

- MC2-C-040 was trained before the contracts were introduced. Its weights and its grader are exact; the training
  program has changed since, so today's source does not reproduce these weights. `wr.bin` is MS4-M-0QW as it was first
  trained; it has no contract of its own here either. This is why CB1-J-000 has no `contract.json`.
- The two parts were trained on different pools at different visits. Grade games analysed at 1,000 visits with the b18
  network.
- The end and the overall have no ±.
