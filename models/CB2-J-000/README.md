# CB2-J-000: two models joined by phase

MC2-S-041 grades the opening and the middle game, MS5-S-0QW grades the endgame, and the overall is made of those
three grades. Nothing is trained here: both models are used exactly as they were trained, and this program makes sure
they always run together.

Name: combined (CB), version 2, joined parts (J), nothing removed (0), base design (00).

| grade | from | rule |
|---|---|---|
| opening | MC2-S-041 | as trained |
| middle | MC2-S-041 | as trained |
| end | MS5-S-0QW | read as a grade by `end.json` |
| overall | the three above | 20 % opening + 40 % middle + 40 % end; without an end grade, 1/3 opening + 2/3 middle |

The phases follow the length of the game (docs/RULES.md): opening 1–60, middle game 61–150, endgame from 151 when the
game has 170 moves or more. A shorter game has no endgame, and its marks move. The opening and the middle game are
graded from 20 of the player's moves, the endgame from 10.

## The two models

| | MC2-S-041 | MS5-S-0QW |
|---|---|---|
| learns from | declared ranks: which of two games has the higher one | the play alone: no rank, result, server or player is read |
| trained on | KataGo's B18 network, 1,000 visits a move | KataGo's B18 network, 1,000 visits a move |
| reads | 34 per-move signals, through a network with attention over the moves, and measures of the game and of each phase | each move's points lost, win rate lost and KataGo's ranking, in its situation |
| source | `src/rank_mc2s.c` over `src/rank_mmg.c`, `src/rank_nn.c`, `src/rank_train.c`, `src/rank_play.h` | `src/rank_hp.c` |

**MC2-S-041** never sees a rank as a number. It is shown two games and taught which has the higher declared rank;
from many such pairs it learns a score for a game, and the score is read as a grade by points saved with the model.
Because it was taught by declared ranks, CB2-J-000 is not a quality-of-play model (docs/RULES.md).

**MS5-S-0QW** learns how often each level of quality makes each kind of move in each situation. The points lost and
the win rate lost are each read from the situation alone, side by side, and what the points tell counts half as much
as what the win rate tells. KataGo's ranking of the move is read last, knowing both, and only when the move lost
something. The 17 human profiles are one more reading. A phase is graded at the level that explains its moves best.

## What changed from CB1-J-000

| | CB1-J-000 | CB2-J-000 |
|---|---|---|
| the same mistake made again | every move counted (opening, middle); an earlier, wider rule (endgame) | counted once, as Zhangqi counts it (`src/rank_repeats_zq.c`), in both parts' per-move table |
| the phases | fixed marks: 60 and 150 in every game | by the length of the game: no endgame under 170 moves (`src/phases.h`) |
| moves needed for an endgame grade | 20 | 10 |
| the endgame part trained at | 100 visits a move | 1,000 visits a move |
| ± | on the opening and the middle game | none |

Both parts were trained again for this; no weight of CB1-J-000 is in CB2-J-000. The ± of CB1-J-000 was how far
MC2's grades lay from declared ranks. A declared rank is not a measure of how a game was played, so that number is
not printed.

MC2-S-041 also reads measures of the whole game and of each phase (below). Those count every move: the same-mistake
rule is applied to the per-move table only.

## Use

```
bin/cb2-j-000 [--work DIR] RAW.jsonl.gz... > grades.csv
```

```
file,color,phase,rank,label,pm
ext_KPMC2025_R6_Park-Yen.sgf,B,overall,9.57,pro,
ext_KPMC2025_R6_Park-Yen.sgf,B,opening,9.61,pro,
ext_KPMC2025_R6_Park-Yen.sgf,B,middle,9.73,pro,
ext_KPMC2025_R6_Park-Yen.sgf,B,end,9.38,9d,
```

`rank` is the grade (docs/FORMATS.md, "Rank scale"). `pm` is empty: this model has no ±. `label` is an older
column; show `rank`.

The overall is computed from the three grades as printed, so it can be checked from the output:
`0.2 × opening + 0.4 × middle + 0.4 × end`.

## What one command runs

1. the scored moves and the per-move table (`ai_scores`, `report`, `rank_moves`);
2. **the phases** (`rank_phases --lengths`): every move of the table is marked by the length of its game, and the
   length of every game is written down;
3. **the scored tables with the same marks** (`ai_scores`, `engine_rank`, `volatility`, `report` with
   `GORANK_PHASES=length` and `GORANK_LENGTHS`): the measures per phase that MC2-S-041 reads. Both parts so see
   the same opening, middle game and endgame;
4. **the same mistake made again counts once** (`rank_repeats_zq --keep 20,20,10`);
5. **MC2-S-041** (`rank_mc2s mc2.bin --apply`): its opening and middle grades are kept;
6. **MS5-S-0QW** (`rank_hp grade hp.bin`): its endgame grade, on its own scale;
7. **the endgame as a grade** (`end.json`): each level's average endgame over the model's own training games, made
   to rise; a place is read on the straight lines between those 27 points;
8. the overall.

## Files

| file | what |
|---|---|
| `grade.c` | the grader `cb2-j-000` |
| `mc2.bin` | MC2-S-041's weights |
| `hp.bin` | MS5-S-0QW's model |
| `end.json` | the reading of MS5-S-0QW's endgame scale as grades |
| `contract.json` | how both parts were trained and the rules they keep |

## Limits

- The opening and middle-game part was taught by declared ranks.
- There is no ±.
- An endgame grade can rest on 10 moves: a game of 170 moves has an endgame of 10 moves a player. So short an endgame
  can come out far from the other phases, and it is 40 % of the overall.
- Grade games analysed at 1,000 visits with the B18 network.
- The headers of `src/rank_mc2s.c` and `src/rank_mmg.c` name the programs they were copied from (`rank_mc2.c`,
  `rank_mm.c`). Those are not in this repository; the two files here are complete.
