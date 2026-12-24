# RC5-S-0QW: the base scale

Quality curves: nine measures of a game, one curve per measure along a single quality scale. No network, and no rank
or result anywhere in the build. It is pure statistics of where every measure of a game lands, which makes it the
scale to check the other models against and the plainest picture of the data.

Trained on games analysed by KataGo's B18 network at 1,000 visits a move.

Name: quality curves (RC), version 5, training set S, nothing removed (0), the quality-of-play rules with the win
rate first (QW).

## How it works

**0. The moves that count.** The same mistake made again counts once, as Zhangqi counts it: when a player blunders (a
move that is not KataGo's best and loses over 10 points or over 30 % win rate) and on their very next move blunders
again with KataGo's best point still exactly the same point, the second move is left out. A run of them is one
mistake. Nothing else is left out (`src/rank_repeats_zq.c`).

The phases are marked by the length of the game (`src/phases.h`): opening 1–60, middle game 61–150, endgame from 151
when the game has 170 moves or more. A game that ends before move 170 has no endgame: its moves past 150 are middle
game and its opening is longer by half their number (164 moves: opening 1–67, middle game 68–164). A phase is graded
from 20 of the player's moves, the endgame from 10.

**1. Every move against what is usual in its situation.** A move's numbers mean little alone: losing a point in a
won game is not losing a point in a close one. So each move is compared with the average move of the training games in the same
situation: the same phase, the same band of the mover's win rate (7 bands), as obvious a position (4 bands, by the 9d
human profile's strongest choice) and as large a gap between KataGo's first and second choice (3 bands). That is 252
situations; `cells` in `model.json` holds their averages.

**2. Nine measures of a phase.** Averaged over the player's moves in the phase:

| measure | what |
|---|---|
| `points` | points lost (at most 8 a move) |
| `winrate` | win rate lost |
| `size2` … `size6` | the share of moves that are a mistake of 1 % / 3 % / 6 % / 12 % / 24 % win rate or more. A mistake needs both: 0.5 points lost and 1 % win rate lost. Its size is the win rate lost |
| `first` | the share of moves that are KataGo's first choice |
| `profiles` | the 17 human profiles' view of the moves, as one number: which ranks would have played them |

**3. One curve per measure.** Along one quality scale, each measure has a curve of 50 points that can only rise. A
game is placed where it fits all nine curves best; the curves are redrawn from the placed games; and so on until
nothing moves. Nothing tells the build which games are better: the scale is the direction in which the nine measures
improve together.

**4. The weights.** A measure counts by how steady it is: how little it differs between the odd and the even moves of
one game. Measures that wobble together share one weight. The average points lost are held to half the share of the
average win rate lost: the win rate comes first.

**5. The overall** is the phases weighted by the length of the game (docs/RULES.md).

How much of each phase's scale each measure carries in the finished model:

| phase | points | win rate | 1 %+ | 3 %+ | 6 %+ | 12 %+ | 24 %+ | first choice | profiles |
|---|---|---|---|---|---|---|---|---|---|
| opening | 5.9 % | 11.7 % | 11.6 % | 11.7 % | 11.8 % | 11.8 % | 8.0 % | 12.7 % | 14.8 % |
| middle | 6.5 % | 13.1 % | 13.9 % | 13.8 % | 14.1 % | 13.8 % | 10.5 % | 7.8 % | 6.5 % |
| endgame | 6.1 % | 12.4 % | 16.9 % | 15.2 % | 14.1 % | 13.4 % | 11.6 % | 6.3 % | 4.0 % |

Playing what strong players play (first choice, profiles) carries over a quarter of the opening's scale and a tenth of
the endgame's; there the mistakes carry it.

## Use

```
bin/rc5-s-0qw [--work DIR] RAW.jsonl.gz... > grades.csv
```

```
file,color,phase,rank,label,pm
ext_KPMC2025_R6_Park-Yen.sgf,B,overall,8.83,9d,
ext_KPMC2025_R6_Park-Yen.sgf,B,opening,9.10,9d,
ext_KPMC2025_R6_Park-Yen.sgf,B,middle,8.35,8d,
ext_KPMC2025_R6_Park-Yen.sgf,B,end,9.38,9d,
```

`rank` is the grade (docs/FORMATS.md, "Rank scale"). This model has no ±. `label` is an older column; show `rank`.

With `--work DIR`, `DIR/places.csv` keeps the places on the model's own scale, before any level is read:

```
file,color,overall,opening,middle,end
ext_KPMC2025_R6_Park-Yen.sgf,B,0.7963,1.0692,0.6692,0.8009
ext_KPMC2025_R6_Park-Yen.sgf,W,1.1415,1.6642,0.8058,1.2903
```

`levels.csv` reads a place as a grade: for each phase, where the average game of each level stands
(`phase,level,place`), made to rise; a place between two levels is read on the straight line between them.
Black's overall of 0.7963 lies between the average 8d game (0.673) and the average 9d game (0.822): a grade of 8.8.
White's 1.1415 is just past the average professional game (1.138): 10.0.

## What one command runs

1. the scored tables and the per-move table (`ai_scores`, `engine_rank`, `volatility`, `report`, `rank_moves`);
2. `rank_phases`: the phases by the length of the game;
3. `rank_repeats_zq --keep 20,20,10`: the same mistake made again counts once;
4. `rank_curves grade model.json`: the places on the curves;
5. the places read as grades by `levels.csv`.

## Build it again

```
bin/rank_curves build NAME MOVES.f32 45 GAMES.csv OUT_DIR
```

`MOVES.f32` is the per-move table of your analysed games after steps 1 to 3 above; `GAMES.csv` names the sides to
build from (`file,color`). It writes `OUT_DIR/model.json` and `OUT_DIR/grades.csv` (every side's place). There is no
chance in the build: the same games give the same model. On 46,369 sides it runs in a few seconds.

## Files

| file | what |
|---|---|
| `model.json` | the model: `cells` (the usual move in each situation), per phase the weights `w` and the curve `C` (`f`: the 50 points, `t`: their places), and its phase rules: `min_moves` (20, 20, 10) and `length_curve` (the phases' weights by the length of the game). `curves` holds the same curves in plain units, for charts |
| `levels.csv` | the reading of the scale as grades |
| `grade.c` | the grader `rc5-s-0qw` |
| `../../src/rank_curves.c` | the model's program: the build and the grading |
| `../../src/phases.h`, `rank_phases.c`, `rank_repeats_zq.c` | the phase rule and the same-mistake rule |
| `contract.json` | how the model was built and the rules it keeps |

## Limits

- The reading in `levels.csv` uses the average game of each level, and declared ranks are loose: the games of one
  level spread over several grades. A single game's grade says how that game was played, not what its player is.
- Built on analysis at 1,000 visits with the B18 network. Grade games analysed the same way.
