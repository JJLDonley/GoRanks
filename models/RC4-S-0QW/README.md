# RC4-S-0QW: the base scale

Quality curves: nine measures of a game, one curve per measure along a single quality scale. No network, and no rank
or result anywhere in the build. It is pure statistics of where every measure of a game lands, which makes it the
scale to check the other models against and the plainest picture of the data.

Name: quality curves (RC), version 4, built on the strict pool (S), nothing removed (0), the quality-of-play rules
with the win rate first (QW).

## How it works

**1. Every move against what is usual in its situation.** A move's numbers mean little alone: losing a point in a
won game is not losing a point in a close one. So each move is compared with the average move of the pool in the same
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

| phase | sides | points | win rate | 1 %+ | 3 %+ | 6 %+ | 12 %+ | 24 %+ | first choice | profiles |
|---|---|---|---|---|---|---|---|---|---|---|
| opening | 46,366 | 5.7 % | 11.4 % | 10.1 % | 10.2 % | 10.1 % | 9.7 % | 8.1 % | 13.9 % | 20.8 % |
| middle | 46,366 | 6.8 % | 13.6 % | 12.3 % | 12.1 % | 12.2 % | 12.1 % | 10.7 % | 9.2 % | 11.0 % |
| endgame | 30,119 | 7.1 % | 14.1 % | 14.9 % | 13.5 % | 12.8 % | 12.5 % | 11.7 % | 7.4 % | 6.0 % |

In the opening, playing what strong players play carries the most; by the endgame the mistakes do.

## Use

RC4-S-0QW grades the per-move table after the repeated-mistake rule. `cb1-j-000 --work DIR` leaves that table in
`DIR/moves_r2.f32`:

```
bin/cb1-j-000 --work DIR RAW.jsonl.gz > /dev/null
node models/RC4-S-0QW/rc4_grade.js models/RC4-S-0QW/rc4_winrate_first.js models/RC4-S-0QW/model.json \
     DIR/moves_r2.f32 45 rc4.csv
```

```
file,color,overall,opening,middle,end
ext_KPMC2025_R6_Park-Yen.sgf,B,0.7034,1.0276,0.4950,0.7959
ext_KPMC2025_R6_Park-Yen.sgf,W,1.1162,1.6556,0.7712,1.2675
```

These are places on the model's own scale. `levels.csv` reads a place as a grade: for each phase, where the average
game of each level of the pool stands (`phase,level,place,sides`), made to rise; a place between two levels is read on
the straight line between them. Black's overall of 0.7034 lies between the average 7d game (0.551) and the average 8d
game (0.719): a grade of 7.9. White's 1.1162 is at the average professional game (1.115): 10.0.

The program needs Node.js. It is the program the model was built with, kept unchanged.

## Files

| file | what |
|---|---|
| `model.json` | the model: `cells` (the usual move in each situation), and per phase the weights `w` and the curves `C` (`f`: the 50 points, `t`: their places). `curves` holds the same curves in plain units, for charts |
| `levels.csv` | the reading of the scale as grades |
| `rc4_winrate_first.js` | the program: build and grade. Dense; the five steps above are its whole method |
| `rc4_grade.js` | grades a per-move table with a model |
| `contract.json` | how the model was built and the rules it keeps |

## Limits

- The reading in `levels.csv` uses the average game of each level, and declared ranks are loose: the games of one
  level spread over several grades. A single game's grade says how that game was played, not what its player is.
- Built on analysis at 1,000 visits with the b18 network. Grade games analysed the same way.
