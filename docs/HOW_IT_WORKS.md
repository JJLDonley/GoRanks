# How a game becomes a grade

```
GAME.sgf
   │  analyse            KataGo's analysis engine: every move searched, 17 human profiles, ownership
   ▼
raw.jsonl.gz             one record a game: the whole analysis (docs/FORMATS.md)
   │  ai_scores, engine_rank, volatility, report
   ▼
scored tables            one row a move and one row a side: points lost, win rate lost, KataGo's ranking, difficulty
   │  rank_moves
   ▼
moves.f32                the per-move table: 45 numbers a move. This is all a model sees of a game
   │
   ├─ rank_curves (RC4-S)    nine averages a phase  → the place on nine curves
   ├─ rank_stretch (MS7)     marks of every move    → the place of every stretch
   └─ rank_mc2 + rank_wr (CB1)  a network for opening and middle, a quality model for the endgame
   ▼
a place on the model's own scale
   │  the model's level reading (levels.csv, bars.csv, end.json)
   ▼
grade: overall, opening, middle, end   (−14 … 12, docs/FORMATS.md "Rank scale")
```

`goranks` runs the whole chain for one game and prints every model's grades. Underneath, `game_review` makes the
analysis and the game page's data, and each grader (`rc4-s-0qw`, `ms7-s-0qp`, `cb1-j-000`) runs the chain from
`raw.jsonl.gz` on, so a game is analysed once and can be graded by every model.

## 1. The analysis

`analyse` sends the game to KataGo's analysis engine and stores the answers unchanged:

- **the search of every position** at 1,000 visits: the root's score lead and win rate, and every candidate move with
  its visits, lead and win rate, from Black's point of view;
- **ownership** of every point, for the measures of where a move was played;
- **17 human profiles** (`rank_20k` … `rank_9d`, KataGo's human network): how likely a player of each rank is to play
  each move. They say how obvious a move is to people, which the search alone cannot.

A move's loss is what the position was worth before it minus after it, from the mover's side: in points and in win
rate, always both.

## 2. The scored tables

Four programs turn the analysis into tables (the columns are in docs/FORMATS.md):

| program | table | what it adds |
|---|---|---|
| `ai_scores` | `scores.csv`, `moves.csv` | every move's row: loss, KataGo's ranking of the move, accuracy, where it was played, how hard the position was for a 9d |
| `engine_rank` | `engine_rank.csv`, `levels.csv` | which human profile each move fits best |
| `volatility` | `volatility.csv` | how the lead moved through the game |
| `report` | `report.csv` | the totals per side and phase: best-move rate, accuracy, mean loss, hard positions found |

These tables are what a game page shows (`viewer_export`, `phase_quality`, `review.json`). The models read the next
one.

## 3. The per-move table

`rank_moves` writes 45 numbers for every move: the side, the phase, 35 signals and 8 cells. The signals are the points
lost, the win rate lost, whether the move is KataGo's first choice, its share of the visits, the gap to the second
choice, the lead and win rate of the mover, the move number, the 17 human profiles' view of the move, and a few marks
of the game's course. The full list is in docs/FORMATS.md, "Per-move dump".

No signal holds a rank, a name or a server. One holds the result of the game; RC4-S-0QW and MS7-S-0QP do not read it
(their contracts test this: with the result column changed, every grade stays).

## 4. The models

Each model places a group of moves (a phase, a game, a stretch) on its own scale. How:

- **RC4-S-0QW** averages nine measures over the group, each move compared with what is usual in its situation, and
  finds the point on nine rising curves that fits them best. [models/RC4-S-0QW](../models/RC4-S-0QW/README.md)
- **MS7-S-0QP** marks every move, and places every run of the player's moves in a row, from one move to all of them.
  The grade is the average over all those stretches. [models/MS7-S-0QP](../models/MS7-S-0QP/README.md)
- **CB1-J-000** runs two models: a network with attention over the moves for the opening and the middle game, and a
  win-rate-first quality model for the endgame. [models/CB1-J-000](../models/CB1-J-000/README.md)

## 5. From the scale to a grade

RC4-S-0QW and MS7-S-0QP know nothing of ranks: their scales are learned from the play alone. To read a place as a
grade, each model folder holds a small table of where the games of each level of the training pool stand on the
scale, per phase, made to rise with the level:

| model | file | a level's bar |
|---|---|---|
| RC4-S-0QW | `levels.csv` | the average game of the level |
| MS7-S-0QP | `bars.csv`, `stretch_bars.csv` | the median game of the level; for a stretch, the median run of that length |
| CB1-J-000 (endgame) | `end.json` | the average endgame of the level |

A place between two bars is read on the straight line between them. The table is a reading of the scale, not part of
the model: another pool, or another choice of bar, gives another reading from the same model.

## 6. The overall

The overall is made of the three phases, weighted by the length of the game (docs/RULES.md, "The overall"). CB1-J-000
uses fixed weights instead: 20 % opening, 40 % middle, 40 % endgame.
