# The inputs of the models

Everything a model is given, down to the column. Read from the source: `src/rank_moves.c` writes the table,
`src/rank_curves.c`, `src/rank_stretch.c`, `src/rank_mm.c` and `src/rank_wr.c` read it.

## What goes in at the start

| input | from |
|---|---|
| the moves of the game, the setup stones, komi, rules | the game record |
| for every position: the root's win rate and score lead, and each candidate move's visits, win rate, score lead and order | KataGo's search at 1,000 visits |
| for every position: how likely each of 17 human profiles (20k … 9d) is to play each move | KataGo's human network, one pass per profile |
| ownership of every point | KataGo's search (used for the game page's measures, not by a model) |

**What never reaches a grade:** the players' names, the ranks written in the game record, the result, the date, the
file name. Tested on the sample game: with the ranks removed or changed, the result changed, or the names changed,
every grade of every model stays the same.

One known limit: when a rank written in the game record is 16k to 20k, the scoring step refuses the game and no grade
is given. The rank still moves no grade; the game is not read at all.

## The per-move table

A model sees a game only as this table: one row a move, 45 numbers (docs/FORMATS.md, "Per-move dump"). Which model
reads which number:

| # | number | RC5-S-0QW | MS7-S-0QP | CB1 opening, middle (MC2-C-040) | CB1 endgame (MS4-M-0QW) |
|---|---|---|---|---|---|
| | which side the move belongs to; the phase | yes | yes | yes | yes |
| 0 | points lost | yes | yes | yes | yes |
| 1 | win rate lost | yes | yes | yes | yes |
| 2 | is KataGo's first choice | yes | yes | yes | yes |
| 3 | is the first choice or within 0.1 points of it | | (works it out from 0) | yes | |
| 4 | the move's share of the visits | | yes | yes | |
| 5 | where KataGo ranks the move among its candidates | | yes | yes | yes |
| 6 | KataGo did not consider the move | | yes | yes | yes |
| 7 | gap between KataGo's first and second choice, in points | situation | yes | yes | situation |
| 8 | the mover's lead, in points | | yes | yes | situation |
| 9 | the mover's win rate | situation | yes | yes | situation |
| 10 | the move number | only for the game's length | yes | yes | situation |
| 11–27 | how likely each of the 17 human profiles plays the move | all 17, as one number | the 20k and the 9d profile | all 17 | all 17, as one reading |
| 28 | the 9d profile's strongest choice in the position: how obvious it is | situation | yes | yes | situation |
| 29 | the human profiles are present | yes | yes | yes | yes |
| 30 | the move flips the game (win rate from 50 %+ to under) | | | yes | |
| 31 | the mover's best win rate so far in the game | | | yes | situation |
| 32 | a blown win (a flip after 90 %+) | | | yes | |
| 33 | the result of the game for the mover | no | no | no: blanked before the network | no |
| 34 | a repeated blunder | no | no | no | no |
| | the last eight numbers of a row: move cells (older models' classes) | no | no | no | no |

"Situation" means the number is used to say what kind of position the move was played in, not how good the move was.

RC5-S-0QW reads the table with the phases marked by the length of the game (`src/rank_phases.c`) and without the
moves that repeat a blunder (`src/rank_repeats_zq.c`). CB1's endgame reads it after an earlier, wider same-mistake
rule (`src/rank_repeats.c`), which lowers or removes the losses of a mistake made again. Both rules read KataGo's
search directly: the best point of each position, and for the earlier rule the candidates elsewhere on the board.

## RC5-S-0QW

Nine numbers for each phase of a side, each the average over its moves of the move's value less the usual value in
the move's situation (phase × the mover's win rate in 7 bands × how obvious in 4 bands × the gap in 3 bands):

1. points lost, at most 8 a move
2. win rate lost
3. – 7. is a mistake of 1 % / 3 % / 6 % / 12 % / 24 % win rate or more (a mistake also needs 0.5 points lost)
8. is KataGo's first choice
9. the 17 human profiles as one number: whether the stronger profiles like the move more than the weaker ones

The overall also uses the number of moves in the game, for the weights of the phases.

## MS7-S-0QP

For a group of moves (a phase, or any stretch):

**Each move's position (11 numbers):** the phase (3), the mover's win rate, how decided the game is, the lead, the
size of the lead, the move number, how obvious the position is (28), the gap (7), whether the profiles are present.

**Each move's marks:** blue (first choice), best (within 0.1 points), another of KataGo's top five, a lower candidate,
or not considered; the size of the points lost (0.5 / 1.5 / 3 / 6 / 12); the size of the win rate lost
(1 / 3 / 6 / 12 / 24 %).

**The group's totals (25 numbers):**

| | |
|---|---|
| 2 | the share of blue moves; the share of blue or best moves |
| 5 | the share of moves losing 0.5 / 1.5 / 3 / 6 / 12 points or more |
| 5 | the share of moves losing 1 / 3 / 6 / 12 / 24 % win rate or more, among the moves played while the game was undecided (win rate 10 % to 90 %) |
| 2 | the average points lost (at most 8 a move); the average win rate lost while undecided |
| 2 | the largest points lost on one move; the largest win rate lost |
| 3 | the share of mistake pairs: 0.5 points and 1 %; 1.5 points and 3 %; 3 points and 6 % |
| 1 | the share of clean moves: under 0.5 points and under 1 % |
| 2 | in hard positions (the 9d profile's strongest choice under 50 %): the share of blue moves; of blue or best |
| 1 | in obvious positions (80 % or more): the share of blue or best |
| 2 | while undecided: the share of blue or best; the average points lost |

**What the group was like (11 numbers):** its length, the share of undecided, hard and obvious positions, the average
share of the visits, the average place among KataGo's candidates, the 9d profile's view of the moves and how much more
it likes them than the 20k profile does, and the share of the group in each phase.

## CB1-J-000

**Opening and middle game (MC2-C-040):**

- every move's numbers 0 to 32 of the table, through a shared network, averaged per phase and over the game, each
  average also with learned weights per move;
- the number of moves per phase;
- measures of the whole game (21): accuracy, match %, best move %, average points lost, hard positions found %, move
  quality (which human profile each move fits best), game difficulty for a 9d, score swing, lead changes, steadiness,
  the biggest loss, the number of moves in each of five sizes of points lost and of five sizes of win rate lost;
- the first seven of those measures again for each phase.

Left out on purpose: the result (number 33), and the key-moment measure, because its key moments are picked with the
rank written in the game record.

**Endgame (MS4-M-0QW):** for every move, the size of the points lost (0.5 / 1.5 / 3 / 6), the size of the win rate
lost (1 / 3 / 6 / 12 / 24 %) and where KataGo ranks it (first, 2nd, 3rd to 5th, lower, not considered); the
situation: the gap, the lead, the win rate, the move number, how obvious the position is, the best win rate so far,
the phase; and the 17 human profiles as one reading.

## After the model: where ranks come in

| model | where a rank is used |
|---|---|
| RC5-S-0QW | only in `levels.csv`: the average game of each level, to read a place as a grade |
| MS7-S-0QP | only in `bars.csv` and `stretch_bars.csv`: the median game, and the median run, of each level |
| CB1 opening, middle | in the training: which of two games has the higher declared rank. Not as an input |
| CB1 endgame | only in `end.json`: the average endgame of each level |
