# MS7-S-0QP: a self-learning scale graded by stretches

A model that learns its scale from the play alone and grades a game from every stretch of it. A stretch is a run of
one player's moves in a row, of any length: from a single move to all of them, at every place in the game.

Trained on games analysed by KataGo's B18 network at 1,000 visits a move.

Name: learned scale on the moves (MS), version 7, training set S, nothing removed (0), the quality-of-play rules (QP).

## How it works

**1. Every move is marked.**

| mark | what |
|---|---|
| blue | KataGo's first choice |
| best | a move as good: at most 0.1 points lost |
| points lost | when not best, one of six sizes: up to 0.5 / 1.5 / 3 / 6 / 12 points, and more |
| win rate lost | when not best, one of six sizes: up to 1 / 3 / 6 / 12 / 24 %, and more |

A mistake is read by its points and its win rate together.

**2. A group of moves is placed on one scale** from three things, fed together:

- every move's own grade, which depends on its marks and on the position it was played in (the phase, the win rate,
  the lead, the move number, how obvious the move is);
- the group's totals: the share of every mark, the losses, the largest losses, the mistake pairs, the hard and the
  obvious positions;
- what the group was like: its length, how much of it was played while the game was undecided, the human profiles'
  view of the moves.

The totals enter through a part that can only go up when a total gets better. So a group in which a loss is made
smaller or taken away is never placed lower: by the build of the model, not by a check afterwards.

**3. It teaches itself.** A lesson is one stretch, drawn from all the stretches of a player's moves in a game, every
start and every length as likely as another. The stretch's place on the scale has to tell the marks of that player's
other moves in the same game. Nothing else is taught: no rank, no result, no name and no server is read.

**4. A grade is made from every stretch.** To grade N moves, every stretch of them is placed: N stretches of one
move, N − 1 of two, … one of all N. For each length, a move's value is the average place of the stretches of that
length it lies in, and the length's grade is the average over the moves, so every move counts the same. The grade is
the average over the lengths. A phase is graded from its own moves.

**5. The overall** is the phases weighted by the length of the game (docs/RULES.md). An endgame under 20 moves has no
grade of its own; its moves are read with the middle game's and count in the overall.

The shipped model is three trainings from different starts, averaged.

## Use

```
bin/ms7-s-0qp [--work DIR] RAW.jsonl.gz... > grades.csv
```

```
file,color,phase,rank,label,pm
ext_KPMC2025_R6_Park-Yen.sgf,B,overall,9.63,9d,0.45
ext_KPMC2025_R6_Park-Yen.sgf,B,opening,9.05,9d,0.91
ext_KPMC2025_R6_Park-Yen.sgf,B,middle,10.18,pro,0.39
ext_KPMC2025_R6_Park-Yen.sgf,B,end,9.30,9d,0.56
```

`rank` is the grade (docs/FORMATS.md, "Rank scale"). `pm` is its ±, from the spread of the game's own stretches: a
game played evenly has a small one. `label` is an older column; show `rank`.

**Highlights.** The model grades any run of a player's moves the way it grades a phase:

```
bin/ms7-s-0qp --work DIR --stretches LIST.csv > stretches.csv    # DIR: the work folder of a game graded before
```

`LIST.csv` holds `file,color,from,to` (move numbers); the answer adds `moves,rank`. `game_review` uses this for the
highlights in `review.json`: the clean runs of five moves or more, each graded by the model.

## From the scale to a grade

The model's places know nothing of ranks. Two tables read them:

- `bars.csv` (`phase,level,place`): where the median game of each level stands, per phase, made to rise.
  A place between two bars is read on the straight line between them.
- `stretch_bars.csv` (`phase,moves,level,place`): the same for a run of moves: the median run of each level, by the
  run's length (5 to 80 moves) and the phase of its middle move. So a short brilliant run is read against other short
  runs, not against whole games.

## Files

| file | what |
|---|---|
| `model.bin` | the weights |
| `bars.csv`, `stretch_bars.csv` | the readings of the scale as grades |
| `grade.c` | the grader `ms7-s-0qp`: the per-move table, the model, the bars, the ± |
| `contract.json` | how the model was built and the rules it keeps |
| `../../src/rank_stretch.c` | the model: training and grading in one file |
| `../../src/rank_stretch_g.c` | grading a run of moves from every stretch inside it |

## Limits

- The bars are the median games of levels filed by declared rank, and declared ranks are loose: one level's games
  spread over several grades.
- Built on analysis at 1,000 visits with the B18 network. Grade games analysed the same way.
- Two single trainings read the kyu range a little differently in the endgame (about half a rank); the shipped model
  averages three to steady this.
