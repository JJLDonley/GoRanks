# The rules

What a GoRanks grade means, and what the models may and may not read. Each model's own list, with the numbers, is in
its contract (`models/<NAME>/contract.json`).

## Quality of play

1. **A grade says how well that game was played.** It is not the result, and not the player's rank: a lower rank can
   play the better game, and the better game can be lost.
2. **Ranks and results are not read.** RC5-S-0QW and MS7-S-0QP are never given a declared rank, a result, a name or a
   server, in training or in grading. CB2-J-000's opening and middle-game part was trained on declared ranks (which of
   two games has the higher one), so CB2-J-000 is not a quality-of-play model in this sense.
3. **A mistake is a pair.** It is judged by the points lost and the win rate lost together, in its situation. Points
   lost in a decided game, where the win rate stands still, are not a mistake of the same size as points lost in a
   close one.
4. **Taking a mistake away never lowers a grade.** Tested at every training; in MS7-S-0QP it holds by the build of the
   model.
5. **The 17 human profiles count as one parameter**, not as 17 votes.
6. **Even games only**, of 100 moves or more, each game once.

## The phases

| phase | moves |
|---|---|
| opening | 1–60 |
| middle game | 61–150 |
| endgame | 151 on, when the game has 170 moves or more: 20 endgame moves, 10 a player |

**A game that ends before move 170 has no endgame.** Its moves past 150 are middle game, and the opening is longer by
half their number: the marks move. A game of 164 moves: opening 1–67, middle game 68–164.

A phase is graded from 20 of the player's moves, the endgame from 10. The overall needs the opening and the middle
game. The rule is `src/phases.h`; `rank_phases` marks a per-move table by it. A game's length is its last move in
that table.

RC5-S-0QW and CB2-J-000 follow this rule. MS7-S-0QP was trained with the fixed marks (60 and 150 in every game, 20
moves for every phase) and still grades so.

## The overall

The phases are weighted by the length of the game, with straight lines between these points:

| moves in the game | opening | middle | endgame |
|---|---|---|---|
| up to 102 | 48 % | 52 % | |
| 137 to 169 | 30 % | 70 % | |
| 170 | 35 % | 53 % | 12 % |
| 190 | 32 % | 47 % | 21 % |
| 215 | 28 % | 42 % | 30 % |
| 245 | 23 % | 44 % | 33 % |
| 295 and more | 18 % | 55 % | 27 % |

From 170 to 215 moves the weights are each phase's share of the moves. RC5-S-0QW uses this curve (it is written in its
`model.json`). MS7-S-0QP uses it from 190 moves, and the first two rows for any game without an endgame grade.
CB2-J-000 uses 20 / 40 / 40 % (1/3 and 2/3 without an endgame grade).

## The same mistake made again

Counted once, as Zhangqi counts it (`src/rank_repeats_zq.c`): when a player blunders (a move that is not KataGo's
best and loses over 10 points or over 30 % win rate) and blunders again on their very next move, with KataGo's best
point still exactly the same point, the second move is not counted. A run of them is one mistake. Nothing else is a
repeat: no nearby point, no later turn, no smaller mistake.

RC5-S-0QW and CB2-J-000 follow this rule: the repeated moves are not in the per-move table they read. The measures of
the whole game and of each phase that CB2-J-000's network also reads count every move. MS7-S-0QP applies no such
rule: every move counts.

## Model names

```
MS  7  -  S  -  0 QP
│   │     │     │ └┴─ design: QP = the quality-of-play rules, QW = the same with the win rate first, 00 = base design
│   │     │     └──── signal groups removed (0 = none)
│   │     └────────── the set of training games (J = joined parts, each trained on its own)
│   └──────────────── version of the family
└──────────────────── family: RC = quality curves, MS = learned scale on the moves, CB = models combined
```
