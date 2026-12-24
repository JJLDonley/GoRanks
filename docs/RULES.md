# The rules

What a GoRanks grade means, and what the models may and may not read. Each model's own list, with the numbers, is in
its contract (`models/<NAME>/contract.json`).

## Quality of play

1. **A grade says how well that game was played.** It is not the result, and not the player's rank: a lower rank can
   play the better game, and the better game can be lost.
2. **Ranks and results are not read.** RC4-S-0QW and MS7-S-0QP are never given a declared rank, a result, a name or a
   server, in training or in grading. CB1-J-000's opening and middle-game part was trained on declared ranks (which of
   two games has the higher one), so CB1-J-000 is not a quality-of-play model in this sense.
3. **A mistake is a pair.** It is judged by the points lost and the win rate lost together, in its situation. Points
   lost in a decided game, where the win rate stands still, are not a mistake of the same size as points lost in a
   close one.
4. **Taking a mistake away never lowers a grade.** Tested at every training; in MS7-S-0QP it holds by the build of the
   model.
5. **The 17 human profiles count as one parameter**, not as 17 votes.
6. **Even games only**, of 100 moves or more, each game once.

## The phases

Opening: moves 1–60. Middle game: 61–150. Endgame: 151 on. A phase is graded when the player made 20 or more moves in
it. The overall needs the opening and the middle game.

## The overall

The phases are weighted by the length of the game, with straight lines between these points:

| moves in the game | opening | middle | endgame |
|---|---|---|---|
| up to 102, no endgame grade | 48 % | 52 % | |
| 137 and more, no endgame grade | 30 % | 70 % | |
| 190 | 32 % | 47 % | 21 % |
| 215 | 28 % | 42 % | 30 % |
| 245 | 23 % | 44 % | 33 % |
| 295 and more | 18 % | 55 % | 27 % |

RC4-S-0QW and MS7-S-0QP use this curve. CB1-J-000 uses 20 / 40 / 40 % (1/3 and 2/3 without an endgame grade).

## The same mistake made again

RC4-S-0QW and CB1-J-000's endgame grade a game after the repeated-mistake rule (`src/rank_repeats.c`): when a player
misses KataGo's best point and misses the same point again within their next 10 turns, the second miss counts only for
what it loses beyond the first (2 points or 5 % win rate more). MS7-S-0QP does not apply the rule: every move counts.

## The training pool

The models' scales come from games, so the pool's rules are part of the models:

- **No professional below the professional level.** A game from a professional file, or by a known professional
  account, is never filed under 9d or lower.
- **The top levels are the level's real games.** For the AI, top professional and professional levels, the lowest
  quarter of each level is left out, by the play itself (first-choice rate and points lost a move).
- **7d to 9d: no game above the average professional game.** A 7d–9d side whose best-move rate, accuracy and points
  lost are all better than the professional level's average is left out.
- **Signs of outside help.** Below the professional level, a side is left out when its game shows all four: best move
  70 % or more, accuracy 70 or more, points lost a move at or under the top professional average, and a win-rate graph
  that ends at 90 % or more without ever dipping more than 10 points under its best.
- **The AI level is recent KataGo only** (CGOS games).

## Model names

```
MS  7  -  S  -  0 QP
│   │     │     │ └┴─ design: QP = the quality-of-play rules, QW = the same with the win rate first, 00 = base design
│   │     │     └──── signal groups removed (0 = none)
│   │     └────────── training games: S = the strict pool, J = parts trained on different pools
│   └──────────────── version of the family
└──────────────────── family: RC = quality curves, MS = learned scale on the moves, CB = models combined
```
