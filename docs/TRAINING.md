# How the models were trained

The analysed games are not in this repository: a full KataGo search of every move of tens of thousands of games is
far too large. This page says what the pool was and how each model is rebuilt from a pool of your own.

## The pool

**The strict B18 pool**: 46,370 sides of even 19×19 games of 100 moves or more (a side is one player in one game).

| level | games from |
|---|---|
| 15k … 9d | Fox, filed by the rank declared in the game |
| 10 (professional), 11 (top professional) | Fox professional games and published professional game records |
| 12 (AI) | CGOS, recent KataGo against itself |

Every game was analysed by KataGo with the network `kata1-b18c384nbt-s9996604416-d4316597426` at 1,000 visits a move,
with ownership, and with the 17 human profiles of `b18c384nbt-humanv0`. Which games were left out, and why, is in
[RULES.md](RULES.md), "The training pool".

The declared ranks file the games into levels. RC4-S-0QW and MS7-S-0QP never read them: they are used afterwards, to
read the finished scale as grades.

## A pool of your own

1. **Analyse** every game, every move: `bin/analyse OUT.csv SGF_DIR --visits 1000 --skip 0 --sample 0 --raw RAW.jsonl.gz`
   with the 17 profiles
   (`--profiles rank_20k,rank_17k,rank_14k,rank_11k,rank_8k,rank_5k,rank_3k,rank_1k,rank_1d,rank_2d,rank_3d,rank_4d,rank_5d,rank_6d,rank_7d,rank_8d,rank_9d`).
   KataGo is named by `GORANK_KATAGO`, `GORANK_CONFIG`, `GORANK_MODEL`, `GORANK_HUMAN_MODEL`.
2. **Score** the analysis: `ai_scores`, `engine_rank`, `volatility`, `report`, with the settings in
   [FORMATS.md](FORMATS.md), "Scored tables".
3. **Write the per-move table**: `rank_moves` with `RANK_MOVES_DUMP=moves.f32` (45 numbers a move) and the list of
   sides. The graders' `--work DIR` shows every call and keeps every file of these three steps for one game.
4. **Train** the model on the table, as below.
5. **Read the scale**: place the pool's games with the finished model and write the level table (`levels.csv`,
   `bars.csv`): for each phase and level, the average or median place of that level's games, made to rise.

## RC4-S-0QW

```
node models/RC4-S-0QW/rc4_winrate_first.js M RC4-S-0QW MOVES.f32 45 SIDES.csv OUT/
```

`MOVES.f32` is the per-move table after the repeated-mistake rule (`bin/rank_repeats`); `SIDES.csv` lists the sides
to build on (`file,color`; nothing else is read). There is no chance in this training: the same table gives the same
`model.json`. The build program is the one part of this repository that needs Node.js; grading does not.

## MS7-S-0QP

```
bin/rank_stretch train OUT/ MOVES.f32 45 SIDES.csv 60
```

60 passes. The shipped model is three trainings from different starts, averaged; one game in 20 is kept out of the
training and looked at afterwards. The whole recipe, with every setting, is in
[models/MS7-S-0QP/contract.json](../models/MS7-S-0QP/contract.json). The training build used `-O3 -march=native`; the
grader is built without machine-specific instructions so that it gives the same numbers everywhere.

## CB1-J-000

Nothing is trained for CB1-J-000 itself: it joins two models that were trained before.

- **MC2-C-040** (opening, middle): `src/rank_mc2.c` over `src/rank_mm.c`. The weights and the grader are exact. The
  training program has changed since this model was trained, so today's source does not reproduce these weights.
- **MS4-M-0QW** (endgame): `src/rank_wr.c`, training and grading in one file, on a pool of every server's games
  analysed at 100 visits.

## What a contract is

Every trained model has a contract: the games, the code, the settings and the rules it must keep, written down before
the training and frozen with the result. A training that breaks one of its rules is not released. The contracts here
are the frozen ones without their private parts (local paths and notes); the rules and the numbers are unchanged.
