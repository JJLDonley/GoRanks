# How the models were trained

Trained on games analysed by KataGo's B18 network (`kata1-b18c384nbt-s9996604416-d4316597426`) at 1,000 visits a
move. Each search kept the ownership of every point, and the 17 human profiles of `b18c384nbt-humanv0` were asked
about every position.

The analysed games are not in this repository: a full search of every move of that many games is far too large. This
page says how each model is rebuilt from analysed games of your own.

RC5-S-0QW and MS7-S-0QP never read a rank. The levels of the games are used afterwards, to read the finished scale as
grades.

## From your own games

1. **Analyse** every game, every move: `bin/analyse OUT.csv SGF_DIR --visits 1000 --skip 0 --sample 0 --raw RAW.jsonl.gz`
   with the 17 profiles
   (`--profiles rank_20k,rank_17k,rank_14k,rank_11k,rank_8k,rank_5k,rank_3k,rank_1k,rank_1d,rank_2d,rank_3d,rank_4d,rank_5d,rank_6d,rank_7d,rank_8d,rank_9d`).
   KataGo is named by `GORANK_KATAGO`, `GORANK_CONFIG`, `GORANK_MODEL`, `GORANK_HUMAN_MODEL`.
2. **Score** the analysis: `ai_scores`, `engine_rank`, `volatility`, `report`, with the settings in
   [FORMATS.md](FORMATS.md), "Scored tables".
3. **Write the per-move table**: `rank_moves` with `RANK_MOVES_DUMP=moves.f32` (45 numbers a move) and the list of
   sides. The graders' `--work DIR` shows every call and keeps every file of these three steps for one game.
4. **Train** the model on the table, as below.
5. **Read the scale**: place your games with the finished model and write the level table (`levels.csv`,
   `bars.csv`): for each phase and level, the average or median place of that level's games, made to rise.

## RC5-S-0QW

```
bin/rank_phases     moves_ph.f32    moves.f32    45
bin/rank_repeats_zq moves_ph_rz.f32 moves_ph.f32 45 RAW... --keep 20,20,10
bin/rank_curves build RC5-S-0QW moves_ph_rz.f32 45 SIDES.csv OUT/
```

The first two lines mark the phases by the length of the game and count the same mistake made again once
([RULES.md](RULES.md)); `RAW...` are the analysis files (or `@LIST`, a text file of them). `SIDES.csv` lists the
sides to build from (`file,color`; nothing else is read). There is no chance in this build: the same table gives
the same `model.json`, in a few seconds.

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
- **MS4-M-0QW** (endgame): `src/rank_wr.c`, training and grading in one file. This part was trained on analysis
  at 100 visits a move.

## What a contract is

Every trained model has a contract: the games, the code, the settings and the rules it must keep, written down before
the training and frozen with the result. A training that breaks one of its rules is not released. The contracts here
are the frozen ones without their private parts (local paths and notes); the rules and the numbers are unchanged.
