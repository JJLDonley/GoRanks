# GoRanks

GoRanks grades how well a game of Go was played. It reads KataGo's analysis of every move and answers with a grade
for each player: one for the whole game and one each for the opening, the middle game and the endgame.

A grade measures one performance. It is not the player's rank and it does not depend on who won: a 3d can play a 6d
game, and the better game can be lost. A player's level shows over several games.

## The grade

Grades are numbers on one scale, with fractions between the levels:

| grade | level of play |
|---|---|
| −14 … 0 | 15 kyu … 1 kyu (N kyu = 1 − N) |
| 1 … 9 | 1 dan … 9 dan |
| 10 | professional games |
| 11 | the top professionals' games |
| 12 | AI (KataGo against itself) |

A 7.4 is a game played between the 7d and the 8d games of the training pool. Above 9d the grade is written as its
digits (10.6): it says the game was played like the pool's professional games, not that the player is a professional.

The phases are fixed by move number: opening 1–60, middle game 61–150, endgame 151 on. A phase is graded when the
player made at least 20 moves in it. The overall weighs the phases by the length of the game
([docs/RULES.md](docs/RULES.md)).

## Generation 1: three models

Each model is a different way of reading the same per-move table of a game. They are shipped together so that a game
can be read three ways.

| model | what it is | learns from | trained on |
|---|---|---|---|
| [RC4-S-0QW](models/RC4-S-0QW) | **The base scale.** Statistics only, no network: nine measures of a game, one curve per measure along a single quality scale; a game is placed where it fits all nine curves best | the play alone: no rank, no result | 46,366 sides, KataGo b18 at 1,000 visits |
| [MS7-S-0QP](models/MS7-S-0QP) | **A self-learning scale graded by stretches.** Every move is marked; every run of a player's moves, of every length, is placed on the scale, and the grade is made from all of them. It can also grade any single run of moves (a highlight) | the play alone: no rank, no result | 46,370 sides, KataGo b18 at 1,000 visits |
| [CB1-J-000](models/CB1-J-000) | **Two models joined by phase.** A network trained on pairs of games grades the opening and the middle game; a win-rate-first quality model grades the endgame | opening and middle: which of two games has the higher declared rank. Endgame: the play alone | the two parts' own pools (see its README) |

RC4-S-0QW and MS7-S-0QP build their scale without ever reading a rank. The levels of the training pool are used once,
afterwards, to read a place on the scale as a grade: `levels.csv` and `bars.csv` in the model folders are those
readings, and they can be replaced without touching the model.

What the models have in common, and what they never read, is in [docs/RULES.md](docs/RULES.md).

## Quick start

Build (Linux, or Windows in an MSYS2 UCRT64 shell; the needs are listed at the top of the [Makefile](Makefile)):

```
make          # every program, into bin/
make test     # grades the sample game from its saved analysis; the answers must match to the byte
```

Grade a game. `game_review` runs every step: KataGo's analysis, the tables, the grades.

```
bin/game_review OUT_DIR GAME.sgf --katago /path/to/katago \
    --model kata1-b18c384nbt-s9996604416-d4316597426.bin.gz \
    --human-model b18c384nbt-humanv0.bin.gz \
    --config analysis_example.cfg
```

| written to OUT_DIR | what |
|---|---|
| `raw.jsonl.gz` | KataGo's analysis of every move: 1,000 visits, ownership, and the 17 human profiles. Keep it: every model grades from this file, so a game is analysed once |
| `grades.csv` | MS7-S-0QP's grades: `file,color,phase,rank,label,pm` |
| `review.json` | everything a game page shows: grades, highlights, the measures per phase, every move's row, KataGo's search of every position |

The other models grade the same analysis:

```
bin/cb1-j-000 OUT_DIR/raw.jsonl.gz
bin/ms7-s-0qp OUT_DIR/raw.jsonl.gz
```

```
file,color,phase,rank,label,pm
ext_KPMC2025_R6_Park-Yen.sgf,B,overall,9.63,9d,0.45
ext_KPMC2025_R6_Park-Yen.sgf,B,opening,9.05,9d,0.91
ext_KPMC2025_R6_Park-Yen.sgf,B,middle,10.18,pro,0.39
ext_KPMC2025_R6_Park-Yen.sgf,B,end,9.30,9d,0.56
```

`rank` is the grade and `pm` its ±. `label` is an older column (the nearest level as a word); show `rank`.

**KataGo.** Any KataGo 1.15 or later with its analysis engine, the b18 network the pool was analysed with, and the
human network (the 17 human profiles need it). The models were trained on analysis at 1,000 visits a move; grade games
analysed the same way. The pool is even games on 19×19 of 100 moves or more; other boards are not analysed.

**Without KataGo.** `tests/sample/` holds one game and its saved analysis. Copy the two files somewhere and run
`bin/game_review OUT_DIR game.sgf --raw raw.jsonl.gz`: `--raw` skips the analysis step.

## In another program

The programs are plain command-line tools with files in and files out, so a model is put into another program by
running it:

1. Run `game_review` (or your own KataGo and `analyse`) to get `raw.jsonl.gz`.
2. Run a grader on it and read `rank` and `pm` from its CSV, or read `review.json`.

`bin/` and `models/` must stay side by side; `GORANK_MODELS` names the models folder when they do not.
[Gifu](https://github.com/JJLDonley/Gifu) ships these programs this way and shows `review.json` as its game review.
Every file format is in [docs/FORMATS.md](docs/FORMATS.md).

## What is here

| folder | what |
|---|---|
| `models/` | one folder a model: its weights, its level readings, its contract (how it was built and the rules it keeps), its README |
| `src/` | the programs: the analysis and table steps, and each model's own program (training and grading in one file) |
| `docs/` | [how a game becomes a grade](docs/HOW_IT_WORKS.md), [the rules](docs/RULES.md), [the file formats](docs/FORMATS.md), [how the models were trained](docs/TRAINING.md) |
| `tests/` | the sample game, its analysis and the answers every build must give |
| `third_party/` | yyjson, the JSON reader ([notices](THIRD_PARTY_NOTICES.md)) |

**Not here: the analysed games.** The training pool is tens of thousands of games with a full KataGo search of every
move, far too large for a repository. This repository holds the models, their weights and the source code only.
[docs/TRAINING.md](docs/TRAINING.md) says what the pool was and how a model is rebuilt from a pool of your own.

## The same answer on every machine

The grading programs are built without machine-specific instructions, and `make test` compares the sample game's
whole review with the saved one, byte for byte, on Linux and on Windows.
