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

A 7.4 is a game played between the 7d and the 8d games the models were trained on. Above 9d the grade is written as
its digits (10.6): it says the game was played like professional games, not that the player is a professional.

The phases are fixed by move number: opening 1–60, middle game 61–150, endgame 151 on. A phase is graded when the
player made at least 20 moves in it. The overall weighs the phases by the length of the game
([docs/RULES.md](docs/RULES.md)).

## Generation 1: three models

Each model is a different way of reading the same per-move table of a game. They are shipped together so that a game
can be read three ways.

| model | what it is | learns from | trained on |
|---|---|---|---|
| [RC5-S-0QW](models/RC5-S-0QW) | **The base scale.** Statistics only, no network: nine measures of a game, one curve per measure along a single quality scale; a game is placed where it fits all nine curves best | the play alone: no rank, no result | KataGo B18, 1,000 visits a move |
| [MS7-S-0QP](models/MS7-S-0QP) | **A self-learning scale graded by stretches.** Every move is marked; every run of a player's moves, of every length, is placed on the scale, and the grade is made from all of them. It can also grade any single run of moves (a highlight) | the play alone: no rank, no result | KataGo B18, 1,000 visits a move |
| [CB2-J-000](models/CB2-J-000) | **Two models joined by phase.** A network trained on pairs of games grades the opening and the middle game; a self-learning quality scale grades the endgame | opening and middle: which of two games has the higher declared rank. Endgame: the play alone | KataGo B18, 1,000 visits a move |

RC5-S-0QW and MS7-S-0QP build their scale without ever reading a rank. The levels of the training games are used once,
afterwards, to read a place on the scale as a grade: `levels.csv` and `bars.csv` in the model folders are those
readings, and they can be replaced without touching the model.

What the models have in common, and what they never read, is in [docs/RULES.md](docs/RULES.md).

## Quick start

**1. Get the programs.** Download the package for Linux or Windows from the releases page and unpack it, or build them
(Linux, or Windows in an MSYS2 UCRT64 shell; the needs are listed at the top of the [Makefile](Makefile)):

```
make          # every program, into bin/
make test     # grades the sample game from its saved analysis; the answers must match to the byte
```

**2. Grade a game.** One command analyses the game with KataGo and grades it with every model:

```
bin/goranks GAME.sgf --katago /path/to/katago \
    --model kata1-b18c384nbt-s9996604416-d4316597426.bin.gz \
    --human-model b18c384nbt-humanv0.bin.gz \
    --config analysis_example.cfg
```

```
ext_KPMC2025_R6_Park-Yen.sgf, Black
                  overall      opening       middle      endgame
  RC5-S-0QW     8.8          9.1          8.3          9.4
  MS7-S-0QP     9.6 ±0.5     9.1 ±0.9    10.2 ±0.4     9.3 ±0.6
  CB2-J-000     9.6          9.6          9.7          9.4

ext_KPMC2025_R6_Park-Yen.sgf, White
                  overall      opening       middle      endgame
  RC5-S-0QW    10.0         11.4          9.1         11.1
  MS7-S-0QP    10.1 ±0.3    10.1 ±0.1     9.9 ±0.2    11.0 ±0.6
  CB2-J-000     9.5         10.2          9.4          9.3
```

It writes a folder `GAME.goranks` (or `--out DIR`):

| file | what |
|---|---|
| `raw.jsonl.gz` | KataGo's analysis of every move: 1,000 visits, ownership, and the 17 human profiles. Keep it: every model grades from this file, so a game is analysed once |
| `grades.csv` | every model's grades: `model,file,color,phase,rank,pm` |
| `review.json` | everything a game page shows: grades, highlights, the measures per phase, every move's row, KataGo's search of every position |

The KataGo options can be set once instead, as `GORANK_KATAGO`, `GORANK_MODEL`, `GORANK_HUMAN_MODEL` and
`GORANK_CONFIG`; then `bin/goranks GAME.sgf` is the whole command.

**Grade again without KataGo:** `bin/goranks --raw GAME.goranks/raw.jsonl.gz`. To try the programs with no KataGo at
all, copy `tests/sample/raw.jsonl.gz` somewhere and run that command on the copy.

**One model alone.** Each model has its own grader, which reads the analysis and prints
`file,color,phase,rank,label,pm`:

```
bin/rc5-s-0qw GAME.goranks/raw.jsonl.gz
bin/ms7-s-0qp GAME.goranks/raw.jsonl.gz
bin/cb2-j-000 GAME.goranks/raw.jsonl.gz
```

`rank` is the grade and `pm` its ± (empty when the model has none). `label` is an older column (the nearest level as a word); show `rank`.

**KataGo.** Any KataGo 1.15 or later with its analysis engine, the B18 network, and the
human network (the 17 human profiles need it). The models were trained on analysis at 1,000 visits a move; grade games
analysed the same way. The models are for even games on 19×19 of 100 moves or more; other boards are not analysed.

## In another program

The programs are plain command-line tools with files in and files out, so a model is put into another program by
running it:

1. Run `goranks GAME.sgf --out DIR`.
2. Read `DIR/grades.csv`, or `DIR/review.json` for the whole game page.

Or step by step: `game_review` makes `raw.jsonl.gz`, and each grader reads it.

`bin/` and `models/` must stay side by side; `GORANK_MODELS` names the models folder when they do not.
[Gifu](https://github.com/JJLDonley/Gifu) ships these programs this way and shows `review.json` as its game review.
Every file format is in [docs/FORMATS.md](docs/FORMATS.md).

## What is here

| folder | what |
|---|---|
| `models/` | one folder a model: its weights, its level readings, its contract (how it was built and the rules it keeps), its README |
| `src/` | the programs: the analysis and table steps, and each model's own program (training and grading in one file) |
| `docs/` | [how a game becomes a grade](docs/HOW_IT_WORKS.md), [every input of every model](docs/INPUTS.md), [the rules](docs/RULES.md), [the file formats](docs/FORMATS.md), [how the models were trained](docs/TRAINING.md) |
| `tests/` | the sample game, its analysis and the answers every build must give |
| `third_party/` | yyjson, the JSON reader ([notices](THIRD_PARTY_NOTICES.md)) |

**Not here: the analysed games.** The models were trained on games analysed by KataGo's B18 network at 1,000 visits a
move. Analysed games are far too large for a repository: this one holds the models, their weights and the source code
only. [docs/TRAINING.md](docs/TRAINING.md) says how a model is rebuilt from analysed games of your own.

## The same answer on every machine

The grading programs are built without machine-specific instructions, and `make test` compares the sample game's
whole review with the saved one, byte for byte, on Linux and on Windows.

## Licence

MIT: see [LICENSE](LICENSE). The libraries the programs are built with are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
