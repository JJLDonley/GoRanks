# Data formats

What goes into the GoRanks programs and what comes out: the analysis of a game, the tables made from it, the per-move
table the models read, and the graders' output. Source of truth: `src/*.c`, `src/rawin.h`, `src/common.h`,
`models/*/grade.c`.

Conventions for every table below:

- CSV, comma-separated, header line first, UTF-8. Line endings: **CRLF** for every table the C tools write, except
  the grader output on stdout (LF), the analyse features CSV (LF) and the graders' small helper files `sides.csv`,
  `no_labels.csv` (LF).
- Quoting as Python's `csv` writer: a field is quoted only when it holds a comma, quote or line break. Readers inside
  the pipeline (`common.h` `Csv`, `report.c`, `phase_quality.c`) split on commas **without** unquoting, so a `file`
  name with a comma breaks them: keep SGF names comma-free.
- An empty field = not available.
- Numbers as Python prints them (`ai_scores`: `round()` then shortest repr, e.g. `0.0`, `1.0`), or fixed decimals where
  the column says so.
- `file` is always the SGF base name stored in the raw record (`"file"`), not the raw file's name. A side (one game, one
  colour) is keyed by `file,color`; `color` is `B` or `W`.
- Rank columns are numbers on the [rank scale](#rank-scale) unless the column says "label" or "text".

## Raw analysis (.jsonl.gz)

One JSON object per game, one game per line (`\n`), gzip-compressed (or plain: `rawin.h` reads both through zlib).
Written by `analyse --raw RAW.jsonl[.gz]` (appended, flushed per game); read only through `src/rawin.h`
(`ai_scores`, `engine_rank`, `volatility`, `rank_moves`, `rank_repeats_zq`, `viewer_export`). NaN / Infinity may appear (written with
yyjson's `ALLOW_INF_AND_NAN`; readers parse with the same flag).

**File names:** `ai_scores`, `engine_rank` and `volatility` take an input argument as raw only when its name ends in
`.gz` or `.grpk`; any other name is silently ignored (the graders then fail with "nothing scored"). The content is told
apart by its first bytes, not the name.

### Top-level fields

Key order as `analyse` writes it.

| key | type | meaning | read by |
|---|---|---|---|
| `file` | string | SGF base name. Identity of the game everywhere downstream; duplicates removed by it (`RAWIN_SKIP`). Its prefix sets the server in `report.csv`: `kgs*` (any case) kgs, `kd_` pro, `ext_` ext, `fox_` fox, `cgos_` cgos, anything else ogs; `fox_pro_`, `kd_`, `cgos_` allow pro ranks (10–12); `ext_` games get game rows only | all |
| `path` | string | the SGF's path at analysis time (home folder written `~`; in the downloads, relative to the data folder); not read by any tool | none |
| `size` | int | board size. `analyse` writes only 19 (others are skipped); `ai_scores` accepts 1–25 | ai_scores, engine_rank, rank_moves |
| `root` | object | SGF root properties as stripped text, always these 9 keys, `""` when absent: `PB`, `PW` (names), `BR`, `WR` (declared ranks, Fox `10级`/`9段`/`P9段` already turned into `10k`/`9d`/`9p`), `DT` (date; tools use its first 10 characters), `HA` (handicap), `KM` (komi; Fox games rewritten to 0.5 with handicap, 7.5 Chinese, else 6.5), `RU` (rules), `RE` (result, `B+…`/`W+…`) | ai_scores (PB/PW/BR/WR/DT), rank_moves (PB/PW/RE) |
| `moves` | `[[color, point], …]` | the main line, every move: color `"B"`/`"W"`, point in GTP (`"D4"`, columns `A`–`T` without `I`, row 1 at the bottom; `"pass"`) | all |
| `setup` | `[[color, point], …]` | root `AB`/`AW` stones (passes dropped); may be `[]` | ai_scores |
| `profiles` | `[string, …]` | KataGo human-SL profiles, in the order of every `human[t]` list. Rank profiles are `rank_<N>k` / `rank_<N>d`; the tools use only names starting `rank_`. Default (no `--profiles`): 29 profiles `rank_20k` … `rank_1k`, `rank_1d` … `rank_9d`. The models were trained with 17, and `game_review` always asks for these 17: `rank_20k,17k,14k,11k,8k,5k,3k,1k,1d,2d,…,9d`. `rank_9d` is required for difficulty; `rank_5k` for move-cell version 5; exactly 17 rank profiles for dump signals 11–29 | all but volatility |
| `visits` | int | `--visits` of the engine search (default 8; released runs 1000) | none |
| `turns` | `[int, …]` | sampled turns (0-based, ascending): turn `t` = the position before `moves[t]`, i.e. move number `t + 1`. Only non-pass moves by the expected colour are sampled. Must lie in `[0, len(moves))` (`ai_scores` stops the whole run otherwise) | ai_scores, engine_rank |
| `human` | object | `"<t>"` → list with one entry per profile (in `profiles` order): `null` (not analysed) or `[[index, p], …]` | ai_scores, engine_rank, rank_moves |
| `engine` | object | `"<t>"` → one search of the position before `moves[t]` (see below). Present for every sampled turn and the turn after it (`t + 1`, up to `len(moves)` = the final position) | all |
| `candidates` | object | `"<t>"` → `[{move, scoreLead, winrate, visits}, …]`: extra candidate searches. `analyse` always writes `{}` (its `--candidates` is refused); readers treat it as optional | ai_scores, engine_rank |

Object keys `"<t>"` are decimal turn numbers without leading zeros; their order in the file is arrival order, not
numeric.

### `human[t][k]`: one profile's policy at turn t

- `index` = `y * size + x`, `x` from the left (column A = 0), `y` from the **top** (row 19 = 0); `size * size` (361) =
  pass. Example: 60 = D16, 288 = D4, 72 = Q16, 300 = Q4.
- `p`: the profile's policy probability, rounded to 6 decimals.
- Per-profile queries (default mode): the top 24 by `p` (ties by index), then the played move appended if it is not
  among them: at most 25 pairs.
- `--multi` (GoRanks KataGo fork, `humanSLProfiles`): the fork's own list (top 24 plus the played move), up to 26
  pairs kept; when fewer than 24 legal moves exist the list is filled with illegal points of `p = -1`, which every
  reader skips.

### `engine[t]`: one search

```
{"ownership": [361 ints] | null,
 "root":  {"scoreLead", "winrate", "visits", "scoreStdev", "utility"},
 "moves": [{"move", "order", "visits", "winrate", "scoreLead", "scoreStdev", "prior", "lcb", "utility"}, ...]}
```

- **Perspective: Black.** `winrate`, `scoreLead` (points), `utility`, `lcb` and `ownership` are from Black's point of
  view, because `analyse`'s default overrides set `reportAnalysisWinratesAs=BLACK` (verified: White rows of
  `moves.csv` carry the same root win rate as Black rows). Every tool converts to the mover's view itself
  (`sign = +1` for B, `-1` for W; win rate `1 - w` for W). Changing `GORANK_OVERRIDES` away from BLACK makes every
  table wrong.
- `winrate` 0..1; `scoreLead` in points; `visits` counts; `prior` 0..1.
- `moves` sorted by KataGo's `order` (0 = best). Values copied as KataGo sent them; a missing value is `null`.
- `ownership`: `round(ownership * 100)`, -100 (White) .. +100 (Black), row-major from the top-left (A19 first), as the
  human index.
- Losses the tools derive: a candidate's loss = best candidate's value − its value (mover's view; candidates with
  fewer than 4 visits are ignored); the played move's loss = root value at `t` − root value at `t + 1` (mover's view),
  used when it is not a candidate or (ai_scores `loss`) always when `engine[t+1]` exists.

### What analyse runs

`analyse OUT.csv SGF_DIR|FILE|@LIST... [--profiles a,b,...] [--visits 8] [--skip 40] [--sample 30] [--per-phase N]
[--in-flight 8] [--raw RAW.jsonl[.gz]] [--multi]`

- Sampling per colour: moves from `--skip` on, thinned to `--sample` evenly spaced (0 = all); or `--per-phase N` per
  phase (1–60, 61–150, 151+). 19×19 only; games with a move off the board fail.
- KataGo analysis engine, `-human-model` loaded. Defaults (env overrides in brackets): binary
  `katago/windows-opencl/katago.exe` [`GORANK_KATAGO`, dir `GORANK_KATAGO_DIR`], config
  `analysis_example.cfg` [`GORANK_CONFIG`], net `kata1-b18c384nbt-s9996604416-d4316597426.bin.gz` [`GORANK_MODEL`],
  human net `b18c384nbt-humanv0.bin.gz` [`GORANK_HUMAN_MODEL`], overrides
  `numAnalysisThreads=64,numSearchThreadsPerAnalysisThread=1,nnMaxBatchSize=64,reportAnalysisWinratesAs=BLACK,logToStderr=false`
  [`GORANK_OVERRIDES`].
- Queries (rules from `RU`, default japanese; komi from `KM`, default 6.5; full move list; `initialStones` from setup;
  `ignorePreRootHistory=false`): per profile `maxVisits 1, includePolicy, humanSLProfile=<profile>` on the sampled
  turns; one engine query `maxVisits=--visits, includeOwnership` on the sampled turns and the turn after each.
  `--multi`: one query per game with `humanSLProfiles` and `humanSLProfilesTopK 24`.
- The file records `visits` and `profiles`, not the other settings it was made with.

`analyse` also writes `OUT.csv` (LF, one row per sampled turn; a training-feature table, not read by the graders):
`file,player,declared,opponent,date,handicap,move,color,score_before,winrate_before,score_loss,winrate_loss,top_index,top_share`,
then `p_<profile>` (played move's probability) and `pmax_<profile>` (largest probability) per profile. `score_*` and
`winrate_*` are the mover's view (`%.2f` / `%.4f`), losses are before − after; `top_index` = the played move's position
in the candidate order (-1 not listed); `top_share` = its visits / root visits.

### Example (real, KPMC; lists cut to a few items, so the arrays are not complete)

```json
{"file":"ext_KPMC2025_R1_Gonze-Yen.sgf","path":"/data/kpmc/sgf/ext_KPMC2025_R1_Gonze-Yen.sgf","size":19,
 "root":{"PB":"Francois Gonze","PW":"Albert Yen","BR":"5d","WR":"7d","DT":"2025","HA":"","KM":"6.5","RU":"Korean","RE":"W+R"},
 "moves":[["B","D4"],["W","Q16"],["B","D16"],["W","Q3"]],
 "setup":[],
 "profiles":["rank_20k","rank_17k","rank_14k","rank_11k","rank_8k","rank_5k","rank_3k","rank_1k","rank_1d","rank_2d","rank_3d","rank_4d","rank_5d","rank_6d","rank_7d","rank_8d","rank_9d"],
 "visits":1000,
 "turns":[0,1,2,3],
 "human":{"0":[[[60,0.187889],[288,0.180691],[72,0.179284],[300,0.179284]],
               [[300,0.184066],[72,0.177707],[288,0.177015],[60,0.176324]]]},
 "engine":{"20":{"ownership":[-58,-27,-13,40,81,83],
                 "root":{"scoreLead":-0.220189397,"winrate":0.485537325,"visits":1000,"scoreStdev":13.7973024,"utility":-0.0302595553},
                 "moves":[{"move":"C18","order":0,"visits":990,"winrate":0.485530402,"scoreLead":-0.220288681,"scoreStdev":13.7970135,"prior":0.990210891,"lcb":0.482258823,"utility":-0.0302739318}]}},
 "candidates":{}}
```

That record (170 moves, every turn sampled) is 1.7 MB of JSON: 170 `human` keys, 171 `engine` keys (0..170).

### Duplicates

`RAWIN_SKIP=FILE` (game names, one per line; `/dev/null` = none): a `.grpk` record whose `file` is listed, or already
read by this process, is skipped. `RAWIN_NEW=FILE`: names returned are appended there. Both apply to `.grpk` input
only; off when neither is set. The graders set `RAWIN_SKIP=/dev/null`.

## Packed analysis (.grpk)

The same records, packed losslessly behind the magic bytes `GRPK1\n` and one xz stream. Every program reads it through
`src/rawin.h`, which turns each record back into the JSON text above; there is no unpack step. The packer is not part
of this repository: the format exists because the training pool was stored that way (docs/TRAINING.md). Write
`.jsonl.gz`; the programs take either.

## Scored tables

The tables every model reads, made from raw analysis. In a grader the chain is (`common.h` `score()`):

```
ai_scores   scores.csv RAW... --moves moves.csv
engine_rank engine_rank.csv RAW... --levels levels.csv
volatility  volatility.csv RAW...
report      report.csv moves.csv --pros
```

with these environment settings (the thresholds the models were trained at):

| variable | grader value | default | used by | meaning |
|---|---|---|---|---|
| `GORANK_ERROR` | 0.5 | 2 | ai_scores, report | an error: the move lost at least this many points |
| `GORANK_DIFFICULTY` | 0.7 | = `GORANK_ERROR` | ai_scores (points unit), report | a 9d "errs" at this point loss |
| `GORANK_DIFFICULTY_UNIT` | `winrate` | points | ai_scores | difficulty from win-rate loss; adds the `wr_loss` column |
| `GORANK_DIFFICULTY_WR` | 0.025 | 0.025 | ai_scores (winrate unit), report | a 9d "errs" at this win-rate loss |

With the winrate unit, `ai_scores` uses `GORANK_DIFFICULTY_WR` and ignores `GORANK_DIFFICULTY`; `report` uses
`GORANK_DIFFICULTY` only for rows without `wr_loss`.

Two more settings mark the phases of these tables by the length of the game (`src/phase_rule.h`). CB2-J-000's grader
sets both; unset, the marks are 60 and 150 in every game.

| variable | value | used by | meaning |
|---|---|---|---|
| `GORANK_PHASES` | `length` | ai_scores, engine_rank, volatility, rank_mc2s | the phases follow the game's length ([RULES.md](RULES.md)): `moves.csv`'s phase, `volatility.csv`'s phase rows, and a fifth column `game_moves` in `levels.csv` |
| `GORANK_LENGTHS` | a file `file,length` | ai_scores, engine_rank, volatility | each game's length (from `rank_phases --lengths`). A game not listed: its number of moves in the analysis |

### scores.csv

Writer: `ai_scores OUT.csv RAW... [--moves MOVES.csv] [--temperature 1.0] [--floor 0.05] [--declare FILE] [--no-rank]`.
One row per side with at least 10 counted moves (counted: move number 41+, position not decided). CRLF. Not written at
all when no side qualifies (exit 1, "nothing scored").

| column | type | meaning |
|---|---|---|
| `file`, `color` | text | the side |
| `player` | text | `PB` / `PW` |
| `declared` | text | declared rank as in the record (`BR`/`WR`, or `--declare` FILE: `file<TAB>color<TAB>rank` lines); empty when unreadable (the side is then read at the profile its moves fit best) |
| `date` | text | first 10 characters of `DT` |
| `moves` | int | counted moves (the AI-use evidence) |
| `log_bf` | float, 3 dp | natural-log Bayes factor of a two-state (human / assisted) hidden Markov model against "human throughout" |
| `max_post` | float, 4 dp | largest per-move P(assisted) |
| `mean_llr` | float, 4 dp | mean per-move log likelihood ratio (assisted vs human) |
| `assisted_moves` | float, 2 dp | sum of per-move P(assisted) |
| `top1_rate` | 0..1, 3 dp | share of counted moves that are KataGo's first choice or lose at most 0.05 points |
| `critical_moves` | int | counted moves where a human at the declared rank loses ≥ `GORANK_ERROR` points on average |
| `critical_top1_rate` | 0..1, 3 dp | top-move share among them |
| `critical_h_median` | 0..1, 4 dp | median human-policy probability of the played move among them |
| `stretch_moves` | int | longest run of counted moves with P(assisted) > 0.5 |
| `stretch_from`, `stretch_to` | int | its first and last move numbers |

The human profile used for a side: the `rank_` profile nearest the declared rank (`AI`, `Pro`, `Top pro`, any `Np` →
9d); `--no-rank`: always the profile the moves fit best.

### moves.csv (ai_moves.csv)

Writer: `ai_scores ... --moves MOVES.csv` (older tables call it `ai_moves.csv`). One row per analysed turn of
each side that has a `scores.csv` row (sampled turns with `engine[t]` candidates, `human[t]` at the side's profile, and
a root win rate). CRLF. Reader: `report` (by column name; missing optional columns default as noted there).

"Mover's view" = from the player who made the move; "points" = KataGo score lead.

| column | type / unit | meaning |
|---|---|---|
| `file`, `color` | text | the side |
| `declared` | text | as in `scores.csv` |
| `date` | text | first 10 characters of `DT` |
| `move` | int | move number (turn + 1) |
| `phase` | text | `opening` (1–60), `middle` (61–150), `end` (151+) |
| `played` | GTP | the move |
| `engine_best` | GTP | KataGo's first candidate |
| `engine_rank` | int | position of the played move in the candidate order; 0 = best (also when it equals the best under a board symmetry); -1 = not a candidate |
| `accuracy` | 0..100, 1 dp | played move's visits / the most-visited candidate's × 100 (100 when best, 0 when not a candidate); empty without visits |
| `area`, `area_best` | text | region of the played / best move: `corner-tl`, `corner-tr`, `corner-bl`, `corner-br`, `side-top`, `side-bottom`, `side-left`, `side-right`, `center` (4th line is the border); empty for a pass |
| `same_area` | 0/1 | same region; empty when either is missing |
| `liked` | 0/1 | `accuracy` ≥ 10 |
| `direction_error` | 0/1 | `loss` ≥ `GORANK_ERROR` and a different region |
| `local_error` | 0/1 | `loss` ≥ `GORANK_ERROR` in the same region |
| `resolved_play` | 0/1 | played where settled (mean \|ownership\| over the 3×3 ≥ 85) while the best point is not |
| `low_value_area` | 0/1 | different region and `loss` ≥ 1 point |
| `settled_here` | 0..100, 1 dp | mean \|ownership\| over the 3×3 around the played point |
| `forced_faced` | 0/1 | the opponent's previous move was forcing (best reply within distance 2, every move elsewhere loses ≥ 3 points) |
| `forced_error` | 0/1 | forced, answered locally, lost ≥ 2 points |
| `forced_tenuki_error` | 0/1 | forced, played elsewhere, lost ≥ 2 points |
| `forcing_made` | 0/1 | this move forced the opponent |
| `forcing_induced_error` | 0/1 | and the opponent's reply lost ≥ 2 points |
| `shape`, `shape_best` | text | first shape tag of the played / best move (e.g. `open`, `3-3 invasion`); empty when none |
| `same_shape` | 0/1 | same first tag; empty when either is missing |
| `bad_shape` | 0/1 | the played move makes an empty triangle |
| `symmetric` | 0/1 | the played move equals KataGo's best under a board symmetry (positions of ≤ 24 stones) |
| `match` | 0/1 | `accuracy` ≥ 20 |
| `loss` | points, mover's view, 2 dp | root score lead before − after (or the candidate's loss when `engine[t+1]` is missing); may be negative |
| `best_loss_gap` | points, 2 dp | how much the second candidate loses against the best; empty with one candidate |
| `winrate` | 0..1, 3 dp, **Black's view** | root win rate before the move, as stored |
| `p_human` | 0..1, 5 dp | the side's profile's probability of the played move (floor 1e-4) |
| `p_engine` | 0..1, 5 dp | probability an engine-assisted player plays it: softmax(−loss / temperature) over the candidates, mixed with `--floor` spread over the board |
| `human_expected_loss` | points, 2 dp | the profile's policy-weighted mean loss over KataGo's candidates |
| `critical` | 0/1 | `human_expected_loss` ≥ `GORANK_ERROR` |
| `weight` | 3 dp | 0.2 + `human_expected_loss` / 2, capped at 3 |
| `llr` | 4 dp | `weight` × (ln `p_engine` − ln `p_human`) |
| `counted` | 0/1 | AI-use evidence: move number 41+ and not `decided` |
| `decided` | 0/1 | \|root score lead\| > 30 points |
| `coverage` | 0..1, 3 dp | share of the side's non-pass moves with an engine search before and after and every profile |
| `complete` | 0/1 | `coverage` ≥ 1; `report` skips rows with 0 |
| `p_err_1d`, `p_err_5d`, `p_err_7d`, `p_err_9d` | 0..1, 3 dp | probability that the 1d / 5d / 7d / 9d profile picks a move losing ≥ the difficulty threshold (win rate or points, see above); empty when less than 80 % of the 9d profile's probability has a known loss |
| `coverage_9d` | 0..1, 3 dp | that share of the 9d profile's probability |
| `difficulty_rank` | rank | rank at which P(error) falls through 0.5, interpolated between profiles; 10 = harder than every profile; the weakest profile's rank (integer, e.g. -19) when easier than all |
| `wr_loss` | 0..1, 4 dp, mover's view | win-rate drop by the move (root before − after). Present only with `GORANK_DIFFICULTY_UNIT=winrate` (always in graders) |
| `p_assisted` | 0..1, 4 dp | posterior P(assisted) of the hidden Markov model; only on `counted` rows |

### engine_rank.csv

Writer: `engine_rank OUT.csv RAW... [--levels LEVELS.csv] [--moves OUT_MOVES.csv.gz]`. One row per side with at least
one usable position; CRLF. Columns per profile are named from the `rank_` profiles of the **first record of the first
file** (`<p>` = the name without `rank_`, e.g. `20k`), in that order: all inputs must share one profile list.

Usable position: a sampled non-pass move with `engine[t]`, every rank profile in `human[t]`, \|root score lead\| ≤ 30
and a known loss. Losses here are in points (independent of `GORANK_ERROR`), each capped at 30; classes split at 0.5,
2, 5 points; an unsearched move counts as losing max(2, worst searched loss).

| column | type | meaning |
|---|---|---|
| `file`, `color` | text | the side |
| `positions` | int | usable positions |
| `ll_<p>` | float, 4 dp | log-likelihood (natural log) of the played moves' loss classes under profile `p` (class probability = the profile's probability mass on that class, +0.02 smoothing) |
| `xl_rank` | rank, 2 dp | the rank whose expected mean loss equals the side's `mean_loss`, interpolated between profiles; clamped to the weakest / strongest profile |
| `mean_loss` | points, 3 dp | mean capped loss |
| `errors` | int | moves losing ≥ 2 points |
| `xe_<p>` | float, 3 dp | expected number of ≥ 2-point errors under profile `p` (sum over positions) |
| `informative` | int | moves with a level (see `levels.csv`) |
| `qualities` | `;`-list | those levels, in move order |

`--moves` (gzip, optional): `file,color,move,ll_<p>...,error,xe_<p>...,quality` per position.

### levels.csv

Writer: `engine_rank ... --levels LEVELS.csv`. CRLF. One row per informative move.

| column | type | meaning |
|---|---|---|
| `file`, `color` | text | the side |
| `move` | int | move number |
| `level` | rank (`%g`) | the move's quality: among the rank profiles and KataGo itself (level 12), the one for which the played move is closest to its top choice (margin = ln P(top) − ln P(played)); ties to the strongest. Values are profile ranks (e.g. -19, -16, …, 9) or 12. A move every network plays, or with a profile missing, has no row |

### volatility.csv

Writer: `volatility OUT.csv RAW...`. CRLF. Built from root score leads / win rates at consecutive turns where both
exist and \|lead\| ≤ 30. One row per side and phase (`overall`, `opening`, `middle`, `end`) with ≥ 5 of the side's moves
(≥ 10 for `overall`).

| column | type | meaning |
|---|---|---|
| `file`, `color`, `phase` | text | the side and stretch |
| `positions` | int | the side's moves in the stretch |
| `score_swing` | points, 3 dp | mean \|change of the lead\| per move, both players |
| `lead_changes` | int | times the leader flipped (lead crossing from beyond +1 to beyond −1 point, or back), both players |
| `steadiness` | points, 3 dp | population SD of the side's point losses |
| `max_loss` | points, 2 dp | the side's largest single loss (capped at 30) |
| `pl_0` … `pl_4` | int | the side's moves per point-loss class: < 0.5, < 2, < 5, < 10, ≥ 10 |
| `wl_0` … `wl_4` | int | per win-rate-loss class: < 0.02, < 0.05, < 0.10, < 0.20, ≥ 0.20; empty when no win rates |

### report.csv

Writer: `report OUT.csv MOVES.csv... [--pros] [--profile]` (reads `moves.csv` tables, streamed, two passes). CRLF.
Graders pass `--pros`. Rows: totals per band and rank (whole data, and split by era, server and colour), and per game
side; each for `overall` and every phase that has moves.

Inclusion rules:

- A game is left out entirely when a player's declared rank is readable and outside 15k–9d, except ranks 10–12 in a
  pro game (`kd_`, `fox_pro_`, `cgos_` files) or with `--pros`. Unreadable ranks count as in range. **Consequence:** a
  game with a player declared 16k–20k gets no report rows, so the graders give it no grade. When no input game has
  report rows, every grader fails ("no rows to report").
- Rows with `complete` ≠ 1 are skipped.
- Game rows only (never in totals): `ext_` files (unless `--profile`), games whose players' declared ranks are more
  than 2 apart (unless `--profile`), and unranked sides (their `band` and `rank` are empty).

Key columns:

| column | values |
|---|---|
| `level` | `band`, `rank`, `game` |
| `era` | `all`; `pre` (year ≤ 2015), `early` (2016–18), `cur` (2019+); empty on a game row whose `date` has no 4-digit year |
| `server` | `all`, `kgs`, `pro`, `ext`, `fox`, `ogs`, `cgos` (from the `file` prefix) |
| `color` | `all`, `B`, `W` |
| `band` | `K1` (13k–15k), `K2` (10k–12k), `K3` (7k–9k), `K4` (4k–6k), `K5` (1k–3k), `D1-3`, `D4-6`, `D7-9`, `Pro` (10, 11), `AI` (12) |
| `rank` | rank **label** (`15k` … `1k`, `1d` … `9d`, `Pro`, `Top pro`, `AI`); empty on band rows |
| `game` | `<file> <B\|W>` on game rows, else empty |
| `phase` | `overall`, `opening`, `middle`, `end` |

Measures (percentages 0–100 with 1 dp unless said; "pos moves" = rows with `same_area` set):

| column | meaning |
|---|---|
| `games` | distinct game files in the cell |
| `player_games` | distinct sides in the cell (a side = one game, one colour) |
| `moves` | move rows |
| `top1` | fraction 0..1 (3 dp): `engine_rank` 0 or `loss` ≤ 0.1 point (Best Move %) |
| `accuracy` | mean `accuracy` |
| `pos_moves` | pos moves; the next 13 + 27 columns are empty when 0 |
| `same_area_pct`, `direction_err_per100`, `local_err_per100`, `resolved_pct`, `low_value_pct` | % of pos moves |
| `forced_faced` | count; `forced_error_pct`, `forced_tenuki_pct` % of it |
| `forcing_made` | count; `forcing_induced_pct` % of it |
| `same_shape_pct`, `bad_shape_pct` | % of rows with `same_shape` set |
| `area_<A>_played`, `area_<A>_best` | % of pos moves played / best in region `<A>` (9 regions, order as in `moves.csv`) |
| `area_<A>_same` | % of best-in-`<A>` moves played in the same region |
| `match_pct` | % of rows with `accuracy` where `match` = 1 |
| `mean_loss` | points, 2 dp: mean of `loss` clipped to 0..30 (rows without a loss count 0) |
| `error_rate` | % of rows with `loss` ≥ `GORANK_ERROR` |
| `critical` | count; `critical_top1` fraction (3 dp) of them with `engine_rank` 0 |
| `mean_llr` | 3 dp, over counted rows |
| `engine_like_moves` | counted rows with `p_assisted` > 0.5; `engine_like_pct` % of counted rows |
| `difficulty_9d` | mean `p_err_9d` × 100 |
| `hard_positions` | Tough Spots (`p_err_9d` ≥ 0.5) per side |
| `hard_total`, `hard_found` | Tough Spots; those where the played move lost less than a 9d error (`wr_loss` < `GORANK_DIFFICULTY_WR` when present, else `loss` < `GORANK_DIFFICULTY`) |
| `hard_per_100` | Tough Spots per 100 rows |
| `hard_found_pct` | mean over sides of each side's found share |
| `hard_9d_pct` | mean (1 − `p_err_9d`) × 100 over Tough Spots |
| `difficulty_p90` | rank **label** of the 90th-percentile `difficulty_rank` (10 → `Pro`) |
| `ai_like_span` | game rows only: `a–b (n moves)` (en dash U+2013), the longest run of counted moves with `p_assisted` > 0.5 |
| `complete`, `coverage` | game rows only: 1 when the smallest `coverage` is 1; that smallest coverage |

Row order: by band, rank, band rows first, totals before games, games by `<file> <colour>`, then phase.

### quality_phases.csv

Writer: `phase_quality OUT.csv LEVELS.csv...` (from `levels.csv`). `game_review` makes it for the
game page; no grader reads it. CRLF; `file` and `color` written unquoted.

| column | type | meaning |
|---|---|---|
| `file`, `color` | text | the side |
| `phase` | text | `overall`, `opening`, `middle`, `end` |
| `move_quality_raw` | rank, 2 dp | mean `level` of the side's informative moves, levels below -14 counted as -14 |

Rows: first every side's `overall` row (input order), then phase rows for sides with ≥ 5 informative moves in that
phase, in order of first appearance.

## Per-move dump (moves.f32)

Writer: `rank_moves` with `RANK_MOVES_DUMP=FILE` (the graders also set `RANK_MOVES_DUMP_ONLY=1`: dump, then exit).
Readers: every model program (`rank_curves`, `rank_stretch`, `rank_stretch_g`, `rank_mc2s`, `rank_hp`) and the two
rules that rewrite it (`rank_phases`, `rank_repeats_zq`). This table is the models' whole view of a game. No header, no version field.

**Layout:** rows of 45 IEEE-754 binary32 values in the writer's native byte order (`fwrite` of a `float[45]`; the
tools run on x86-64, so **little-endian**). Row stride 180 bytes; file size = rows × 180. Rows are in game-reading order, **not grouped by player**; readers group them by
column 0.

Which moves: for every game whose side is listed (graders: every side), every move `t` (not only `turns`) whose
`engine[t]` has candidates with a score lead and win rate, and whose own values are known (as a candidate, else from
`engine[t+1]`'s root).

| column | meaning |
|---|---|
| 0 | player index → `.players.csv` `index` (exact integer) |
| 1 | phase: 0 opening (turn < 60, moves 1–60), 1 middle (moves 61–150), 2 end |
| 2 + i | signal i (table below) |
| 37 + v | move cell of version v = 0..7 (exact integer) |

Signals (mover's view; "loss" vs KataGo's first candidate at `t`, using the played move's candidate values, or the next
root's when it is not a candidate):

| i | signal |
|---|---|
| 0 | ln(1 + points lost), points lost floored at 0 |
| 1 | win rate lost, clipped 0..1 |
| 2 | 1 = KataGo's first candidate |
| 3 | 1 = first candidate or within 0.1 point of it |
| 4 | the move's visits / the candidates' total visits |
| 5 | candidate position / 20 (capped at 20/20); 1 when not a candidate |
| 6 | 1 = not a candidate |
| 7 | ln(1 + max(0, first candidate's lead − second's)), 0 with one candidate |
| 8 | mover's lead (first candidate's score lead) / 20, clipped −2..2 |
| 9 | mover's win rate (first candidate's) |
| 10 | turn / 300 (turn = move number − 1; `rank_moves --from-dump` recovers it as round(× 300)) |
| 11–27 | log10(P(move) + 1e-4) / 4 under the 17 rank profiles, weakest first (20k … 9d) |
| 28 | the 9d profile's largest listed probability |
| 29 | 1 = human policy present (11–29 filled) |
| 30 | 1 = the move flips the game (mover's win rate from ≥ 50 % to < 50 %) |
| 31 | mover's best win rate so far in the game (before this move) |
| 32 | 1 = blown win (a flip after the mover had been at ≥ 90 %) |
| 33 | game result for the mover: +1 won, −1 lost, 0 unknown (from `RE`) |
| 34 | 1 = repeated blunder (level 6 whose best point equals that of one of the side's previous 2 moves, also blunders) |

Signals 11–29 are filled only when the record has exactly 17 `rank_` profiles (incl. `rank_9d`) and every one lists
the played move's probability; otherwise all are 0 (a record analysed with the default 29 profiles has no human
signals in the dump). Which signals a model reads is in its own README (`models/<NAME>/README.md`).

Cells (`rank_moves` versions; Zhangqi level 1 best … 6 blunder, loss bin of points lost: ≤ 0.25, ≤ 1, ≤ 2, ≤ 4, ≤ 8,
more):

| v | name | value |
|---|---|---|
| 0 | zq | (level − 1) × 6 + loss bin (0..35) |
| 1 | human | zq × 29 + hum |
| 2 | zq_tie | as zq, within 0.1 point of the best counts as best |
| 3 | zq_fix | zq_tie, a win-rate drop with < 0.5 point lost is not an inaccuracy |
| 4 | human_tie | zq_fix × 29 + hum |
| 5 | human_new | zq_fix × 21 + hum_new |
| 6 | human_lead | (zq × 29 + hum) × 6 + lead class × 2 + flip (lead class: mover behind 10+, within 10, ahead 10+) |
| 7 | human_rep | as human (version 7 differs only by leaving repeated blunders out of its tables) |

`hum` = group × 4 + b9 (group: the rank group whose profile liked the move most, 0 = 20k–11k, 1 = 10k–6k, 2 = 5k–1k,
3 = 1d–3d, 4 = 4d–6d, 5 = 7d–9d, 6 = flat (all within 20 %); b9: the 9d profile's probability < 0.02, < 0.10, < 0.40,
higher); 28 = no human policy. `hum_new` = band of ln(P9d / P5k) (< −1, < −0.3, < 0.3, < 1, higher) × 4 + b9; 20 = none.

### DUMP.players.csv

`<DUMP>.players.csv` (next to the dump, e.g. `moves.f32.players.csv`): CRLF, `index,file,color,test`; one row per
player with at least one dumped move. `index` = column 0 of the dump rows; `test` = 1 for `--test` sides (all sides in a
grader), 0 for labelled training sides.

Not to be confused with `<OUT_PREFIX>.players.csv` (e.g. `rm.players.csv`): `file,color,player` (player name from
`PB`/`PW`, commas removed), written by every `rank_moves` run.

## Rank scale

One numeric scale throughout:

| level | number |
|---|---|
| N kyu | 1 − N (1k = 0, 15k = −14, 20k = −19) |
| N dan | N (1d = 1 … 9d = 9) |
| professional games | 10 |
| top professionals' games | 11 |
| AI (KataGo against itself) | 12 |

Fractions lie between levels (2.4 = a strong 2d). Above 9d a grade is written as its digits (10.6), and 12 as AI: a
10.6 says the game was played like the professional games of the training pool, not that the player is one.

Text parsing (`report`, `rank_train`): `k`/`d`/`p` suffix (also `级`/`段`, any case, spaces), `Np` = 9 + N clamped
to 10..12, the words `pro`, `top pro`, `ai`. `ai_scores` reads any `Np`, `AI`, `Pro`, `Top pro` as 9 (it only picks
the 9d human profile). A rank with `?` is unreadable. The declared ranks in a game record are read only to pick that
profile and to file the game in `report.csv`; no model in this repository is given them when it grades.

Phases by move number (1-based): **opening 1–60, middle 61–150, end 151+**; `overall` = the whole game. The scored
tables and `rank_moves` mark every game so. RC5-S-0QW and CB2-J-000 then mark their table by the length of the game
(`rank_phases OUT.f32 MOVES.f32 45 [--lengths LENGTHS.csv]`, [RULES.md](RULES.md): no endgame under 170 moves).
`--lengths` writes `file,length` for every game: its last move in the table. CB2-J-000 makes its scored tables with
the same marks (`GORANK_PHASES`, under "Scored tables"). Minimum moves:

| table / model | rule |
|---|---|
| `scores.csv`, `moves.csv` | a side needs ≥ 10 counted moves (move 41+, position not decided) |
| `volatility.csv` | ≥ 5 of the side's moves in the phase, ≥ 10 overall |
| `quality_phases.csv` | phase rows need ≥ 5 informative moves |
| a model's phase grade | ≥ 20 of the side's moves in the phase; RC5-S-0QW and CB2-J-000: ≥ 10 in the endgame |

## Grader output

One grader per model, the same call and the same columns:

```
bin/rc5-s-0qw [--work DIR] RAW... > grades.csv
bin/ms7-s-0qp [--work DIR] RAW... > grades.csv
bin/cb2-j-000 [--work DIR] RAW... > grades.csv
```

`bin/goranks` runs all three and writes one file, `model,file,color,phase,rank,pm`.

`RAW`: raw analysis files named `*.gz` or `*.grpk` (format above). Output on stdout, **LF** line endings, header
first; one row per side and phase graded:

```
file,color,phase,rank,label,pm
ext_KPMC2025_R6_Park-Yen.sgf,B,overall,9.63,9d,0.45
ext_KPMC2025_R6_Park-Yen.sgf,B,opening,9.05,9d,0.91
ext_KPMC2025_R6_Park-Yen.sgf,B,middle,10.18,pro,0.39
ext_KPMC2025_R6_Park-Yen.sgf,B,end,9.30,9d,0.56
```

| column | type | meaning |
|---|---|---|
| `file`, `color` | text | the side |
| `phase` | text | `overall`, `opening`, `middle`, `end` |
| `rank` | float, 2 dp | the grade, on the [rank scale](#rank-scale). This is the number to use |
| `label` | text | the nearest level as a word (`5k`, `3d`; `pro`, `top pro`, `AI` from 9.5, 10.5, 11.5). Kept for older readers: show `rank` instead |
| `pm` | float, 2 dp | the ± of the grade; how each model makes it is in its README. Empty when the model has none for that row |

A phase needs ≥ 20 of the side's moves (RC5-S-0QW and CB2-J-000: 10 in the endgame). A side with no grade has no row (see the report inclusion rules and the minimum
moves above). Failure: `error: ...` on stderr, exit 1, no rows.

MS7-S-0QP also grades a run of one player's moves (a highlight):

```
bin/ms7-s-0qp --work DIR --stretches LIST.csv > stretches.csv     # DIR: the work folder of a game graded before
```

`LIST.csv`: `file,color,from,to` (move numbers). Output: `file,color,from,to,moves,rank`.

### --work DIR

Keeps the intermediate files in DIR (created if missing, one level). Without it a temporary folder is used and removed
at exit. Contents:

| file | made by |
|---|---|
| `score.log` | all scoring steps' output |
| `scores.csv`, `moves.csv` | ai_scores |
| `engine_rank.csv`, `levels.csv` | engine_rank |
| `volatility.csv` | volatility |
| `report.csv` | report `--pros` |
| `sides.csv`, `no_labels.csv` | the grader (LF): `file,color` per side; an empty label list |
| `rm.log`, `rm.players.csv` | rank_moves |
| `moves.f32`, `moves.f32.players.csv` | rank_moves: the per-move table |
| `moves_ph.f32`, `moves_ph_rz.f32` | rank_phases, rank_repeats_zq: the table RC5-S-0QW and CB2-J-000 read |
| `lengths.csv`, `repeats.tsv` | CB2-J-000: every game's length; the repeated moves found |
| `grade.log` | the model programs' output |

## The review file (review.json)

`game_review` runs every step for one game and writes one JSON file with all a game page shows: the grades, the
highlights, the measures per phase, every move's row, and KataGo's search of every position. Its fields are listed at
the top of `src/game_review.c`. `tests/sample/review.json` is a complete example.
