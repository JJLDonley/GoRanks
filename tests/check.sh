#!/bin/sh
# tests/check.sh [BIN]: grades the sample game from its saved analysis (tests/sample) with the programs in BIN (default
# bin) and compares every answer, byte for byte, with the saved ones. The answers must be the same on every machine.
#   tests/check.sh BIN --expect    writes the saved answers from this machine's programs (after a change that is meant
#                                  to change them)
set -eu
cd "$(dirname "$0")/.."
BIN=${1:-bin}
EXE=; [ -f "$BIN/game_review.exe" ] && EXE=.exe
GORANK_MODELS="$(pwd)/models"; export GORANK_MODELS
W=build/check
rm -rf "$W"; mkdir -p "$W"
cp tests/sample/game.sgf tests/sample/raw.jsonl.gz "$W/"   # the programs write beside the analysis: work on a copy

"$BIN/game_review$EXE" "$W/review" "$W/game.sgf" --visits 1000 --raw "$W/raw.jsonl.gz" > "$W/game_review.log"
"$BIN/cb1-j-000$EXE" --work "$W/cb1" "$W/raw.jsonl.gz" > "$W/cb1-j-000.csv"
cp "$W/review/review.json" "$W/review.json"
cp "$W/review/grades.csv" "$W/ms7-s-0qp.csv"

if [ "${2:-}" = "--expect" ]; then
    cp "$W/review.json" "$W/ms7-s-0qp.csv" "$W/cb1-j-000.csv" tests/sample/
    echo "tests/sample: answers written"; exit 0
fi
failed=0
for f in review.json ms7-s-0qp.csv cb1-j-000.csv; do
    if cmp -s "$W/$f" "tests/sample/$f"; then echo "same: $f"; else echo "DIFFERENT: $f (see $W/$f)" >&2; failed=1; fi
done
[ $failed = 0 ] || exit 1
rm -rf "$W"
echo "checked: the sample game is graded as on every other machine"
