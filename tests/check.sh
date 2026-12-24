#!/bin/sh
# tests/check.sh [BIN]: grades the sample game from its saved analysis (tests/sample) with the programs in BIN (default
# bin) and compares every answer, byte for byte, with the saved ones. The answers must be the same on every machine.
# A failure prints what differed, or the failed step's own logs.
#   tests/check.sh BIN --expect    writes the saved answers from this machine's programs (after a change that is meant
#                                  to change them)
set -u
cd "$(dirname "$0")/.."
BIN=${1:-bin}
EXE=; [ -f "$BIN/game_review.exe" ] && EXE=.exe
GORANK_MODELS="$(pwd)/models"; export GORANK_MODELS
W=build/check
rm -rf "$W"; mkdir -p "$W" || exit 1
cp tests/sample/game.sgf tests/sample/raw.jsonl.gz "$W/" || exit 1   # the programs write beside the analysis: work on a copy

fail() {
    echo "FAILED: $1" >&2
    for l in "$W"/*.log "$W"/review/*.log "$W"/cb1/*.log "$W"/rc5/*.log "$W"/one/out/*.log; do
        [ -s "$l" ] && { echo "--- $l" >&2; tail -n 12 "$l" >&2; }
    done
    exit 1
}
"$BIN/game_review$EXE" "$W/review" "$W/game.sgf" --visits 1000 --raw "$W/raw.jsonl.gz" > "$W/game_review.log" 2>&1 || fail game_review
"$BIN/cb1-j-000$EXE" --work "$W/cb1" "$W/raw.jsonl.gz" > "$W/cb1-j-000.csv" 2> "$W/cb1-j-000.log" || fail cb1-j-000
"$BIN/rc5-s-0qw$EXE" --work "$W/rc5" "$W/raw.jsonl.gz" > "$W/rc5-s-0qw.csv" 2> "$W/rc5-s-0qw.log" || fail rc5-s-0qw
cp "$W/rc5/places.csv" "$W/rc5-s-0qw-places.csv" || fail "no places.csv"
# the one command, on a second copy of the analysis: every model's grades in one file
mkdir -p "$W/one" && cp tests/sample/raw.jsonl.gz "$W/one/" || exit 1
"$BIN/goranks$EXE" --raw "$W/one/raw.jsonl.gz" --out "$W/one/out" > "$W/goranks.txt" 2> "$W/goranks.log" || fail goranks
cp "$W/one/out/grades.csv" "$W/grades.csv" || fail "no grades.csv"
cp "$W/review/review.json" "$W/review.json" || fail "no review.json"
cp "$W/review/grades.csv" "$W/ms7-s-0qp.csv" || fail "no grades.csv"

if [ "${2:-}" = "--expect" ]; then
    cp "$W/review.json" "$W/ms7-s-0qp.csv" "$W/cb1-j-000.csv" "$W/rc5-s-0qw.csv" "$W/rc5-s-0qw-places.csv" "$W/grades.csv" tests/sample/
    echo "tests/sample: answers written"; exit 0
fi
failed=0
for f in rc5-s-0qw-places.csv rc5-s-0qw.csv ms7-s-0qp.csv cb1-j-000.csv grades.csv review.json; do
    if cmp -s "$W/$f" "tests/sample/$f"; then echo "same: $f"; continue; fi
    failed=1
    echo "DIFFERENT: $f (saved: $(wc -c < "tests/sample/$f") bytes, this machine: $(wc -c < "$W/$f") bytes)" >&2
    case "$f" in
        *.csv) diff "tests/sample/$f" "$W/$f" | head -n 12 >&2 ;;
        *)  at=$(cmp -l "tests/sample/$f" "$W/$f" 2> /dev/null | head -n 1 | awk '{print $1}')   # one long line: show the place
            at=${at:-1}
            from=$((at > 90 ? at - 90 : 1))
            echo "  first difference at byte $at" >&2
            echo "  saved: $(cut -c"$from"-$((at + 60)) "tests/sample/$f")" >&2
            echo "  here:  $(cut -c"$from"-$((at + 60)) "$W/$f")" >&2 ;;
    esac
done
[ $failed = 0 ] || exit 1
rm -rf "$W"
echo "checked: the sample game is graded as on every other machine"
