#!/bin/sh
# package.sh DEST [BIN]: what a program needs to run the models, copied into DEST: the programs (DEST/bin) and the
# models' own files (DEST/models: weights and level readings; not their source, not their notes). Nothing is built
# here: BIN (default bin) must hold the programs already. bin/ and models/ must stay side by side in DEST.
set -eu
cd "$(dirname "$0")"
DEST=${1:?usage: package.sh DEST [BIN]}
BIN=${2:-bin}
EXE=; [ -f "$BIN/game_review.exe" ] && EXE=.exe
rm -rf "$DEST/bin" "$DEST/models"
mkdir -p "$DEST/bin" "$DEST/models"
for t in goranks game_review analyse ai_scores report engine_rank volatility phase_quality viewer_export rank_moves rank_repeats \
         rank_phases rank_repeats_zq rank_curves rank_stretch rank_stretch_g rank_mc2 rank_wr rc5-s-0qw ms7-s-0qp cb1-j-000; do
    cp "$BIN/$t$EXE" "$DEST/bin/"
done
cp models/grader.txt "$DEST/models/"
for m in models/*/; do
    m=$(basename "$m"); mkdir -p "$DEST/models/$m"
    for f in models/"$m"/*; do
        case "$f" in *.c|*.h|*.md|*.js|*/contract.json) ;; *) cp "$f" "$DEST/models/$m/" ;; esac
    done
done
cp THIRD_PARTY_NOTICES.md "$DEST/"
cp LICENSE "$DEST/LICENSE.txt"
cp third_party/yyjson/LICENSE "$DEST/LICENSE-yyjson.txt"
echo "packaged into $DEST:"; ls "$DEST/bin" "$DEST/models"
