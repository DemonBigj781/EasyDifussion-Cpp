#!/usr/bin/env bash
# Evaluate one completed native AnimateDiff GIF, never submit to the live server.
set -euo pipefail
base="$(cd -- "$(dirname -- "$0")" && pwd)"
if [[ $# != 5 ]]; then
    echo "Usage: $0 CLIP.gif EXPECTED_WIDTH EXPECTED_HEIGHT EXPECTED_FRAMES EXPECTED_FPS" >&2
    exit 2
fi
mkdir -p "$base/results"
run="$(mktemp -d "$base/results/$(date -u +%Y%m%dT%H%M%SZ).XXXXXXXX")"
mkdir "$run/logs"
printf 'case\tintegrity\tvisual_review\toutput_or_reason\n' >"$run/summary.tsv"
printf 'Run directory: %s\n' "$run"
if [[ ! -f "$1" || ! -r "$1" ]]; then
    printf 'animatediff\tBLOCKED\tUNREVIEWED\tGIF missing or unreadable\n' >>"$run/summary.tsv"
    exit 2
fi
if ! python3 -c 'from PIL import Image' >"$run/logs/dependency.log" 2>&1; then
    printf 'animatediff\tBLOCKED\tUNREVIEWED\tPillow unavailable\n' >>"$run/summary.tsv"
    exit 2
fi
cp -- "$1" "$run/animatediff.gif"
status=0
python3 "$base/common/check_gif.py" "$run/animatediff.gif" "$run" \
    --width "$2" --height "$3" --frames "$4" --fps "$5" \
    >"$run/logs/animatediff.log" 2>&1 || status=$?
cat "$run/logs/animatediff.log"
case "$status" in
    0) printf 'animatediff\tPASS\tUNREVIEWED\tintegrity.json\n' ;;
    1) printf 'animatediff\tFAIL\tUNREVIEWED\tintegrity.json\n' ;;
    *) printf 'animatediff\tBLOCKED\tUNREVIEWED\tsee logs/animatediff.log\n' ;;
esac >>"$run/summary.tsv"
exit "$status"
