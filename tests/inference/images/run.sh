#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "$0")" && pwd)"
case "${1:-}" in
    anima|sd15|sdxl) model_case="$1"; shift ;;
    *) printf 'Usage: SD_CLI=/path/to/sd-cli %s {anima|sd15|sdxl}\n' "$0" >&2; exit 2 ;;
esac
if (( $# )); then printf 'Unexpected arguments\n' >&2; exit 2; fi
: "${SD_CLI:?Set SD_CLI to your native sd-cli executable}"
[[ -x "$SD_CLI" && -f "$SD_CLI" ]] || { printf 'Not an executable: %s\n' "$SD_CLI" >&2; exit 2; }
need_file() { [[ -r "$1" && -f "$1" ]] || { printf 'Missing model file: %s\n' "$1" >&2; exit 2; }; }
case "$model_case" in
    anima)
        : "${ANIMA_MODEL:?}" "${ANIMA_ENCODER:?}" "${ANIMA_VAE:?}"
        for path in "$ANIMA_MODEL" "$ANIMA_ENCODER" "$ANIMA_VAE"; do need_file "$path"; done
        args=(--diffusion-model "$ANIMA_MODEL" --llm "$ANIMA_ENCODER" --vae "$ANIMA_VAE")
        ;;
    sd15) : "${SD15_MODEL:?}"; need_file "$SD15_MODEL"; args=(--model "$SD15_MODEL");;
    sdxl) : "${SDXL_MODEL:?}"; need_file "$SDXL_MODEL"; args=(--model "$SDXL_MODEL");;
esac
width=${IMAGE_WIDTH:-512}; height=${IMAGE_HEIGHT:-512}
steps=${IMAGE_STEPS:-4}; seed=${IMAGE_SEED:-42}
for value in "$width" "$height" "$steps"; do
    [[ "$value" =~ ^[1-9][0-9]{0,4}$ ]] || { printf 'Invalid dimension or step count\n' >&2; exit 2; }
done
results=${IMAGE_RESULTS_DIR:-"$here/results"}
mkdir -p -- "$results"
run="$(mktemp -d "$results/$(date -u +%Y%m%dT%H%M%SZ)-${model_case}.XXXXXXXX")"
printf 'Results: %s\n' "$run"
prompt=${IMAGE_PROMPT:-a red teapot on a wooden table by a sunlit window}
"$SD_CLI" "${args[@]}" --prompt "$prompt" --width "$width" --height "$height" --steps "$steps" --seed "$seed" --verbose --output "$run/$model_case.png" 2>&1 | tee "$run/inference.log"
python3 "$here/common/check_png.py" "$run/$model_case.png" "$width" "$height" | tee "$run/integrity.json"
