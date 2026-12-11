#!/usr/bin/env bash
# Reuse one verified native middleware build; never touch the running server.
set -euo pipefail
base="$(cd -- "$(dirname -- "$0")" && pwd)"
suite=(sd15 sdxl anima)
case "$#" in
  0) ;;
  1) case "$1" in sd15|sdxl|anima) suite=("$1");; *) echo "Usage: $0 [sd15|sdxl|anima]" >&2; exit 2;; esac;;
  *) echo "Usage: $0 [sd15|sdxl|anima]" >&2; exit 2;;
esac
build="${ED_MIDDLEWARE_BUILD:-/mnt/xavier-ssd/build/ed-migration/vae-probe/real-model-cuda.ugNSLm2Z/build}"
backend="${ED_TEST_BACKEND:-cuda0}"
steps="${ED_TEST_STEPS:-4}"
limit="${ED_TEST_TIMEOUT:-240}"
threads="${ED_TEST_THREADS:-4}"
if [[ ! $backend =~ ^(cuda0|cpu)$ || ! $steps =~ ^[1-9][0-9]?$ ||
      ! $limit =~ ^[1-9][0-9]{0,2}$ || ! $threads =~ ^([1-9]|[12][0-9]|3[0-2])$ ]]; then
    echo 'Invalid backend, steps, timeout, or thread count' >&2; exit 2
fi
cache="$build/CMakeCache.txt"
test -r "$cache" || { echo 'Set ED_MIDDLEWARE_BUILD to a compiled middleware build directory.' >&2; exit 2; }
src="$(sed -n 's/^stable-diffusion_SOURCE_DIR:[^=]*=//p' "$cache")"
cxx="$(sed -n 's/^CMAKE_CXX_COMPILER:[^=]*=//p' "$cache")"
cxx="${CXX:-$cxx}"
test -r "$src/include/stable-diffusion.h" && test -x "$cxx" || exit 2
if [[ $backend == cuda0 ]] && ! grep -qx 'GGML_CUDA:BOOL=ON' "$cache"; then
    echo 'The chosen middleware was not built with CUDA.' >&2; exit 2
fi
mkdir -p "$base/results"
run="$(mktemp -d "$base/results/$(date -u +%Y%m%dT%H%M%SZ).XXXXXXXX")"
mkdir "$run/logs"
printf 'case\tstatus\toutput_or_reason\n' >"$run/summary.tsv"
printf 'Run directory: %s\n' "$run"
printf 'build=%s\nbackend=%s\nsteps=%s\n' "$build" "$backend" "$steps" >"$run/logs/run-info.txt"
gc="$build/ggml/src"
libs=("$build/diffusion/libstable-diffusion.a")
if [[ -r "$gc/ggml-cuda/libggml-cuda.so" ]]; then
    cuda="${ED_CUDA_HOME:-/usr/local/cuda}"
    stub="$cuda/targets/$(uname -m)-linux/lib/stubs/libcuda.so"
    if [[ ! -r $stub ]]; then stub="$cuda/lib64/stubs/libcuda.so"; fi
    test -r "$stub" || { echo 'CUDA link stub missing; set ED_CUDA_HOME.' >&2; exit 2; }
    export LD_LIBRARY_PATH="$cuda/lib64:$cuda/targets/$(uname -m)-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    libs+=("$stub" "$gc/ggml-cuda/libggml-cuda.so")
fi
libs+=("$gc/libggml.so" "$gc/libggml-cpu.so" "$gc/libggml-base.so")
if ! "$cxx" -std=c++17 -O2 -I"$src/include" "$base/common/probe.cpp" "${libs[@]}" \
     -pthread -Wl,-rpath,"$gc:$gc/ggml-cuda" -o "$run/logs/probe" >"$run/logs/build.log" 2>&1; then
    cat "$run/logs/build.log" >&2; exit 2
fi
status=0
record() {
    printf '%s\t%s\t%s\n' "$1" "$2" "$3" >>"$run/summary.tsv"
    printf '%s: %s (%s)\n' "$1" "$2" "$3"
}
for f in "${suite[@]}"; do
    llm=-; vae=-
    case "$f" in
        sd15) model="${ED_SD15_MODEL:-/mnt/xavier-ssd/build/projects/animatediff-test-assets/Dreamshaper.safetensors}"; size=512;;
        sdxl) model="${ED_SDXL_MODEL:-/mnt/xavier-ssd/horde-worker-models/compvis/albedo_base_xl.safetensors}"; size=1024;;
        anima) model="${ED_ANIMA_MODEL:-}"; llm="${ED_ANIMA_LLM:-}"; vae="${ED_ANIMA_VAE:-}"; size=512;;
    esac
    invalid() { [[ ! -f "$1" || ! -r "$1" ]]; }
    if invalid "$model" || { [[ $f == anima ]] && { invalid "$llm" || invalid "$vae"; }; }; then
        msg='Set ED_SD15_MODEL to a local SD 1.5 checkpoint'
        [[ $f != sdxl ]] || msg='Set ED_SDXL_MODEL to a local SDXL checkpoint'
        [[ $f != anima ]] || msg='Anima needs local ED_ANIMA_MODEL, ED_ANIMA_LLM, and ED_ANIMA_VAE files'
        record "$f" BLOCKED "$msg"; status=1; continue
    fi
    if timeout "$limit" nice -n 10 "$run/logs/probe" "$f" "$model" "$run/logs/$f.npy" \
        "$llm" "$vae" "$size" "$steps" "$threads" "$backend" >"$run/logs/$f.log" 2>&1; then
        denoiser='(unet|diffusion|dit)'
        [[ $f != anima ]] || denoiser='^anima'
        if [[ $backend == cuda0 ]] && \
           ! { grep -iEq "${denoiser}.*compute buffer.*on CUDA0" "$run/logs/$f.log" &&
               grep -iEq 'vae.*compute buffer.*on CUDA0' "$run/logs/$f.log"; }; then
            record "$f" FAIL 'GPU execution of denoising and VAE not verified'; status=1; continue
        fi
        if python3 "$base/common/to_png.py" "$run/logs/$f.npy" "$run/$f.png" "$size" \
            >>"$run/logs/$f.log" 2>&1; then
            rm -f -- "$run/logs/$f.npy"
            record "$f" PASS "$f.png"
        else
            record "$f" FAIL 'PNG verification failed; see case log'; status=1
        fi
    else
        code=$?; record "$f" FAIL "inference exited $code; see case log"; status=1
    fi
done
exit "$status"
