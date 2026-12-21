#!/usr/bin/env bash
# Build one reviewable candidate branch per changed dependency, without checking out
# or running any upstream code. The default mode is read-only.
set -euo pipefail
case "${1:-}" in
    '') publish=0 ;;
    --publish)
        [[ "${GITHUB_ACTIONS:-}" == true && "${GITHUB_REPOSITORY:-}" == DemonBigj781/EasyDifussion-Cpp ]] ||
            { echo '--publish is reserved for the EasyDiffusion GitHub workflow' >&2; exit 2; }
        publish=1
        ;;
    *) echo "Usage: $0 [--publish]" >&2; exit 2 ;;
esac
(( $# <= 1 )) || exit 2
cd "$(git rev-parse --show-toplevel)"
base=$(git rev-parse --verify HEAD^{commit})
tmp=$(mktemp -d)
trap 'rm -f -- "$tmp/index" "$tmp/index.lock"; rmdir -- "$tmp"' EXIT
profile() {
    local name=$1 path=$2 approved_url=$3 source_ref=${4:-HEAD} url record meta mode type pinned head ref existing commit
    url=$(git config -f .gitmodules --get "submodule.$name.url")
    [[ "$url" == "$approved_url" && $(git config -f .gitmodules --get "submodule.$name.path") == "$path" ]] ||
        { echo "Unexpected submodule definition: $name" >&2; return 2; }
    record=$(git ls-tree "$base" -- "$path")
    meta="${record%%$'\t'*}"
    read -r mode type pinned <<< "$meta"
    [[ "$mode" == 160000 && "$type" == commit && "$pinned" =~ ^[0-9a-f]{40}$ ]] ||
        { echo "No committed gitlink: $path" >&2; return 2; }
    record=$(git ls-remote --exit-code "$url" "$source_ref")
    read -r head _ <<< "$record"
    [[ "$head" =~ ^[0-9a-f]{40}$ ]] || return 2
    if [[ "$pinned" == "$head" ]]; then printf '%s unchanged %s\n' "$name" "$pinned"; return; fi
    printf '%s %s -> %s (%s)\n' "$name" "$pinned" "$head" "${url%.git}/compare/$pinned...$head"
    (( publish )) || return 0
    ref="refs/heads/upstream-candidates/$name/${pinned:0:12}-${head:0:12}"
    existing=$(git ls-remote --heads origin "$ref")
    if [[ -n "$existing" ]]; then printf 'Already proposed: %s\n' "$ref"; return; fi
    GIT_INDEX_FILE="$tmp/index" git read-tree "$base"
    GIT_INDEX_FILE="$tmp/index" git update-index --cacheinfo "160000,$head,$path"
    tree=$(GIT_INDEX_FILE="$tmp/index" git write-tree)
    commit=$(git -c user.name=github-actions -c user.email=41898282+github-actions[bot]@users.noreply.github.com \
        commit-tree "$tree" -p "$base" -m "Test upstream $name ${head:0:12}")
    git push origin "$commit:$ref"
}
profile stable-diffusion.cpp third_party/stable-diffusion.cpp https://github.com/leejet/stable-diffusion.cpp.git
profile ggml third_party/ggml https://github.com/ggml-org/ggml.git
profile sdkit third_party/sdkit https://github.com/easydiffusion/sdkit.git refs/heads/v3
profile llama.cpp third_party/llama.cpp https://github.com/ggml-org/llama.cpp.git
profile koboldcpp third_party/koboldcpp https://github.com/LostRuins/koboldcpp.git
