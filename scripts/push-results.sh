#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob

roots=(artifacts/runs)
if [[ -n ${ANYPREC_ARTIFACT_DIR:-} ]]; then
    roots+=("$ANYPREC_ARTIFACT_DIR/runs")
fi
if [[ -s .anyprec-run/latest ]]; then
    latest=$(<.anyprec-run/latest)
    roots+=("$(dirname -- "$latest")")
fi

declare -A runs=()
for root in "${roots[@]}"; do
    [[ -d $root ]] || continue
    root=$(cd -- "$root" && pwd -P)
    for run in "$root"/anyprec-*; do
        [[ -d $run && ! -L $run && -f $run/task && -f $run/exit ]] || continue
        [[ $(<"$run/task") == pilot && $(<"$run/exit") =~ ^[0-9]+$ ]] || continue
        id=${run##*/}
        if [[ ${runs[$id]:-$run} != "$run" ]]; then
            printf 'Two pilot directories share run ID %s: %s and %s\n' \
                "$id" "${runs[$id]}" "$run" >&2
            exit 1
        fi
        runs[$id]=$run
    done
done
if (( ${#runs[@]} == 0 )); then
    echo "No finished pilot runs found."
    exit 0
fi

# Build on the remote tip using a private Git index. A VM may have unrelated
# staged changes, an uncommitted uv.lock or a different branch checked out.
git fetch --no-tags origin refs/heads/main:refs/remotes/origin/main
base=$(git rev-parse refs/remotes/origin/main)
temp=$(mktemp -d)
export GIT_INDEX_FILE="$temp/index"
trap 'rm -f -- "$temp/index" "$temp/index.lock"; rmdir -- "$temp"' EXIT
git read-tree "$base"
for id in "${!runs[@]}"; do
    run=${runs[$id]}
    for file in "$run"/{task,stage,exit,output.log} "$run"/*.json; do
        [[ -f $file && ! -L $file ]] || continue
        blob=$(git hash-object -w --no-filters -- "$file")
        git update-index --add --cacheinfo "100644,$blob,results/pilots/$id/${file##*/}"
    done
done

tree=$(git write-tree)
if [[ $tree == "$(git rev-parse "$base^{tree}")" ]]; then
    echo "All finished pilot results are already on origin/main."
    exit 0
fi
commit=$(git commit-tree "$tree" -p "$base" -m "Publish completed CPU pilot results")
git push origin "$commit:refs/heads/main"
printf 'Published pilot results to origin/main at %.12s under results/pilots/.\n' "$commit"
