#!/bin/sh
# Materialize the metadata that is absent from a plain source export.
set -eu
cd "$(dirname "$0")/.."
pin=a3257d02740cc5757c78673da534b0630ff3a4ea
upstream=third_party/any-precision-llm
origin=https://github.com/uom-cse-fyp-2026/anyprec-cpu.git

if [ ! -e .git ]; then
    git init .
    git symbolic-ref HEAD refs/heads/main
fi
if [ "$(git rev-parse --show-toplevel)" != "$(pwd -P)" ]; then
    echo "Run initialization inside the independent anyprec-cpu repository." >&2
    exit 1
fi
if git remote get-url origin >/dev/null 2>&1; then
    git remote get-url origin
else
    git remote add origin "$origin"
fi

git add -- .gitmodules
entry=$(git ls-files --stage -- "$upstream")
case "$entry" in
    "") git update-index --add --cacheinfo "160000,$pin,$upstream" ;;
    "160000 $pin 0"*) ;;
    *) echo "Upstream index entry differs from the reviewed pin: $entry" >&2; exit 1 ;;
esac
git submodule update --init --checkout -- "$upstream"
if [ "$(git -C "$upstream" rev-parse HEAD)" != "$pin" ]; then
    echo "Upstream checkout differs from $pin" >&2
    exit 1
fi
if [ -f uv.lock ]; then
    uv lock --check
else
    uv lock
fi
# Limit this commit to the initial project files even in an existing clone.
set -- .gitattributes .gitignore .gitmodules .python-version AGENTS.md README.md \
    THIRD_PARTY.md anyprec config docs justfile pyproject.toml scripts tests uv.lock "$upstream"
git add -- "$@"
if ! git diff --cached --quiet -- "$@"; then
    git commit --only -m "Initialize NeuroMinds CPU reference workflow" -- "$@"
fi
