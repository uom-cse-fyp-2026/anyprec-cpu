set shell := ["sh", "-eu", "-c"]
set positional-arguments

export UV_PROJECT_ENVIRONMENT := ".venv"
export GIT_TERMINAL_PROMPT := "0"
export PYTHONNOUSERSITE := "1"

default:
    @just --list

# Benchmark a saved parent in tmux. Use 'just run baseline' for the old baseline.
run task="benchmark" directory="":
    @bash scripts/run.sh start "$1" "$2"

# Compare logits and perplexities on the saved pilot windows in tmux.
native-evaluate directory="":
    @bash scripts/run.sh start native-evaluate "$1"

# Generate text offline using the native v1 kernel.
infer bits prompt directory="" tokens="64": _env native
    @.venv/bin/python -m anyprec.infer "$1" "$2" "$3" "$4"

# Configure the portable C++20 library and let Ninja rebuild changed sources.
native:
    @test -f build/build.ninja || cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build build

# Verify the C++ kernel, Python bindings and an available saved projection.
native-test directory="": _env native
    (cd build && ctest --output-on-failure)
    .venv/bin/python -m anyprec.experiment projection "$1"
    .venv/bin/python -m pytest -q tests/test_native.py

# Compare W3–W8 on the VM with a two-hour wall-clock budget.
pilot:
    @bash scripts/run.sh start pilot

# Load a saved standalone parent at W3-W8 and predict one token offline.
parent-smoke bits="4" directory="":
    @test -x .venv/bin/python || { echo "Prepare the project environment first." >&2; exit 1; }
    @.venv/bin/python -m anyprec.checkpoint "$1" "$2"

# Read completed comparisons while the pilot runs or after its deadline.
results:
    @test -x .venv/bin/python || { echo "Environment pending. See just status."; exit 1; }
    @.venv/bin/python -m anyprec.report

# Publish finished pilot runs, including partial results after a timeout.
push-results:
    @bash scripts/push-results.sh

# Attach to the current run, or show the last output if it has finished.
attach:
    @bash scripts/run.sh attach

# Show the latest job, stage, outcome and log location.
status:
    @bash scripts/run.sh status

# One-time maintainer operation for the initial source export.
init:
    sh scripts/initialize.sh

# Synchronize the locked environment, initialize the gitlink and verify the model.
build: _upstream native download

[private]
_upstream:
    @test "$(git ls-files --stage -- third_party/any-precision-llm | cut -d ' ' -f1)" = 160000 || { echo "Missing upstream gitlink. For the initial source export run just init." >&2; exit 1; }
    git submodule update --init --checkout -- third_party/any-precision-llm

[private]
_env:
    @test -f uv.lock || uv lock
    uv sync --locked --group dev --inexact

# Verify local files and fetch missing or damaged model weights.
download: _env
    .venv/bin/python -m anyprec download

# Print host, environment and cached model information.
info: _env
    .venv/bin/python -m anyprec info

# Check greedy decoding against a direct forward pass on CPU.
smoke: _env
    .venv/bin/python -m anyprec smoke

# Run the offline tests, including a tiny Qwen3 checkpoint.
test: _env native
    (cd build && ctest --output-on-failure)
    .venv/bin/python -m pytest

# Run Ruff lint rules.
lint: _env
    .venv/bin/ruff check anyprec tests

# Apply Ruff formatting to project Python sources.
format: _env
    .venv/bin/ruff format anyprec tests

# Check lint, formatting and tests.
check: lint _format_check test

[private]
_format_check: _env
    .venv/bin/ruff format --check anyprec tests

# Clear development-tool caches and generated Python bytecode.
clean:
    @if test -f build/build.ninja; then cmake --build build --target clean; fi
    rm -rf -- .pytest_cache .ruff_cache
    find anyprec tests -type f -path '*/__pycache__/*.pyc' -delete
    find anyprec tests -depth -type d -name __pycache__ -empty -delete
