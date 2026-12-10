set shell := ["sh", "-eu", "-c"]
set positional-arguments

export UV_PROJECT_ENVIRONMENT := ".venv"
export GIT_TERMINAL_PROMPT := "0"
export PYTHONNOUSERSITE := "1"

default:
    @just --list

# Start the complete VM baseline or one named stage in detached tmux.
run task="baseline":
    @bash scripts/run.sh start "$1"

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
build: _upstream download

[private]
_upstream:
    @test "$(git ls-files --stage -- third_party/any-precision-llm | cut -d ' ' -f1)" = 160000 || { echo "Missing upstream gitlink. For the initial source export run just init." >&2; exit 1; }
    git submodule update --init --checkout -- third_party/any-precision-llm

[private]
_env:
    @test -f uv.lock || { echo "Missing uv.lock. Run uv lock once on the Linux VM before just build." >&2; exit 1; }
    uv sync --locked --group dev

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
test: _env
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
    rm -rf -- .pytest_cache .ruff_cache
    find anyprec tests -type f -path '*/__pycache__/*.pyc' -delete
    find anyprec tests -depth -type d -name __pycache__ -empty -delete
