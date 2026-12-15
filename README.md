# NeuroMinds · Any-Precision CPU

Run **Qwen3-0.6B-Base** on a Linux CPU and compare how weight precision affects text quality, speed and memory use. No GPU or CUDA is required.

A **parent** is one saved model that supports six weight precisions. **W4** means four bits per quantized weight. You can switch from W3 through W8 without creating six models. The native code uses FP32 arithmetic at every width.

| I want to… | Where to start |
| --- | --- |
| Run this for the first time | [Install the tools](#1-install-the-tools), then [create a parent](#create-a-parent) |
| Use a model someone already prepared | [Reuse a parent](#reuse-a-parent), then [generate text](#4-generate-text) |
| Compare quality and performance | [Run the experiments](#5-run-the-experiments) |
| Understand how the model works | [Architecture](#architecture) |

## 1. Install the tools

Use **x86-64 Linux**. For the pilot, plan for 8 vCPUs, 12–16 GiB RAM and at least 8 GiB free disk. Each additional pilot stores another parent. The first setup needs internet access.

On Ubuntu or Debian, install Git, the C++ compiler, CMake, Ninja and the background job tools.

```bash
sudo apt update
sudo apt install -y git curl ca-certificates build-essential cmake ninja-build tmux util-linux
```

Use CMake 3.16+ and a compiler with C++20 mode and OpenMP. If you already have `uv` and `just`, skip the next block. Otherwise, use the official [uv installer](https://docs.astral.sh/uv/getting-started/installation/) and [just installer](https://just.systems/man/en/pre-built-binaries.html).

```bash
mkdir -p "$HOME/.local/bin"
curl -LsSf https://astral.sh/uv/install.sh | sh
curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to "$HOME/.local/bin"
export PATH="$HOME/.local/bin:$PATH"
uv --version
just --version
```

`just` runs project commands. `uv` manages Python 3.11.14 and dependencies in `.venv`. The commands handle environment setup and activation for you.

## 2. Get the code

For a **new checkout**, clone the branch containing the native CPU commands.

```bash
git clone --branch feature/native-packed-cpu https://github.com/uom-cse-fyp-2026/anyprec-cpu.git
cd anyprec-cpu
just
```

For an **existing checkout**, run these commands from its root instead.

```bash
git fetch origin
git switch feature/native-packed-cpu
git pull --ff-only
just
```

You should see a command list including `infer`, `native-test` and `native-evaluate`. Run the rest of this guide from the directory containing `justfile`.

## 3. Choose one way to get a parent

### Create a parent

A fresh clone includes experiment reports. The model weights stay on the machine that generated them. Start a pilot to create your own parent.

```bash
just pilot
```

The pilot prepares the environment, downloads the original Qwen3 model and WikiText-103 data, then quantizes all 196 transformer projections. It saves the parent **before** comparing all six widths against the Prototype 00 symmetric quantizer.

**Every `just pilot` creates a new parent.** `just build` prepares the original model and compiles C++ without quantizing it. You can start the pilot directly.

#### Monitor a background job

`just pilot`, `just native-evaluate` and `just run` start in a detached tmux session. You can disconnect from SSH and return later. Only one background job can run per checkout.

```bash
just status    # Show the current stage, outcome, log path and recent output
just attach    # Watch live output. Press Ctrl-b, then d to detach
just results   # Show completed measurements for the latest job
```

Wait for `Status: succeeded` before starting another job. The default pilot deadline is 120 minutes including setup. If it times out, look for `Saved W3-W8 parent` in `just results`. A completed `parent/` remains usable. A `parent.incomplete/` directory cannot be loaded.

### Reuse a parent

If a pilot already ran on this machine, the loader selects the newest verified parent automatically. This command lists saved parents in the default location.

```bash
find artifacts/runs -path '*/parent/parent.json'
```

When moving a model to another VM, copy the **entire** `parent/` directory. Keep the matching `samples.json` next to it for quality evaluation.

```text
artifacts/runs/<run-id>/
├── parent/
│   ├── parent.json           # Checkpoint metadata and integrity hashes
│   ├── remaining.safetensors # Embeddings, normalization and other parameters
│   └── …                     # 196 packed projections, tokenizer and configuration
├── samples.json              # Exact tokens used in this pilot
└── output.log                # Job progress and errors
```

For a copy stored elsewhere, replace the example path below. Point to the directory containing `parent.json`. The settings apply to subsequent commands in this shell.

```bash
export ANYPREC_PARENT="$HOME/my-pilot/parent"
export ANYPREC_SAMPLES="$HOME/my-pilot/samples.json"
```

Text generation only needs the parent. If you only have `parent/`, leave `ANYPREC_SAMPLES` unset. Skip `just build` and `just pilot` when reusing a parent. Run `unset ANYPREC_PARENT ANYPREC_SAMPLES` to restore automatic selection.

## 4. Generate text

First, compile the native library and check it against the dense reference. Look for `Passed W3-W8 projection checks`. If the real projection check was skipped, return to step 3.

```bash
just native-test
just infer 4 "The capital of France is"
```

The second command prints the selected parent, loading times and a text continuation. Qwen3-Base completes prompts. Try a different weight precision with the same prompt.

```bash
just infer 6 "The capital of France is"
```

The default limit is 64 new tokens. The optional third and fourth arguments select a specific parent directory and a token limit.

```bash
just infer 4 "Once upon a time" "" 128                        # Default parent
just infer 4 "Once upon a time" "$HOME/my-pilot/parent" 128  # Copied parent
```

## 5. Run the experiments

### Check numerical quality

```bash
just native-evaluate
```

This checks W3–W8 on the original pilot tokens. It compares the native output with the same weights reconstructed in FP32. It also includes the original pretrained model when a matching verified copy is cached. Use `just status` and `just results`. Look for `"passed": true` at every width before benchmarking.

### Measure speed and memory

After evaluation finishes, choose **one** benchmark. Start with W4 for a shorter run.

```bash
ANYPREC_BITS=4 just run
```

For the full W3–W8 comparison, run the following after any previous job finishes.

```bash
just run
```

Each method runs in a fresh process. The default is three measured trials with 128 cached generation steps each. Use `just results` to compare the methods.

| Result | Meaning |
| --- | --- |
| `dense` | Reconstruct the selected weights in FP32 before inference |
| `scalar` | Read the selected bitplanes directly in the C++ kernel |
| `sequential` | Read the same quantized values packed consecutively to measure the effect of layout |
| `fp32` | Original pretrained model in FP32, when available |

**Reading the results.** Higher tokens per second means faster processing. Lower time to first token means less waiting for the response to start. P95 decode latency shows how long slower token steps take. Peak RSS measures the highest resident memory use. For quality, compare perplexity and next-token agreement on the same samples.

Pilot timings use reconstructed FP32 weights. Use `just run` to measure packed execution. See the [experiment protocol](docs/experiment.md#native-experiments) for tolerances, timing definitions and hardware counters.

## Command reference

| Command | What it does |
| --- | --- |
| `just` | List available commands |
| `just build` | Set up the upstream submodule, native library, Python environment and original weights |
| `just download` | Download or verify the original pretrained model |
| `just info` | Show CPU features, package versions and original model availability |
| `just smoke` | Check one prediction on the original model after `just build` |
| `just run baseline` | Run build, info, smoke and checks in the background |
| `just pilot` | Create a new parent and compare quantizers in the background |
| `just native` | Compile changed C++ sources with CMake and Ninja |
| `just native-test` | Test native kernels, a saved projection when available and Python integration |
| `just parent-smoke 4` | Predict one token using the dense W4 reference after environment setup |
| `just infer 4 "Hello"` | Generate text directly from packed W4 weights |
| `just native-evaluate` | Compare quality on the pilot's saved tokens in the background |
| `just run` | Benchmark packed and dense inference in the background |
| `just status` · `just attach` · `just results` | Check progress, watch live output or read the latest measurements |
| `just check` | Run lint, formatting checks, C++ tests and Python tests |
| `just test` · `just lint` · `just format` | Run tests, check Python code or rewrite Python formatting |
| `just clean` | Clear compiled outputs and development caches while keeping models and results |

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| `just` or `uv` is missing after reconnecting | Add `$HOME/.local/bin` to your shell's `PATH` as in step 1 |
| No valid parent found | Check for `parent/parent.json` and set `ANYPREC_PARENT` to its containing directory |
| Missing or mismatched samples | Restore the exact `samples.json` from the pilot that created this parent |
| A run is active | Use `just attach` or `just status` and wait before launching the next job |
| A job failed | Read the last lines and the full `output.log` path shown by `just status` |

Set `ANYPREC_ARTIFACT_DIR` to change where runs are stored and discovered. Set `ANYPREC_MODEL_DIR` to move the download cache location. The defaults are `artifacts/` and `models/`. To limit CPU use for a run, try `ANYPREC_THREADS=4 just run`.

## Publish pilot results

**Maintainers only.** `just push-results` pushes all finished pilot reports, including partial results from timed-out runs, to `origin/main` under `results/pilots/`. Review the logs and JSON files before publishing. The command requires Git author details and push access. It leaves checkpoints, native benchmark results and your staging area untouched.

## Architecture

```mermaid
flowchart TB
    Model["Original Qwen3-0.6B-Base"] --> Pilot["just pilot · calibration and quantization"]
    Data["WikiText-103"] --> Pilot
    Pilot --> Parent["Saved parent · W3–W8<br/>8 bitplanes + FP16 centroid tables"]
    Pilot --> Sym["Prototype 00<br/>symmetric quantization"]
    Pilot --> Samples["Saved evaluation tokens"]
    Parent --> Dense["Dense FP32 reference"]
    Sym --> PilotResults
    Parent --> Native["Native C++20 · 196 projections<br/>selected bitplanes + FP32 arithmetic"]
    Parent --> Control["Sequential packed control"]
    Native --> Text["just infer · text generation"]
    Native --> Tests["just native-evaluate · quality<br/>just run · performance"]
    Control --> Tests
    Dense --> Tests
    Samples --> Tests
    Model -.->|If cached| Tests
    Dense --> PilotResults["Pilot quantizer comparison"]
    PilotResults --> Results["just results"]
    Tests --> Results
    classDef input fill:#e0f2fe,stroke:#0369a1,color:#082f49;
    classDef prepare fill:#e0e7ff,stroke:#4338ca,color:#1e1b4b;
    classDef packed fill:#dcfce7,stroke:#15803d,color:#052e16;
    classDef control fill:#ffedd5,stroke:#c2410c,color:#431407;
    classDef output fill:#fae8ff,stroke:#a21caf,color:#4a044e;
    class Model,Data,Samples input;
    class Pilot,Dense prepare;
    class Parent,Native packed;
    class Sym,Control control;
    class Text,Tests,PilotResults,Results output;
```

[Architecture and checkpoint format](docs/architecture.md) · [Experiment protocol](docs/experiment.md) · [Upstream analysis](docs/upstream-analysis.md) · [Attribution](THIRD_PARTY.md) · [Agent guide](AGENTS.md)
