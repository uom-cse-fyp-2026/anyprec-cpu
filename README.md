# NeuroMinds · Any-Precision CPU

Run **Qwen3-0.6B-Base** on a CPU from one **W3–W8** parent. The native C++20 path reads the selected SNU bitplanes and FP16 centroids with FP32 arithmetic. The original dense pilot compares Any-Precision LLM with Prototype 00.

**Validation pending on Linux.** Published pilot timings cover dense reconstruction and execution. No native speedup has been established.

## Architecture

```mermaid
flowchart TB
    VM["Linux CPU · uv + PyTorch"] --> Run["just pilot · detached tmux"]
    Run --> Model["Pinned Qwen3-0.6B-Base<br/>verified safetensors"]
    Run --> Data["Pinned WikiText-103<br/>seeded token windows"]
    Model --> Weights["28 blocks · 7 projections each"]
    Data --> Train["Calibration · train split"]
    Data --> Eval["Evaluation · held-out test split"]
    Weights --> Ref["Original FP32 weights"]
    Train --> Grad["Squared-gradient sensitivity"]
    Weights --> Grad
    Grad --> Parent["Saved W8 parent<br/>8 bitplanes + W3–W8 centroid tables"]
    Weights --> Sym["Prototype 00 symmetric<br/>per row and groups of 32"]
    Parent --> Native["Selected planes + one FP16 table<br/>C++20 · 196 projections"]
    Native --> Generation["Packed prefill + cached decode<br/>FP32 accumulation"]
    Generation --> Verify["Compare logits and perplexity<br/>Measure latency and RSS"]
    Eval --> Verify
    Engine --> Verify
    Verify --> Files
    Parent --> Widths["Reconstruct W3–W8"]
    Sym --> Widths
    Ref --> Engine["Shared dense FP32 CPU execution"]
    Widths --> Engine
    Eval --> Engine
    Engine --> Report["FP32 error · prefill · decode"]
    Parent --> Cost["Preparation time · weight storage"]
    Sym --> Cost
    Cost --> Files["Run artifacts · just results"]
    Report --> Files
    classDef control fill:#e0e7ff,stroke:#4338ca,color:#1e1b4b;
    classDef input fill:#e0f2fe,stroke:#0369a1,color:#082f49;
    classDef nested fill:#dcfce7,stroke:#15803d,color:#052e16;
    classDef uniform fill:#ffedd5,stroke:#c2410c,color:#431407;
    classDef measure fill:#fae8ff,stroke:#a21caf,color:#4a044e;
    class VM,Run control;
    class Model,Data,Weights,Train,Eval,Ref input;
    class Grad,Parent,Native,Generation nested;
    class Verify measure;
    class Sym uniform;
    class Widths,Engine,Report,Cost,Files measure;
```

## Run on the VM

Use x86-64 Linux with Git, `uv`, `just`, Bash, tmux, GNU coreutils and util-linux. Native builds also need CMake 3.16+, Ninja and an OpenMP C++20 compiler such as GCC 11+. The pilot planning estimate is 8 vCPUs, 12–16 GiB RAM and 8 GiB free disk.

### Existing v1 parent

```bash
just native-test
just check
just infer 4 "The capital of France is"
just infer 6 "A transformer model"
just native-evaluate
just status
just results
# After evaluation succeeds
just run
just attach
```

The default is the newest verified parent under `artifacts/runs/*/parent`. Set `ANYPREC_PARENT` or pass a directory, for example `just infer 4 "Hello" /path/to/parent` or `just run /path/to/parent`. Evaluation needs the original sibling `samples.json` or `ANYPREC_SAMPLES`. Native commands never fetch base weights.

Both long jobs run in tmux, one at a time. Start with `ANYPREC_BITS=4 just run` for one width. The default benchmarks all six widths with three trials and 128 cached steps per trial. [Measurement protocol](docs/experiment.md#native-experiments)

### First pilot

```bash
git clone https://github.com/uom-cse-fyp-2026/anyprec-cpu.git
cd anyprec-cpu
just pilot
just status
just results
```

For an existing clone, run `git pull --ff-only` first. The pilot sets up the local environment, checks the quantizer, downloads public inputs and runs for up to **120 minutes**, including setup. Use `just attach` for live output. Detach with **Ctrl-b**, then **d**.

## Results

| Readout | What it measures |
| --- | --- |
| Layer 0 key projection | Median and p95 relative output error at every width |
| Full model | Held-out perplexity change, next-token agreement and final-position KL versus FP32 |
| Preparation | Symmetric fit and packing per width, shared calibration and parent generation for all nested widths |
| CPU inference | Batch-one prefill and cached decode on reconstructed FP32 weights |
| Storage | Codes plus scales or centroids at each width, and total resident parent size |

Results appear under `artifacts/runs/<run-id>/`. A deadline preserves completed rows. The pilot reconstructs dense FP32 weights from the saved planes. Use the separate native benchmark for packed inference.

### Reload the parent offline

A new pilot writes a standalone checkpoint to `<run-dir>/parent/` before the full-model sweep. Copy the whole directory to reuse its bitplanes, centroid tables, tokenizer and remaining weights. Pick a width from 3 to 8:

```bash
just parent-smoke 4                    # newest verified saved parent
just parent-smoke 8 /path/to/parent    # explicit checkpoint, no calibration
```

A reports-only copy needs the corresponding local parent directory. `just push-results` publishes the reports and leaves the checkpoint on the VM. [Checkpoint layout and Python loader](docs/architecture.md#persistent-parent-checkpoint)

Run `just push-results` on the VM to publish all finished pilots to `results/pilots/<run-id>/` on GitHub `main`. A recorded exit code marks a run as finished, including timeouts. The command uploads the available JSON files, log, stage and exit code. It scans the default run directory, the configured artifact directory and the latest job's directory. Repeating it with identical results creates no new commit.

Publishing uses your Git author identity and push access to `origin/main`. The commit is built on the remote tip and leaves your checkout and staging area intact. If another push advances `main` during publication, rerun `just push-results`.

## Commands

| Command | Purpose |
| --- | --- |
| `just pilot` · `just results` | Start the comparison or read completed measurements |
| `just parent-smoke BITS [DIRECTORY]` | Reload the saved parent offline and predict a token |
| `just push-results` | Publish completed and timed-out pilot results to GitHub `main` |
| `just status` · `just attach` | Inspect or attach to the most recent background job |
| `just native-test [DIRECTORY]` | Run CTest, the available real projection check and Python integration tests |
| `just infer BITS PROMPT [DIRECTORY] [TOKENS]` | Generate text offline with the scalar kernel |
| `just native-evaluate [DIRECTORY]` | Compare full logits, agreement and perplexity on saved tokens |
| `just run [DIRECTORY]` | Benchmark packed and dense execution in fresh processes |
| `just run baseline` | Run the original build, info, smoke and checks in tmux |
| `just build` · `just download` | Build C++, sync dependencies and prepare pilot inputs, or fetch the model alone |
| `just info` · `just smoke` | Inspect the CPU and cache or verify one greedy prediction |
| `just test` · `just lint` · `just format` · `just check` | Test, lint, format or run all checks |
| `just clean` | Clear native builds, development caches and bytecode |

The pilot uses a project-local `.venv` and resolves `uv.lock` on the VM. Keep the validated lock with the experiment. Model and artifact locations are configurable through `ANYPREC_MODEL_DIR` and `ANYPREC_ARTIFACT_DIR`.

[Experiment protocol](docs/experiment.md) · [Architecture](docs/architecture.md) · [Upstream analysis](docs/upstream-analysis.md) · [Attribution](THIRD_PARTY.md) · [Agent guide](AGENTS.md)
