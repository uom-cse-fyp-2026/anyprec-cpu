# NeuroMinds · anyprec-cpu

A CPU research baseline for the University of Moratuwa final-year project **Compiler-Directed Adaptive Quantization Framework for Edge LLMs**. The first milestone loads the original Qwen3-0.6B-Base on x86-64 Linux and checks one next-token prediction in FP32. This establishes a reference for later work on nested quantization and CPU kernels. [Any-Precision LLM paper (ICML 2024)](https://proceedings.mlr.press/v235/park24e.html)

## First use on a VM

Use x86-64 Linux with glibc 2.28 or later, a POSIX shell, Git 2.28+, `just` and a current stable `uv` with dependency-group and managed-Python support. The selected CPU wheel targets manylinux_2_28. Allow HTTPS access to GitHub, PyPI, the PyTorch CPU index, Hugging Face and their download hosts on first use. Let uv provide the pinned Python if needed. Neither a C++ toolchain nor a GPU toolkit is required for this milestone. [CPU wheels](https://download.pytorch.org/whl/cpu/torch/) · [uv installation](https://docs.astral.sh/uv/getting-started/installation/) · [just installation](https://just.systems/man/en/packages.html)

For a long VM run, install Bash, `tmux` and `flock` (from util-linux). Start the baseline from the checkout and disconnect from SSH whenever needed. The worker resolves a missing `uv.lock`, then runs build, info, smoke and check in order, stopping at the first failure. Commit the generated lock after the VM checks pass.

```bash
git clone https://github.com/uom-cse-fyp-2026/anyprec-cpu.git
cd anyprec-cpu
just run
just status
just attach
```

Press **Ctrl-b**, then **d** to detach. After reconnecting, use the same checkout and run `just status` or `just attach`. Status shows the stage, outcome, latest output and log path. A finished run retains its exit code and log. A lost session with no recorded exit is reported as interrupted. Each run gets its own directory under `artifacts/runs/` or `$ANYPREC_ARTIFACT_DIR/runs/`. The launcher admits one background run per checkout. A VM reboot ends a tmux session. Rerun `just run` to retry using cached dependencies and weights.

The checkpoint itself is 1,192,135,096 bytes. Its 596 million parameters occupy about 2.22 GiB in FP32, before runtime buffers and loading overhead. As an initial planning estimate, allow 6 GiB of available RAM and 5 GiB of free disk for the checkpoint, environment and installer caches. Measure peak usage on the VM. [Pinned weights](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/model.safetensors)

## Commands

| Command | Operation |
| --- | --- |
| `just` | List public recipes. |
| `just run` | Start the complete baseline in detached tmux. Returns when launched. |
| `just run TASK` | Run one of `build`, `download`, `smoke`, `test` or `check` in the background. The individual recipes below also work synchronously for scripts. |
| `just attach` / `just status` | Open the live session or inspect progress. After completion, both show the result and recent output. |
| `just build` | Check out the pinned submodule, sync the lock into `.venv` and verify or fetch model files. |
| `just download` | Independently sync the environment and fetch missing files or repair damaged weights. Reads existing weights to verify SHA-256. |
| `just info` | Report the OS, CPU architecture, common ISA flags visible to the VM, PyTorch capability, Python executable, package versions and cached file presence. |
| `just smoke` | Load local safetensors and run the one-token CPU check. Prints model revision, seed, dtype and observed token. |
| `just test` | Run offline Pytest cases, including a tiny randomly initialized Qwen3 saved to a temporary directory. |
| `just lint` / `just format` | Run Ruff lint checks or apply its formatter to project Python files. |
| `just check` | Run lint, formatting checks and tests without changing source. |
| `just clean` | Remove Ruff/Pytest caches and bytecode under project source and tests. Models, experiments and the environment are kept. |
| `just init` | One-time maintainer operation for the initial source handoff. |

All project Python runs through `.venv/bin/python`. A repeat build uses `uv sync --locked`, the recorded Git commit and the Hub's existing snapshot. Quantization is a later milestone.

## Model and storage

The default manifest pins `Qwen/Qwen3-0.6B-Base` at `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. The offline runtime uses Transformers' built-in causal LM and tokenizer classes, disables remote code and requires safetensors. The official Hub cache links snapshot entries to content-addressed blobs so multiple operations use one weight file. The public checkpoint needs no token. [Pinned model](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) · [Hub cache layout](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache)

| Setting | Default | Purpose |
| --- | --- | --- |
| `ANYPREC_CONFIG` | `config/model.toml` | Select a manifest with model ID, commit, tokenizer/config files, weight checksums, prompt and seed. |
| `ANYPREC_MODEL_DIR` | `models/` | Set the Hub cache root, for example a persistent VM volume. |
| `ANYPREC_ARTIFACT_DIR` | `artifacts/` | Set the output root for retained background run logs and experiment artifacts. |
| `ANYPREC_SEED` | `42` in the manifest | Override the experiment seed. |

Relative locations resolve from the repository root. Use a persistent location outside the checkout or the default ignored directories for large artifacts. Reserve `.pytest_cache` and `.ruff_cache` for their respective tools. To add a sharded checkpoint, include its index in `files` and each shard with its published SHA-256 in `weights`. The architecture must be available in the installed Transformers release.

## Implementation and validation status

The source handoff includes command recipes, configuration, Hub storage, FP32 smoke inference, tests and the upstream analysis. **No build, lock resolution, model download, inference, lint or test run was executed during preparation.** VM acceptance is pending. A smoke pass checks execution consistency for one prompt. Record the complete output and VM information before reporting an experimental result.

The [experiment plan](docs/experiment.md) describes the proposed comparison with Prototype 00 and the measurements needed to evaluate quantization. See also the [architecture](docs/architecture.md), [upstream analysis](docs/upstream-analysis.md), [third-party notices](THIRD_PARTY.md) and [agent guidance](AGENTS.md).
