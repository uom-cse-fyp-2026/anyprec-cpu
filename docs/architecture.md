# CPU reference architecture

## Lifecycle

| Boundary | Owner | Contract |
| --- | --- | --- |
| Checkout and environment | `justfile`, `pyproject.toml`, `.python-version` and the VM-generated `uv.lock` | Git selects the upstream commit. uv selects CPython 3.11.14 and syncs locked packages into `.venv`. Only Torch uses the explicit CPU index. |
| Experiment identity | `config/model.toml` and `anyprec/config.py` | A full Hub revision, explicit input files, weight digests, prompt and seed describe an experiment. Relative storage overrides are repository-relative. |
| Acquisition | `anyprec/model.py` | Resolve each required file at that revision. Read cached weights to verify SHA-256, fetch misses, and force a fresh transfer for a corrupt cached entry. The Hub manages blob locks, temporary downloads and snapshot links. |
| Inspection | `anyprec/__main__.py` | Report actual CPU features common to the VM's logical processors, environment and cache presence. Only download performs full integrity verification. |
| Reference execution | `anyprec/smoke.py` | Load local weights as FP32, run a forward pass and generate one greedy token. Require finite CPU logits, the declared vocabulary dimension, the original prefix and agreement on the next token ID. |
| Upstream reference | `third_party/any-precision-llm` after initialization | Read-only source for studying the offline algorithm. The reference workflow has no import path into this checkout. |

The model is originally BF16. FP32 eager execution provides an initial numerical reference across x86 CPUs with varying BF16 instruction support. Greedy decoding and a fixed prompt remove sampling from the comparison. Thread scheduling, library versions and ISA choices can still affect floating-point results. The smoke test establishes internal agreement. Neither quality benchmarks nor cross-host bitwise equivalence have been measured.

## Dependency choices

The project selects Torch 2.9.1+cpu, Transformers 4.57.6, huggingface-hub 0.36.2 and safetensors 0.7.0. Transformers 4.57 includes native Qwen3 support and uses the 0.x Hub API. Torch is scoped to its explicit CPU wheel repository to keep CUDA packages out of the Linux environment. Pytest 8.4.2 and Ruff 0.14.14 reside in the development group. The upstream clustering stack belongs to a future offline experiment. [Qwen3 requirements](https://huggingface.co/Qwen/Qwen3-0.6B-Base) · [Transformers release metadata](https://pypi.org/pypi/transformers/4.57.6/json) · [uv PyTorch integration](https://docs.astral.sh/uv/guides/integration/pytorch/)

## Extension points and research assumptions

A larger compatible Qwen3 checkpoint should require a new model manifest and enough memory. A different architecture also needs a supported Transformers auto class and, later, a verified mapping of quantizable modules. Only the initial Linux x86-64 environment is targeted by dependency resolution. AArch64 requires its own CPU-wheel selection, lock coverage and validation.

The proposed next boundary is a project-owned Qwen3 calibration adapter around the pinned upstream implementation. Verify module paths, gradient shapes and per-row codebooks on one decoder block first. Record the calibration data revision, sample selection, seed, dtype, thread count and memory use. Preserve unpermuted parent labels and per-precision lookup tables as a numerical reference. A scalar C++ decoder can then be checked against that reference before introducing SIMD or MLIR/LLVM. Choose a serialized CPU layout after measuring representative inputs. CMake and Ninja enter when native sources exist.
