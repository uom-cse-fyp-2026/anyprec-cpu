# Architecture

The [README diagram](../README.md#architecture) follows the data from the pinned checkpoint to the comparison tables.

| Responsibility | Implementation |
| --- | --- |
| Job lifecycle | The justfile and `scripts/run.sh` start one tmux job per checkout. The pilot has a deadline covering setup and execution. Each run has its own log and results directory. |
| Model acquisition | `config/model.toml`, `anyprec/config.py` and `anyprec/model.py` identify the checkpoint, populate the Hub cache and verify weight hashes. The baseline uses local-only safetensors. |
| Sampling | `anyprec/corpus.py` draws calibration and held-out windows from separate splits of a pinned corpus. Every arm receives the same saved evaluation tokens. |
| Offline quantization | `anyprec/quantizers.py` adapts the pinned upstream seed/upscaling routine and implements the prototype's symmetric numerical contract. Both produce CPU arrays with explicit scale or centroid storage. |
| Experiment | `anyprec/pilot.py` collects squared gradients, generates one parent per matrix and replaces decoder projections at each width. It retains the original weights for independent symmetric fits. |
| Execution and metrics | `anyprec/measure.py` uses the same dense FP32 execution path for all arms. It records held-out quality and warmed batch-one prefill and KV-cached decode timings. |
| Results | Atomic JSON files hold completed comparisons. `anyprec/report.py` displays the latest pilot results through `just results`. |

## Environment

The Linux x86-64 environment uses Python 3.11.14 and Torch 2.9.1 from the explicit CPU wheel index. Transformers 4.57.6 provides native Qwen3 support. The optional pilot dependency group adds NumPy, Numba, Flash1DKMeans and PyArrow. The FP32 smoke path is independent of the upstream quantization package.

## Next execution milestone

Use the saved numerical comparisons to validate scalar C++ decoding of signed codes and centroid indices. Validate projection outputs and full-model logits before timing packed prefill or decode. CMake, Ninja, SIMD and compiler-generated code belong to the native execution milestone. AArch64 also needs wheel coverage and host validation.
