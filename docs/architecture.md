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

The persistent format below is the reference for a future native CPU kernel.

Use the saved numerical comparisons to validate scalar C++ decoding of signed codes and centroid indices. Validate projection outputs and full-model logits before timing packed prefill or decode. CMake, Ninja, SIMD and compiler-generated code belong to the native execution milestone. AArch64 also needs wheel coverage and host validation.

## Persistent parent checkpoint

| Member | Contents |
| --- | --- |
| `parent.json` | Versioned format, source revisions, calibration sample digest, projection shapes, tied tensor names and SHA-256 for every payload file |
| `<block>.<projection>.safetensors` | Signed int32 `qweight[8, out, in/32]` and FP16 `lut3` through `lut8`, each shaped `[out, 2**bits]` |
| `remaining.safetensors` | All persistent model state outside the quantized weights, with tied tensors stored once |
| Config, tokenizer and license files | Local model construction, tokenization, generation settings and attribution |

Plane 0 stores the most significant label bit. The writer packs adjacent input columns MSB-first, then calls the pinned upstream word permutation, including its partial-warp case. To reconstruct W4, the reader selects planes 0–3, undoes the permutation, builds four-bit indices and gathers from each output row's W4 table. The packed tensor layout matches upstream; the standalone safetensors directory uses the NeuroMinds loader. The CUDA runtime uses its own container. [Paper, sections 3–4](https://proceedings.mlr.press/v235/park24e.html) · [Pinned upstream packer](https://github.com/SNU-ARC/any-precision-llm/blob/a3257d02740cc5757c78673da534b0630ff3a4ea/any_precision/quantization/pack.py)

```python
from pathlib import Path
from anyprec.checkpoint import Checkpoint

parent = Checkpoint.open(Path("/path/to/parent"))  # verifies all payload hashes once
model = parent.load_model(4)                       # CPU model, ready for inference
```

Each pilot builds a fresh parent in its run directory. It verifies the saved labels and all six tables for each matrix before publishing the directory by rename. A timeout during construction leaves `parent.incomplete/`; completed parents remain usable even if later evaluation times out. Opening a checkpoint hashes all files. Subsequent decoding reads the requested plane prefix and its LUT.
