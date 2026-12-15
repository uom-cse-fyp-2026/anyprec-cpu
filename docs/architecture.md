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

## Persistent parent checkpoint

The wire format remains `anyprec-cpu/snu-w3-w8-v1`.

| Member | Contents |
| --- | --- |
| `parent.json` | Versioned format, source revisions, calibration sample digest, projection shapes, tied tensor names and SHA-256 for every payload file |
| `<block>.<projection>.safetensors` | Signed int32 `qweight[8, out, in/32]` and FP16 `lut3` through `lut8`, each shaped `[out, 2**bits]` |
| `remaining.safetensors` | All persistent model state outside the quantized weights, with tied tensors stored once |
| Config, tokenizer and license files | Local model construction, tokenization, generation settings and attribution |

Plane 0 stores the most significant label bit. The writer packs adjacent input columns MSB-first, then calls the pinned upstream word permutation, including its partial-warp case. To reconstruct W4, the reader selects planes 0–3, undoes the permutation, builds four-bit indices and gathers from each output row's W4 table. The packed tensor layout matches upstream. The standalone safetensors directory uses the NeuroMinds loader. The CUDA runtime uses its own container. [Paper, sections 3–4](https://proceedings.mlr.press/v235/park24e.html) · [Pinned upstream packer](https://github.com/SNU-ARC/any-precision-llm/blob/a3257d02740cc5757c78673da534b0630ff3a4ea/any_precision/quantization/pack.py)

```python
from pathlib import Path
from anyprec.checkpoint import Checkpoint

parent = Checkpoint.open(Path("/path/to/parent"))  # verifies all payload hashes once
model = parent.load_model(4, backend="scalar")     # direct packed execution
# parent.load_model(4) retains the original dense oracle
```

Each pilot builds a fresh parent in its run directory. It verifies the saved labels and all six tables for each matrix before publishing the directory by rename. A timeout during construction leaves `parent.incomplete/`; completed parents remain usable even if later evaluation times out. Opening a checkpoint hashes all files. Subsequent decoding reads the requested plane prefix and its LUT.

## Native execution

[Park et al., Section 5](https://arxiv.org/html/2402.10517v4#S5) motivates independently accessible planes in Figure 4. Figures 5 and 6 connect prefix loading to transposition, row-table lookup and fused multiply-accumulate. Figure 8 shows the GPU bit transpose. The CPU expansion table implements that transpose eight input columns at a time. See the pinned [packing code](https://github.com/SNU-ARC/any-precision-llm/blob/a3257d02740cc5757c78673da534b0630ff3a4ea/any_precision/quantization/pack.py), [dequantization](https://github.com/SNU-ARC/any-precision-llm/blob/a3257d02740cc5757c78673da534b0630ff3a4ea/any_precision/modules/kernels/dequant.cuh) and [matrix multiplication](https://github.com/SNU-ARC/any-precision-llm/blob/a3257d02740cc5757c78673da534b0630ff3a4ea/any_precision/modules/kernels/matmul.cuh).

1. The loader constructs the Transformers model on PyTorch's meta device. It restores the unquantized state by assignment, recreates nonpersistent rotary frequencies on CPU and ties the output head. All seven projections per block become `AnyPrecisionLinear` for the scalar backend. Projection parameters never receive dense storage.
2. The module keeps safetensors slice handles for the mapped parent. A W4 selection exposes `qweight[:4]` and `lut4` to the C ABI. A call retains its selection until the synchronous library call returns. Noncontiguous input activations are made contiguous. The library borrows the CPU pointers and PyTorch owns the output.
3. The C++20 scalar kernel treats signed words as bytes on little-endian CPUs. Within each group of at most 128 bytes per row, let `L` be the group length divided by four. Logical byte `part * L + lane` resides at `4 * lane + 3 - part`. Recomputing L for the final group handles partial warps. No extra padding is needed for input widths divisible by 32.
4. A 256-entry expansion table maps one byte to eight independent one-bit lanes. Shift and OR across the requested planes produces eight indices in input order. Each worker converts one row of the selected FP16 LUT into at most 256 FP32 values. It multiplies the selected values directly into FP32 accumulators. Decode handles one vector. Prefill shares the decoded values across tiles of up to eight tokens. OpenMP partitions output rows without cross-thread reductions.
5. The sequential control rearranges the same integer codes in blocks of 32 rows at load time. Fields are contiguous and least-significant bit first. The fixed-width control shares the lookup and accumulation loops. It writes no new checkpoint.

The GPU warp reduction, shared-memory LUT duplication and half2 operations are hardware-specific. This CPU reference uses no mandatory AVX2 or FMA. Host feature reporting is independent of kernel selection. ISA-specific work requires validated scalar results first.

### Explicit precision control

```python
from anyprec.native import set_precision

set_precision(model, 6)
set_precision(model, 5, layer=3)
set_precision(model, 4, layer=3, projection="self_attn.k_proj")
```

Selections are views of the same parent. Call at a synchronized boundary between forwards. Concurrent read-only calls may share an operator. The caller must exclude concurrent forward calls during a model-wide switch. The selector prepares new views before changing any module. It never resets or re-encodes the KV cache. Passing the previous `past_key_values` into the next step retains earlier tokens at their historical settings. The mixed-cache regression compares W3 prefill and W8 decode to a dense W3→W8 reference.

The v1 integrity hashes cover whole files. Verification streams all bytes once, separately from inference. Keep the verified directory immutable throughout a run. Workers check the manifest digest and reuse the coordinator's verification. OS page faults and read-ahead can bring in adjacent pages. Logical prefix size alone cannot establish physical traffic or speedup.
