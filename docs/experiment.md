# W3–W8 weight-only comparison

## Pilot protocol

Run `just pilot` on the Linux VM. The default 120-minute budget includes setup and downloads. `just results` reads completed measurements, including during an active run. A timeout is reported by `just status`. Slower VMs may finish only part of the sweep.

| Arm | Quantization scope and representation |
| --- | --- |
| FP32 reference | Original pretrained BF16 checkpoint expanded to FP32 |
| Any-Precision | Squared per-window gradients in FP32, sensitivity-weighted W3 seed, five incremental upscales to a W8 parent, FP16 centroid tables at each width |
| Prototype 00 per row | Symmetric signed codes and one FP32 scale per output row at each width |
| Prototype 00 group 32 | Same quantizer, using the prototype's configured 32-input group size |

Every quantized model replaces the query, key, value, output, gate, up and down projection weights in all 28 decoder blocks. Embeddings, tied output head, normalizations, activation dtype, token IDs and eager FP32 arithmetic are shared. The prototype adapter implements its W4 numerical contract and extends the symmetric range to ±(2^(b−1)−1). The preflight checks known packed W4 bytes, rounding, scales, padding and all six widths. [Original quantizer](https://github.com/uom-cse-fyp-2026/prototype-00/blob/f64cb4dcee62c70965b90b127d6408ad7761224a/src/quantization/quantization.cpp) · [Prototype defaults](https://github.com/uom-cse-fyp-2026/prototype-00/blob/f64cb4dcee62c70965b90b127d6408ad7761224a/configs/prototype.json)

The nested arm calls the pinned upstream numerical module directly. FP32 gradient accumulation is a CPU adaptation of the upstream squared-gradient hooks. One fit yields six prefix decoders. Calibration, JIT warm-up and combined seed/upscaling are timed separately. The upstream routine fuses the seed and five splits, so the pilot reports their combined cost. Count the shared parent once across the sweep. The symmetric implementation fits and bit-packs every width separately. Both arms report dense reconstruction time separately.

## Samples and timing

The pilot draws 16 calibration windows of 128 tokens from distinct qualifying paragraphs in WikiText-103's first training shard. It draws 32 disjoint 128-token windows across the held-out test stream. Every arm scores the same 4,064 next-token targets. Token windows, not generated text, define the pairs. The manifest and sample file record the exact setup. [Pinned WikiText dataset](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)

Perplexity uses all within-window next-token targets. Agreement compares their argmax IDs against FP32. KL compares the full next-token distributions at the final position of each window. The early projection comparison uses the original activation rows and reference output of block 0's key projection. Full-model results include propagated errors from all target layers.

Timing uses batch size one, a warm-up and two measured passes over four fixed held-out windows. Each default timing trial prefills 120 tokens, then advances the KV cache with eight identical teacher-forced tokens. Measurements exclude tokenization, model loading and weight preparation. Median and p95 describe these pilot observations. A larger timing study should use more prompts and repeats. These pilot timings cover dense CPU execution. The separate native jobs below use autoregressive decoding.

## Saved evidence

| File in the run directory | Contents |
| --- | --- |
| `manifest.json`, `samples.json` | Git, model, dataset and lock revisions, environment and exact sample IDs as token arrays |
| `fp32.json` | Reference perplexity, per-window losses and timing |
| `projection.json` | Early matched projection errors, updated after each precision |
| `parent-cost.json` | Shared preparation costs and resident parent size |
| `summary.json` | Every completed full-model arm, updated atomically |
| `<method>-w<bits>.json` | Per-window quality and raw timing measurements for that arm |

Per-width storage counts the packed payload plus its scales or centroids. The nested parent stores eight physical planes and six FP16 tables. `parent-cost.json` separates projection payload size from the complete on-disk checkpoint size, which also includes the unchanged model state, tokenizer and headers. The nested preparation time includes calibration, parent fitting and writing and verifying the packed projections. Checkpoint finalization is timed separately. Dense reconstruction timing now includes reading each requested plane prefix and LUT from disk.

## Larger study

The short run is for a first comparison. After checking VM throughput, expand to 256 calibration windows of 512 tokens and every complete held-out test window. Each window is scored independently; its first token and the final incomplete window are excluded. Set a wall-clock allowance appropriate to the measured VM.

```bash
ANYPREC_CAL_WINDOWS=256 ANYPREC_EVAL_WINDOWS=0 ANYPREC_WINDOW=512 \
  ANYPREC_MINUTES=720 just pilot
```

`ANYPREC_THREADS` overrides the default of up to eight available CPU threads. `ANYPREC_SEED` defaults to 42. Run repeated seeds and use paired sequence-level uncertainty intervals before drawing a publication-level conclusion. Report actual packed prefill and decode speed only after the native kernels pass numerical checks.

## Native experiments

Run `just native-test` on the Linux host first. CTest checks all 65,536 half encodings and recovers the exact centroid index with one-hot inputs, including partial warps and exactly sized prefix buffers. With a saved parent the next check runs the real layer-0 key projection at every width on one and 17 seeded vectors. The Python tests cover noncontiguous activations, native and sequential outputs, concurrency, invalid arguments, tiny Qwen3 generation, selection and a mixed-precision cache. The existing upstream packer tests require the pilot dependency group and submodule.

### Quality gate

`just native-evaluate` uses every original held-out token window. It verifies the SHA-256 of the pilot's `samples.json` against `parent.json`. For a copied parent supply `ANYPREC_SAMPLES`. No resampling is permitted. The job keeps reference models in memory for comparisons, so its memory footprint is unsuitable for inference claims.

- Exact checks apply to bit permutation, indices and finite FP16 conversion. The actual projection relative L2 limit is 2e-5. FP32 serial sums and BLAS reductions can round differently, especially around cancellation.
- Full-logit relative L2 includes every vocabulary entry and position, pooled across windows. The initial limit is 5e-4 to allow error propagation through 28 blocks. Perplexity uses summed next-token cross-entropy divided by the number of targets. Its relative deviation limit is 1e-3. These are provisional engineering thresholds, pending VM validation.
- Each `quality-wB.json` records the dense, scalar and sequential scores, plus original FP32 if cached. A failed tolerance stops the sweep after saving that row. Argmax agreement excludes the last position of each window. Near ties can change the winner.

### Timing and memory

After the checks pass, `just run` launches detached jobs serially. Each method and width runs in a fresh process. The coordinator hashes the checkpoint once. The original model is included once if the pinned snapshot is already cached and verified. Each width compares dense reconstruction, direct scalar execution and a conventional sequential non-uniform control. The optimized native arm remains deferred until the scalar path is validated.

| Setting | Default |
| --- | --- |
| `ANYPREC_BITS` | `3,4,5,6,7,8` |
| `ANYPREC_THREADS` | Up to eight CPUs within the process affinity mask |
| `ANYPREC_REPEATS` | Three trials after a short warm-up |
| `ANYPREC_DECODE` | 128 cached autoregressive steps after the first generated token |
| `ANYPREC_PERF` | Probe Linux perf when installed. Set to 0 to disable |
| `ANYPREC_EVENTS` | cycles, instructions, cache references and misses. Override with events exposed by the host PMU |

The benchmark uses the first saved evaluation window, or the configured text prompt when only the standalone parent is available. All methods receive identical prompt IDs. Greedy decoding feeds each prediction back into the cache for a fixed number of steps, even after EOS. A warm-up covers prefill and up to eight steps. TTFT includes prefill and the first argmax. Timed decode includes the model, cache update and greedy selection. It excludes tokenization and printing.

Each run writes `native.json`, projection checks and atomic per-method JSON files under the normal run directory. The worker reports library initialization, loading (including dense reconstruction or control conversion), steady RSS after loading and after trials, Linux peak RSS through the trials, throughput, p50/p95 latency, raw trials and generated IDs. Isolated layer-0 key projection times include binding overhead. Switch samples time changing all scalar views to another precision and back, excluding the next forward. Mapping can defer page faults until inference. Verification and earlier trials may warm the page cache.

Optional perf CSVs cover the entire worker including setup, warm-up and microbenchmarks. Inspect unsupported or multiplexed counters before interpretation. Cache misses do not measure DRAM bytes. Direct traffic measurements need appropriate host events and permissions. No proportional bandwidth or speedup assumption is made.

Use `just status`, `just attach` and `just results` for the current job. The original `just push-results` continues to publish pilot reports only. Native measurements stay local.
