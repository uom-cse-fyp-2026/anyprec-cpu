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

Timing uses batch size one, a warm-up and two measured passes over four fixed held-out windows. Each default timing trial prefills 120 tokens, then advances the KV cache with eight identical teacher-forced tokens. Measurements exclude tokenization, model loading and weight preparation. Median and p95 describe these pilot observations. A larger timing study should use more prompts and repeats. These are dense CPU measurements; the packed-kernel milestone will measure native low-bit execution.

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
