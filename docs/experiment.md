# Comparing any-precision weights with Prototype 00

## What runs today

`just run` prepares the original Qwen3-0.6B-Base checkpoint, records the CPU and package configuration, compares a greedy next token with the FP32 forward-pass argmax, and runs quality checks. It produces a run log. A successful run establishes that the reference path works on this VM. No quantization method, perplexity evaluation or timed benchmark is implemented at this stage.

## First experiment to implement

**Question.** At four weight bits, how much do Prototype 00's symmetric weights and the paper's nested centroid weights change the output of the same Qwen3 projection? How much storage does each representation require?

Prototype 00 uses one FP32 scale per output row and input group. It scales by the group's absolute maximum divided by seven, rounds ties away from zero, clamps to `[-7, 7]` and packs two indices per byte. Its A8 and BF16 executors share those weights. The any-precision method builds a sensitivity-weighted seed, splits clusters and uses prefixes of parent labels with a separate centroid table for each supported precision. [Prototype 00 numerical contract](https://github.com/uom-cse-fyp-2026/prototype-00/blob/f64cb4dcee62c70965b90b127d6408ad7761224a/docs/NUMERICS.md) · [Any-Precision LLM paper](https://proceedings.mlr.press/v235/park24e.html)

| Arm | Weights for the same projection | Purpose |
| --- | --- | --- |
| Reference | Original checkpoint weights expanded to FP32 | Shared reference output |
| Prototype 00 W4 | Symmetric groupwise INT4, using its pinned quantizer | Existing project baseline |
| Independent W4 | Sensitivity-weighted 4-bit clustering fitted directly | Measures the cost of requiring nested clusters |
| Any-precision W4 | 4-bit prefix of an 8-bit parent grown from a 3-bit seed | Proposed method at the matched operating point |

1. Begin with decoder block 0, `self_attn.k_proj`, on the pinned **0.6B Base** model. Export the same weight tensor and capture the exact activation rows once from the pretrained model. Prototype 00's existing Qwen3-8B timings use a different checkpoint. Its quantizer must consume the 0.6B tensor for this comparison. [Prototype 00 implementation](https://github.com/uom-cse-fyp-2026/prototype-00/blob/f64cb4dcee62c70965b90b127d6408ad7761224a/src/quantization/quantization.cpp)
2. As an initial budget, use 128 calibration sequences of 256 tokens and a disjoint set of 128 held-out sequences of the same length. Pin the corpus revision and save sequence IDs, token windows, ordering and seed. Fit sensitivity and codebooks only on calibration data. Reuse the held-out activations across all arms.
3. For the first weight-only comparison use one group per output row for every quantizer, reconstruct all weights into FP32 and use the same FP32 activation tensors and matmul. Then repeat Prototype 00 with its usual group size and report that size. This separates the effect of grouping from the choice of quantizer. Evaluate the authentic Prototype 00 W4/BF16, W4/A8 and adaptive executors in a subsequent activation experiment.
4. Report relative weight error and per-sequence relative projection-output L2 error against the original FP32 projection. Summarize paired differences across held-out sequences, including median, p95 and a paired bootstrap confidence interval. Report bytes for packed codes, scales, tables and padding. For the nested method distinguish the resident eight-bit parent plus all tables from the planes and table needed at W4.
5. Once the single-projection comparison passes, repeat it on attention and MLP projections across early, middle and late blocks. Test other prefixes of the same parent. Full-model held-out perplexity requires a complete quantized model. CPU speed claims require real packed kernels. For those timings, fix thread count, affinity, input shapes and warm-up, then report median and p95 across repeated runs for prefill and decode separately.

Keep each run's model, corpus and code revisions, package lock, seed, CPU, thread settings and per-input measurements with its results. The sample budget above is a proposed starting point. There are no measured Prototype 00 versus any-precision results in this repository yet.
