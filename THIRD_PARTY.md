# Third-party software, models and research

| Material | Attribution and terms | Where the notice is retained |
| --- | --- | --- |
| Any-Precision LLM implementation | Copyright (c) 2024 SNU ARC Lab. MIT. Reviewed commit `a3257d02740cc5757c78673da534b0630ff3a4ea`. | The complete upstream license is distributed with the pinned submodule in `third_party/any-precision-llm/LICENSE`. Retain upstream notices with any reused source or substantial portion. [Upstream license](https://github.com/SNU-ARC/any-precision-llm/blob/a3257d02740cc5757c78673da534b0630ff3a4ea/LICENSE) |
| Qwen3-0.6B-Base | Qwen team. Apache License 2.0 at the configured revision. | The model manifest includes the publisher's `LICENSE` beside the weights in the local snapshot. [Model terms](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/LICENSE) |
| Any-Precision LLM research | Yeonhong Park, Jake Hyun, Sanglyul Cho, Bonggeun Sim and Jae W. Lee. *Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs*. ICML 2024, PMLR 235, pp. 39682–39701. | Cite the paper in publications using its method. [Proceedings](https://proceedings.mlr.press/v235/park24e.html) |
| SqueezeLLM research | Sehoon Kim et al. *SqueezeLLM: Dense-and-Sparse Quantization*. The upstream implementation uses a sensitivity-weighted clustering seed. | Cite the original method when reporting seed quantization results. [Paper](https://arxiv.org/abs/2306.07629) |

The pilot imports the upstream numerical module from the pinned submodule. The Qwen3 calibration adapter, symmetric W3–W8 implementation, measurement code and run controls are project-owned. The W4 contract and group/tail test case follow [NeuroMinds Prototype 00](https://github.com/uom-cse-fyp-2026/prototype-00/tree/f64cb4dcee62c70965b90b127d6408ad7761224a). The other five symmetric widths are extensions implemented here.

WikiText-103 supplies calibration and evaluation text. The dataset card records CC BY-SA 3.0 and GFDL terms. Sample manifests contain tokenized corpus excerpts and should retain dataset attribution if shared. [Dataset and licensing](https://huggingface.co/datasets/Salesforce/wikitext)

Installed distributions retain their own notices. The team has not selected a license for its original code.

The C++20 inference code is a project-owned implementation of the execution strategy in Park et al., Section 5. Its addressing follows the pinned SNU-ARC packer. The CUDA sources remain in the original submodule under their MIT license. See [architecture](docs/architecture.md#native-execution) for the implementation references.
