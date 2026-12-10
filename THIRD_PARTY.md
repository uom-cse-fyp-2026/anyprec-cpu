# Third-party software, models and research

| Material | Attribution and terms | Where the notice is retained |
| --- | --- | --- |
| Any-Precision LLM implementation | Copyright (c) 2024 SNU ARC Lab. MIT. Reviewed commit `a3257d02740cc5757c78673da534b0630ff3a4ea`. | The complete upstream license is distributed with the pinned submodule in `third_party/any-precision-llm/LICENSE`. Retain upstream notices with any reused source or substantial portion. [Upstream license](https://github.com/SNU-ARC/any-precision-llm/blob/a3257d02740cc5757c78673da534b0630ff3a4ea/LICENSE) |
| Qwen3-0.6B-Base | Qwen team. Apache License 2.0 at the configured revision. | The model manifest includes the publisher's `LICENSE` beside the weights in the local snapshot. [Model terms](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/LICENSE) |
| Any-Precision LLM research | Yeonhong Park, Jake Hyun, Sanglyul Cho, Bonggeun Sim and Jae W. Lee. *Any-Precision LLM: Low-Cost Deployment of Multiple, Different-Sized LLMs*. ICML 2024, PMLR 235, pp. 39682–39701. | Cite the paper in publications using its method. [Proceedings](https://proceedings.mlr.press/v235/park24e.html) |
| SqueezeLLM research | Sehoon Kim et al. *SqueezeLLM: Dense-and-Sparse Quantization*. The upstream implementation uses a sensitivity-weighted clustering seed. | Cite the original method when reporting seed quantization results. [Paper](https://arxiv.org/abs/2306.07629) |

The project-owned justfile, acquisition code, reference smoke check, tests and documentation were written for NeuroMinds. No upstream algorithm source has been copied into the project-owned Python package. Installed Python distributions retain their own licenses and notices. The team has not selected a license for its original code in this handoff.
