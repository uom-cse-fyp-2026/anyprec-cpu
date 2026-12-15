"""Offline packed Qwen3 generation and CPU thread configuration."""

import argparse
import os
from time import perf_counter

import torch
from transformers import AutoTokenizer, GenerationConfig, set_seed

from .checkpoint import PRECISIONS, find_parent
from .config import load
from .native import kernel


def configure() -> int:
    available = len(os.sched_getaffinity(0))
    threads = int(os.environ.get("ANYPREC_THREADS", min(8, available)))
    if not 1 <= threads <= available:
        raise ValueError(f"ANYPREC_THREADS must be between 1 and {available}")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    set_seed(load().seed)
    return threads


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bits", type=int, choices=PRECISIONS)
    parser.add_argument("prompt")
    parser.add_argument("directory", nargs="?")
    parser.add_argument("tokens", type=int, nargs="?", default=64)
    args = parser.parse_args()
    if args.tokens <= 0 or not args.prompt.strip():
        parser.error("Provide a nonempty prompt and positive token count")
    configure()
    start = perf_counter()
    parent = find_parent(args.directory)
    verified = perf_counter()
    kernel()
    ready = perf_counter()
    model = parent.load_model(args.bits, backend="scalar")
    loaded = perf_counter()
    print(
        f"{parent.directory} W{args.bits}  verify={verified - start:.3f}s "
        f"library={ready - verified:.3f}s load={loaded - ready:.3f}s"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        parent.directory, local_files_only=True, trust_remote_code=False
    )
    inputs = tokenizer(args.prompt, return_tensors="pt", return_token_type_ids=False)
    generation = GenerationConfig(
        do_sample=False,
        use_cache=True,
        max_new_tokens=args.tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    output = model.generate(**inputs, generation_config=generation, use_model_defaults=False)
    print(tokenizer.decode(output[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()
