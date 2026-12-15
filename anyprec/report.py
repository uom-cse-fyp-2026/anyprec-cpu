"""Read the atomically published files, including while a pilot is running."""

import json
from pathlib import Path

from .config import ROOT


def main() -> None:
    latest = ROOT / ".anyprec-run/latest"
    if not latest.exists():
        raise SystemExit("No run recorded. Start the comparison with just pilot.")
    directory = Path(latest.read_text().strip())
    task = (directory / "task").read_text().strip()
    if task in {"native-evaluate", "benchmark"}:
        print(directory)
        for path in sorted(directory.glob("*-w*.json")):
            data = json.loads(path.read_text())
            if "trials" in data:
                del data["trials"]
            print(path.stem, json.dumps(data))
        return
    if task != "pilot":
        raise SystemExit("The latest job is a baseline. Start the comparison with just pilot.")
    print(directory)
    if (directory / "parent/parent.json").is_file():
        print(f"Saved W3-W8 parent: {directory / 'parent'}")
    fp32 = directory / "fp32.json"
    if fp32.exists():
        print(f"FP32 perplexity {json.loads(fp32.read_text())['perplexity']:.4f}")
    preview = directory / "projection.json"
    if preview.exists():
        print("\nLayer 0 k_proj | relative output L2")
        print("bits method           median       p95   fit(s)*")
        for row in json.loads(preview.read_text()):
            print(
                f"{row['bits']:4} {row['method']:14} "
                f"{row['p50_relative_l2']:8.5f}  {row['p95_relative_l2']:8.5f} "
                f"{row['projection_fit_s']:9.3f}"
            )
        print("* Projection fit excludes calibration. All nested widths reuse one parent.")
    summary = directory / "summary.json"
    if not summary.exists():
        print("\nFull-model rows pending. See just status for the current or final stage.")
        return
    print("\nFull model | dense FP32 execution of reconstructed weights")
    print("bits method          delta-PPL  agreement  quant(s)*  prefill(ms)  decode(ms/token)")
    for row in json.loads(summary.read_text()):
        seconds = row["independent_quant_s"]
        if seconds is None:
            seconds = row["shared_parent_total_s"]
        print(
            f"{row['bits']:4} {row['method']:14} {row['delta_perplexity']:9.4f} "
            f"{row['agreement']:9.3%} {seconds:10.2f} {row['prefill_ms_p50']:12.2f} "
            f"{row['decode_ms_per_token_p50']:17.2f}"
        )
    print("* All nested widths share one calibration and parent build. Count that cost once.")


if __name__ == "__main__":
    main()
