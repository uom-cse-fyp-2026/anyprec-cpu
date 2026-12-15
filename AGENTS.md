# Working on anyprec-cpu

- Work in this independent repository. Use the root justfile on the authorized Linux host. Respect any instruction restricting local execution.
- Use uv and the project-local environment. Keep the Python patch pin, direct requirements and uv-generated lock together. Run `uv lock` deliberately for dependency changes and review the lock for GPU packages. Ordinary recipes use `uv sync --locked`.
- The source-handoff bootstrap in `scripts/initialize.sh` is for the initial commit. Once initialized, the Git tree's submodule entry is authoritative. Update it and the bootstrap pin together when changing upstream revisions.
- Keep `third_party/any-precision-llm` pristine. Put architecture descriptions and compatibility adapters in project-owned files. Preserve notices and document provenance for any future copied or adapted source.
- Route model identity and filenames through the manifest. Require a full revision and safetensors weight hashes. Use local-only reads for experiments after acquisition. Keep checkpoints, generated results and credentials out of version control.
- Use pathlib, type annotations and named loggers. Keep tests offline and bounded. Add model-specific assertions only where the experiment requires them. Seed fixtures and record experiment inputs, versions and host features.
- Use `just check` for code changes and `just smoke` for changes affecting checkpoint loading or inference. Record the command, environment and actual outcome. Distinguish paper results, code inspection, hypotheses and measurements.
- The current pilot compares weight quantizers with a common dense FP32 execution path. Keep shared parent costs distinct from per-width costs. Preserve v1 and keep native execution independent of the pilot. Run `just native-test` before `just native-evaluate` and benchmark only after checking correctness. Never publish model files. Keep portable C++20 separate from future ISA-specific implementations.
