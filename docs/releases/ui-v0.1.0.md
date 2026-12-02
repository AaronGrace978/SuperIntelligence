# SuperIntelligence Console 0.1.0 (Windows)

A desktop review console for `bst`, the bounded, verifier-gated self-training controller in this repository. Built on Electron 45.5.0.

## Downloads

- `SuperIntelligence-Console-Setup-0.1.0.exe`: installer (you can choose the install folder).
- `SuperIntelligence-Console-Portable-0.1.0.exe`: single file, no install.
- `SHA256SUMS.txt`: checksums for both.

The executables are **not code-signed**, so Windows SmartScreen will warn on first launch. Choose **More info → Run anyway** if the checksum matches.

## What it does

- Shows the current model, the accepted lineage, every registered model and every round.
- For each round it shows the gate checks, the paired per-task dev results (wins and losses by task, exact McNemar p, Wilson intervals), the regression suites, curriculum health, dataset composition and the reproducibility hashes. A dry-run banner appears when no real training happened.
- It runs the same `bst` commands as the CLI: init, verifier self-test, run round, LR-sweep round, consistency, check splits, reproduce, sealed test.
- **Promote** (held candidates only) and **Roll back** require a written reason and a confirmation dialog. The console cannot force a promotion or skip the gate.

## Requirements

The console is a front end. It does not bundle Python or models. You need:

1. A clone of this repository and Python 3.11+ with `pip install -e .` (a `.venv` in the repo folder is picked up automatically).
2. **Docker Desktop.** On Windows the verifier must use the Docker sandbox; the process sandbox is Linux/macOS only. For a first look, choose `configs/dryrun_docker.toml`.
3. For real training: an NVIDIA GPU and the steps in the repository README. Real runs are configured but have not been executed yet.

## Verification of this release

- UI unit tests (command whitelist, argument validation, real CLI call): run in CI before the build.
- End-to-end test on Linux (Electron under Xvfb): init → self-test → round → promote → rollback → consistency → reproduce passed against a dry-run workspace.
- **Not tested on Windows hardware before release:** the Windows build is produced by CI. The `bst` controller has not been run on native Windows (with the Docker sandbox) yet.
