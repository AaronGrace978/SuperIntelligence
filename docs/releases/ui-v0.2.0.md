# SuperIntelligence Console 0.2.0 (Windows)

This release adds the easy path: check the PC, get a model, run, talk to it, and send it to WorkBot.

## New

- **Setup tab.**
  - **Run check** lists everything a real run needs (Python, Docker, PyTorch with CUDA, the GPU, the training packages, the model and task files), each with the exact fix.
  - **Get a model:** pick a preset (Qwen2.5-Coder 1.5B, 3B or 7B), or **use a folder you already downloaded**. The console pins the exact version, writes a ready config and selects it. It warns if the folder is inside OneDrive, and refuses GGUF folders, which are for Ollama, not training.
  - **First run:** Init, Self-test and Run round.
- **Try it tab.**
  - **Talk to a model:** ask the current model, or any registered adapter, a question, with the base model's answer side by side.
  - **Export to Ollama:** merges an **accepted** model and runs `ollama create` (default name `workbot-muscle`), ready for WorkBot's *Local muscle model*. Dry-run placeholders and unaccepted candidates are refused.
- **New CLI commands:** `bst doctor`, `bst quickstart [preset | --local-path DIR]`, `bst chat [MODEL] [--prompt …] [--compare-base]`, `bst export [MODEL] --ollama NAME`.
- **`setup.ps1`:** one-shot Windows setup (venv, bst, optional `-Gpu`, Docker check, dry-run self-test, optional `-ModelFolder`).

## Downloads

`SuperIntelligence-Console-Setup-0.2.0.exe` (installer), `SuperIntelligence-Console-Portable-0.2.0.exe`, `SHA256SUMS.txt`. The executables are not code-signed, so SmartScreen will warn on first launch.

## What has and has not been run

- **Run:** UI unit tests (16), the Python suite including the new quickstart/doctor/export guard tests, and an end-to-end click-through of the real app on Linux (setup check, init, self-test, round, promote, rollback, consistency, reproduce, and the chat refusal on a dry-run config).
- **Not run (no GPU in the build environment):** `bst chat` and `bst export` with real weights, and every GPU training step. They run for the first time on your PC. `setup.ps1` has not been run either: PowerShell was not available in the build environment. Please report anything that breaks.
