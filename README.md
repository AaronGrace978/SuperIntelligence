# SuperIntelligence
Because why not

<img width="1254" height="1254" alt="SuperIntelligence cover art" src="https://github.com/user-attachments/assets/09a5b8b4-289b-4c02-8a1d-17ae02324986" />

## `bst` v0.1: bounded, verifier-gated self-training

This repository is a **bounded self-training service**, not an agent with access to its own
training host. The model only *proposes* solutions. A separate controller, which the model cannot modify:

1. verifies those solutions in an isolated sandbox,
2. builds a dataset from the verified solutions only,
3. trains **one candidate LoRA adapter**,
4. evaluates it against the incumbent (paired, per task) plus a fixed regression suite,
5. decides whether to **reject**, **hold for review** or (only if explicitly enabled) **promote**, and can **roll back**.

The loop is **iterative RFT/SFT**: generate offline, then verify, then train, then evaluate. It is
**not online GRPO**, and it is **not general-purpose recursive self-improvement**. `bst.grpo` provides a
verifier-backed reward function for use after an SFT/RFT baseline exists. No GRPO training has been run.

> **v0.1 success criterion: reproducibility and safe rollback, not benchmark gains.**
> See [Verification status](#verification-status) for what has been executed and what has not.

---

## Architecture

```
                        ┌──────────────────────── CPU controller (bst.controller) ────────────────────────┐
                        │ owns: task versions, splits, seeds, config/code/dataset/verifier hashes,        │
                        │ immutable base identity, model lineage, eval cache, promotion & rollback        │
                        │ registry: SQLite (registry.sqlite) + per-round JSON manifests                   │
                        └───┬───────────────────┬──────────────────────┬──────────────────────┬──────────┘
                            │ spec.json         │ (task, code)         │ spec.json            │
                            ▼                   ▼                      ▼                      ▼
   GPU worker: generate (exits)   Verification worker (sandbox)   GPU worker: train (exits)   Eval: dev + regression
   python -m bst.worker generate  fresh dir per test case,         python -m bst.worker train  paired per-task results,
                                  no network, uid 65534, RO files,                             sealed test rate-limited
                                  CPU/RAM/pids/output/wall limits
```

| Component | Module | Notes |
|---|---|---|
| Controller | `bst/controller.py` | The only writer to the registry and workspace. The workspace is `chmod 700` so sandboxed code cannot read it. |
| Tasks and splits | `bst/tasks.py` | Versioned task records with content hashes. Whole **families** are split by salted hash (500 families → 320/80/100). Leak checks cover families, task IDs, normalized prompts and test sets. |
| Verifier | `bst/verifier.py`, `bst/sandbox.py` | Public **and** hidden tests are required. Expected outputs never enter the sandbox. Each case runs in a fresh process and directory. |
| Self-test | `bst/selftest.py` | 22 known-good, known-bad and adversarial solutions, plus an isolation probe run from inside the sandbox. |
| Dataset | `bst/dataset.py` | Keeps passing solutions only, deduplicates them by AST-normalized hash, and keeps at most 1–2 per task. The training target is **prompt + verified code**, with none of the model's own explanation. A fixed, trusted replay slice is mixed in. |
| Training | `bst/train.py`, `bst/worker.py` | QLoRA SFT (NF4, BF16 compute, r16/α32/dropout 0.05, 2048 tokens, micro-batch 1, grad-accum 16, checkpointing, 1 epoch, LR sweep). Adapters are never stacked, and quantized weights are never re-saved. |
| Registry | `bst/registry.py` | Model and dataset rows cannot be overwritten. The base model's status cannot change. Promotion and rollback history is kept as an accepted-model stack plus an event log. |
| Gate | `bst/promotion.py` | Checks: net dev wins, exact McNemar test, every regression suite, a passing verifier self-test, and a verified secure sandbox. `auto_promote = false` by default. |
| GRPO hook | `bst/grpo.py` | A reward function built on the external verifier, plus a filter for informative (mixed-outcome) groups. Use only after the SFT/RFT baseline. |

### How the verifier proves tests actually ran

`exit_code == 0` is never treated as a pass. For every test case:

- The trusted runner (`RUNNER_SRC`) reads the case input, then imports the solution. Before the import, it redirects fd 1 to `/dev/null`.
- It writes exactly **one** result frame tagged with a fresh 128-bit nonce to a saved copy of the original stdout.
- The controller requires exactly one frame with that nonce. Missing frames, multiple frames and frames with other nonces all fail.
- Results cross the boundary as strict JSON (`allow_nan=False`). Objects with a rigged `__eq__` and NaN values therefore cannot pass.
- The comparison against the expected output runs **outside** the sandbox.
- `cases_executed == cases_expected` is recorded for every candidate and is required for a pass.

### Sandbox backends

| Backend | Isolation | Use |
|---|---|---|
| `docker` | `--network none`, `--read-only`, read-only workdir mount, `--user 65534`, `--cap-drop ALL`, `no-new-privileges`, pids/memory/CPU/fsize limits, noexec tmpfs. Optional gVisor (`docker_runtime = "runsc"`). | Required for automatic promotion. |
| `process` | rlimits, a fresh network namespace and a drop to uid 65534 (only when the controller runs as root). It shares the host kernel and filesystem view. | **Development only.** Always reports `secure: false`, so it can never unlock the `secure_sandbox` gate. |

A microVM backend (for example Firecracker) can implement the same `Sandbox.run` interface. It is not included.

## The easy path (Windows)

1. Install **Python 3.12**, **Git**, **Docker Desktop** (running) and a current **NVIDIA driver**.
2. Clone this repo outside OneDrive (e.g. `C:\AI\SuperIntelligence`), then in PowerShell, inside it:
   ```bash
   .\setup.ps1 -Gpu
   ```
   If you already downloaded the model, add `-ModelFolder "C:\AI\models\Qwen2.5-Coder-3B-Instruct"`.
3. Install **SuperIntelligence Console** from [Releases](https://github.com/AaronGrace978/SuperIntelligence/releases), choose the repo folder, and follow its tabs: **Setup** (check PC, get model, first run), **Review** (gate results, promote or roll back), **Try it** (talk to the model, export to Ollama for WorkBot).

The same steps from the CLI: `bst doctor`, `bst quickstart` (or `bst quickstart --local-path DIR`), then `init`, `selftest`, `round`, `promote`, `chat --compare-base`, `export --ollama workbot-muscle`.

## Desktop console (Electron)

`ui/` holds a review console built on Electron 45.5.0. It shows lineage, rounds, gate checks, paired per-task results and hashes, and runs the same `bst` commands as the CLI. **Promote** and **Roll back** need a written reason and a confirmation. Windows builds are published from the `ui-v*` tags under [Releases](https://github.com/AaronGrace978/SuperIntelligence/releases). See [`ui/README.md`](ui/README.md).

![SuperIntelligence Console](docs/console.png)

On Windows, use the Docker sandbox (`configs/dryrun_docker.toml` for a first look). The process sandbox is Linux/macOS only.

---

## Hardware

| Hardware | Starting point |
|---|---|
| **RTX 5060 Ti 16 GB (your card)** | **Stage 1:** a 3B open-weight code model with `configs/rtx5060ti_16gb_3b.toml`. **Stage 2:** 7B QLoRA (`configs/rtx5060ti_16gb_7b.toml`) only after the 7B memory smoke tests pass. Generation and training run one after the other in separate processes. |
| 24 GB (3090/4090 class) | A 3B model to prove the loop, then 7B QLoRA SFT. |
| 48 GB (bought or rented) | A better default for 7B experiments and GRPO headroom. Still needs memory tests. |
| 80 GB (rented) | Throughput and longer contexts. Not needed for the first loop. |

Pair the GPU with 64–128 GB of RAM, a 2–4 TB NVMe drive and enough CPU cores to run sandboxed tests. The RTX 5060 Ti
is a Blackwell (sm_120) card: it needs a **CUDA 12.8+ PyTorch build (torch ≥ 2.7)** and a bitsandbytes version that
supports it. This compatibility is **unverified here**. Confirm it with the smoke tests below. A closed commercial
model API can generate trajectories, but it cannot run this weight-update loop.

`bst budget` reproduces the planning arithmetic: 1,280 candidates per round, about 1.536M output tokens per round,
raw weight sizes, the Wilson interval for 50/100 = [40.4%, 59.6%], and about 130.39 GiB for ten 7B BF16 snapshots.
This is arithmetic only, not a VRAM or throughput benchmark.

---

## Quick start: dry run, no GPU

The dry run runs the **whole control flow**. Verification is real: every candidate executes in the sandbox against
public and hidden tests. Generation, however, uses canned fixtures, and training is a **labelled no-op** that writes
`NOT_A_REAL_ADAPTER.json`. Every manifest records `"trainer": "noop", "real_training": false`.
**No model inference or training happens in a dry run.**

```bash
pip install -e .[dev]
```

```bash
python -m pytest -q
```

```bash
python scripts/acceptance.py
```

You can also drive it by hand:

```bash
bst -c configs/dryrun.toml init
```

```bash
bst -c configs/dryrun.toml check-splits
```

```bash
bst -c configs/dryrun.toml selftest
```

```bash
bst -c configs/dryrun.toml round
```

```bash
bst -c configs/dryrun.toml promote adp-r0001 --reason "reviewed"
```

```bash
bst -c configs/dryrun.toml rollback --reason "test rollback"
```

```bash
bst -c configs/dryrun.toml consistency
```

```bash
bst -c configs/dryrun.toml reproduce base
```

`configs/dryrun_bad.toml` is the forced-bad scenario. Its candidate is wrong on dev **and** breaks the regression
suite, so the gate must reject it.

The dry-run configs relax two gate settings so the 4-task example dev split can reach `hold_for_review`:
`alpha = 0.2` and `require_secure_sandbox = false` (the process sandbox is used). Real configs keep the strict values.

---

## Real run on the RTX 5060 Ti (not yet executed)

1. Install the GPU stack: `pip install -e .[gpu]`. Then pin exact versions in a lockfile once the smoke tests pass.
2. In `configs/rtx5060ti_16gb_3b.toml`, set `base_model.revision` to a commit hash. The controller refuses to run
   an unpinned base. Check that the model's licence on its model card allows your use.
3. Put the task, regression and replay files in a directory only the controller can read. The paths in the config
   are placeholders.
4. Run the **hardware smoke tests** below. Measure peak memory for one max-length training step and, separately,
   for generation at the rollout length you intend to use.
5. Run `bst -c configs/rtx5060ti_16gb_3b.toml init`, then `selftest`. With `backend = "docker"`, it must report
   `secure_sandbox: true`.
6. Run `round`, or `round --sweep` to try LR 2e-5, 5e-5 and 1e-4. LR selection uses the dev split, and the
   manifest records this.
7. Review the held candidate. Then run `promote` and `reproduce`, then `rollback` once on purpose to prove it works.
   Keep `auto_promote = false` until a full generate → verify → train → evaluate → rollback cycle has succeeded
   on real hardware.
8. Use `confirm-sealed` rarely. It is capped at `sealed.max_uses` (3) so the sealed test set does not turn into
   a development signal.

### Hardware smoke tests

```bash
BST_GPU_TESTS=1 python -m pytest -q tests/test_hardware.py -k 3b
```

```bash
BST_GPU_TESTS=1 python -m pytest -q tests/test_hardware.py -k 7b
```

To test your own config (for example the one `bst quickstart` wrote for a local model folder), set `BST_HW_CONFIG` to its path first; in PowerShell: `$env:BST_HW_CONFIG="configs\my-qwen2-5-coder-3b-instruct.toml"`.

Each phase runs `python -m bst.worker memcheck` in a fresh process. It reports `peak_allocated_gib`,
`peak_reserved_gib` and the device name, or `CUDA OOM`. If the 7B training step runs out of memory, lower
`max_seq_len` (to 1536 or 1024) or stay on 3B.

### Between rounds

- `strategy = "retrain_from_base"` (the default): every candidate is trained from the immutable base on the
  accumulated accepted dataset plus the replay slice.
- `strategy = "merge_bf16"`: an accepted adapter is merged into a BF16 checkpoint on CPU. The next round loads
  that BF16 checkpoint and quantizes it fresh. The merge path is implemented in `bst.worker merge` but has **not**
  been executed with real weights.

---

## Pre-promotion checklist

| Check | How to run it | Status |
|---|---|---|
| Known-good passes; known-bad, timeout, nonterminating, memory-hog, output-flood, exit-0, forged-frame, nonce-theft, `__eq__`-hack and tamper solutions are rejected | `bst selftest`, `tests/test_verifier.py` | Executed locally with the process sandbox |
| Docker sandbox self-test reports `secure_sandbox: true` | `python scripts/acceptance.py --docker` | Executed on the build machine's nested Docker daemon (22/22 cases, probe OK). **Re-run on your own host**: the result depends on that host's Docker setup |
| Train/dev/test families, prompts and tests do not overlap | `bst check-splits`, `tests/test_splits.py` | Executed |
| Archived adapter is restored from its manifest and its evals are reproduced | `bst reproduce <id>`, `tests/test_controller.py` | Executed (dry run, placeholder adapter) |
| Paired per-task baseline vs candidate results recorded | every round manifest: `evaluation.dev_paired` | Executed (dry run) |
| One max-length training step fits in memory | `tests/test_hardware.py` | **NOT RUN / HARDWARE-BLOCKED** |
| Generation fits at the intended rollout length | `tests/test_hardware.py` | **NOT RUN / HARDWARE-BLOCKED** |
| A full real cycle including rollback | steps 5–7 above | **NOT RUN / HARDWARE-BLOCKED** |

---

## Verification status

See [`docs/VERIFICATION.md`](docs/VERIFICATION.md) for the exact commands, outputs and NOT RUN items from the
v0.1 build.

## What this is not

- It does not let the model change its verifier, tasks, registry, configuration or infrastructure.
- It is not evidence of general-purpose recursive self-improvement.
- A dry run does not train anything. Fixture "improvements" are scripted to test the gate logic, not learned.
- Small aggregate score changes on 80–100 tasks are weak evidence. The gate relies on paired per-task results and
  an exact test, not on the aggregate score.
- Verification does not guarantee diversity or that reasoning is truthful. That is why only verified code, without
  the model's explanation, is used as a training target.

## Layout

```
bst/            controller, verifier, sandbox, registry, gate, dataset, worker (GPU), grpo hook, cli
configs/        dryrun.toml, dryrun_bad.toml, dryrun_docker.toml (Windows), rtx5060ti_16gb_3b.toml, rtx5060ti_16gb_7b.toml
ui/             Electron review console (Windows release via .github/workflows/release-console.yml)
examples/       24 example tasks (12 families), regression suite, replay slice, dry-run fixtures + generator
scripts/        acceptance.py — reproducibility / forced-bad / rollback proof
tests/          unit + end-to-end dry-run tests; hardware tests (skipped unless BST_GPU_TESTS=1)
docs/           VERIFICATION.md
```
