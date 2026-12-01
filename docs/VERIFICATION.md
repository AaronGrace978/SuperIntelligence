# v0.1 verification record

**Build environment:** Linux cloud container with Python 3.13 and **no GPU**. Torch, transformers, peft, trl and
bitsandbytes were **not installed**. A Docker daemon (29.x) was started inside the container, and
`python:3.12-slim` was pulled.

**Success criterion for v0.1:** reproducibility and safe rollback, not benchmark gains.

Every dry run used **canned fixture completions** and a **no-op trainer**. No model inference, GPU training, real
evaluation of a trained model, or real promotion or rollback of trained weights happened. The verifier sandbox,
registry, gate, promotion and rollback logic all ran for real against those fixtures.

## Executed

| # | Check | Command | Result |
|---|---|---|---|
| 1 | Unit and end-to-end test suite | `python -m pytest -q -rs` | **66 passed**, 4 skipped. All 4 skips are the GPU tests below, reported as NOT RUN. |
| 2 | Two clean dry runs in separate workspaces | `python scripts/acceptance.py --docker`, section A | **PASS.** The round manifests are byte-identical (sha256 `e748900d…88a1b6aa`). `code_sha256`, `config_sha256`, seeds, split hashes, verifier hash, generation, verification, dataset, candidate, evaluation and decision are identical, and so are all 16 deterministic workspace files. |
| 3 | Forced bad candidate (`configs/dryrun_bad.toml`) | acceptance section B | **PASS.** Rejected: 0 net dev wins and the regression suite dropped 4 → 0. The incumbent was unchanged, promotion was refused without `--force`, the round was archived and the registry was consistent. |
| 4 | Promote → rollback | acceptance section C | **PASS.** The accepted stack was restored to `["base"]` and the candidate was marked `rolled_back`. The base record was unchanged and the registry passed its consistency check. Dev and regression suites re-run from scratch matched the recorded results, and the archived adapter's hash matched its manifest. |
| 5 | Verifier self-test, process sandbox | `bst selftest` | **22/22 classified correctly.** The sandbox reports `secure_sandbox: false` by design: it is for development only and cannot unlock the gate. |
| 6 | Verifier self-test, Docker sandbox | acceptance section D0 | **22/22 classified correctly.** The in-sandbox probe saw uid 65534, interfaces `["lo"]`, no outbound connect and a read-only workdir, so `secure_sandbox: true`. Verifier hash `c90d944a…0fb2d0a2`. **Caveat:** this ran on a Docker daemon nested in the build container. Re-run it on your host. |
| 7 | Split leakage: 500 families → 320/80/100 | `tests/test_splits.py` | **PASS.** Family, task-id, normalized-prompt and shared-test leaks are all detected. |
| 8 | Planning arithmetic | `bst budget` | Matches the spec: 1,280 candidates, 1.536M tokens, Wilson 95% interval for 50/100 = [40.4, 59.6], 130.39 GiB for ten 7B BF16 snapshots. |

### Issues found and fixed during verification

- The nested Docker daemon could not SIGKILL a timed-out container, and the verifier blocked forever on
  `docker kill`. Fix: `docker kill` and `docker rm -f` now have timeouts, and the case is recorded as a timeout
  even if the container lingers. If your daemon cannot kill containers, sleeping containers may leak. Watch
  `docker ps`.
- In the Docker run, the `output_flood` case was rejected as a `timeout` (it hit the wall clock), not as
  `output_limit`. It is still rejected.

## NOT RUN / HARDWARE-BLOCKED

Each item below stopped at the point described. None of them counts as passed.

| Check | Where it stopped | Missing | Command to run later |
|---|---|---|---|
| 3B QLoRA training memory test: one max-length step | `tests/test_hardware.py` skipped | CUDA GPU (RTX 5060 Ti 16 GB), `pip install -e .[gpu]`, pinned `base_model.revision` | `BST_GPU_TESTS=1 python -m pytest -q tests/test_hardware.py -k '3b and train'` |
| 3B generation memory test at rollout length | skipped | same | `BST_GPU_TESTS=1 python -m pytest -q tests/test_hardware.py -k '3b and generate'` |
| 7B QLoRA training and generation memory tests | skipped | same; run only after 3B passes | `BST_GPU_TESTS=1 python -m pytest -q tests/test_hardware.py -k 7b` |
| Blackwell (sm_120) compatibility of torch, bitsandbytes and peft | never installed | GPU and CUDA 12.8+ PyTorch | covered by the memory tests above |
| Real generate → verify → train → evaluate → promote → rollback cycle | `bst.worker generate/train` never executed | GPU, model weights, real task/regression/replay files | `bst -c configs/rtx5060ti_16gb_3b.toml init`, then `selftest`, `round`, `promote <id> --reason …`, `reproduce <id>`, `rollback --reason …` |
| BF16 merge (`merge_bf16` strategy) with real weights | `bst.worker merge` never executed | real adapter and the GPU stack | set `training.strategy = "merge_bf16"`, then promote a held candidate |
| GRPO training | out of scope for v0.1 | an SFT/RFT baseline first | not applicable |

The GPU worker code (`bst/worker.py`) is written against the Transformers, PEFT and TRL APIs, but it has **never
been executed**. Expect to fix version-specific issues on the first real run.
