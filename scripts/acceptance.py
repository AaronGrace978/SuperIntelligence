#!/usr/bin/env python3
"""v0.1 acceptance: reproducibility and safe rollback (dry run, no GPU).

Proves, using the real controller/registry/sandboxed verifier/gate:
  A. two clean dry runs in separate workspaces produce identical manifests,
     code/config/dataset/verifier hashes, seeds, and artifact trees;
  B. a forced bad candidate is rejected and cannot be promoted;
  C. promote -> rollback restores the prior accepted state, the registry is
     consistent, and dev + regression evaluations re-run from scratch match
     the recorded results.
Then lists hardware-dependent checks as NOT RUN / HARDWARE-BLOCKED.

Generation is canned (fixture) and training is a labelled no-op; this script
proves the control flow, not that any model learned anything.

    python scripts/acceptance.py [--out runs/acceptance]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bst.config import load_config  # noqa: E402
from bst.controller import Controller, ControllerError  # noqa: E402
from bst.hashing import sha256_file  # noqa: E402

RESULTS: list[dict] = []


def check(name: str, ok: bool, detail=None) -> bool:
    RESULTS.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail and not ok else ""))
    return ok


def fresh(ws: Path, config: str) -> Controller:
    if ws.exists():
        shutil.rmtree(ws)
    c = Controller(load_config(ROOT / "configs" / config, {"workspace": str(ws)}))
    c.init()
    rep = c.selftest()
    check(f"verifier self-test passes ({ws.name})", rep["passed"],
          [x for x in rep["cases"] if not x["correct"]])
    return c


def snapshot(ws: Path) -> dict:
    skip = {"registry.sqlite", "timings.jsonl"}
    return {p.relative_to(ws).as_posix(): sha256_file(p) for p in sorted(ws.rglob("*"))
            if p.is_file() and p.name not in skip and "tmp" not in p.relative_to(ws).parts}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "runs" / "acceptance"))
    ap.add_argument("--docker", action="store_true", help="also run the verifier self-test in the docker sandbox")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # A. reproducibility -------------------------------------------------------
    print("== A. two clean dry runs ==")
    a, b = fresh(out / "run_a", "dryrun.toml"), fresh(out / "run_b", "dryrun.toml")
    ra, rb = a.run_round(), b.run_round()
    ma, mb = (json.loads(Path(r["manifest"]).read_text()) for r in (ra, rb))
    check("round manifests byte-identical (sha256)", ra["manifest_sha256"] == rb["manifest_sha256"],
          [ra["manifest_sha256"], rb["manifest_sha256"]])
    for key in ("code_sha256", "config_sha256", "seeds", "splits", "verifier", "dataset", "generation",
                "verification", "candidate", "evaluation", "decision"):
        check(f"manifest field identical: {key}", ma[key] == mb[key])
    sa, sb = snapshot(a.ws), snapshot(b.ws)
    diff = sorted(k for k in sa.keys() | sb.keys() if sa.get(k) != sb.get(k))
    check(f"all {len(sa)} deterministic workspace files identical", not diff, diff)
    check("dry run is labelled as no real training", ma["candidate"]["real_training"] is False
          and ma["candidate"]["trainer"] == "noop")
    check("loop labelled iterative RFT/SFT, not online GRPO", ma["loop"].startswith("iterative RFT/SFT"))
    check("auto-promotion disabled: candidate held for review", ra["decision"]["action"] == "hold_for_review"
          and a.reg.current_model() == "base")

    # B. forced bad candidate ----------------------------------------------------
    print("== B. forced bad candidate ==")
    bad = fresh(out / "run_bad", "dryrun_bad.toml")
    rbad = bad.run_round()
    check("forced bad candidate rejected by gate", rbad["decision"]["action"] == "reject", rbad["decision"])
    check("rejection cites regression suite", rbad["decision"]["checks"].get("regression:core") is False)
    check("incumbent unchanged after rejection", bad.reg.current_model() == "base")
    try:
        bad.promote("adp-r0001", "attempt to promote rejected candidate")
        check("rejected candidate cannot be promoted without --force", False)
    except ControllerError:
        check("rejected candidate cannot be promoted without --force", True)
    check("rejected round archived", all((Path(rbad["manifest"]).parent / f).exists() for f in
                                         ("generation.jsonl", "verification.jsonl", "dataset_train.jsonl")))
    check("registry consistent after rejection", bad.consistency_check()["consistent"])

    # C. promote -> rollback ------------------------------------------------------
    print("== C. promote then rollback ==")
    pre = {"stack": a.reg.accepted_stack(), "base": a.reg.model("base"),
           "base_evals": {s: v["results_sha256"] for s, v in ma["evaluation"]["incumbent"].items()}}
    a.promote("adp-r0001", "acceptance: manual review")
    check("promotion moves current to candidate", a.reg.current_model() == "adp-r0001")
    check("registry consistent after promotion", a.consistency_check()["consistent"])
    a.rollback("acceptance: rollback test")
    check("rollback restores prior accepted stack", a.reg.accepted_stack() == pre["stack"], a.reg.accepted_stack())
    check("rolled-back candidate marked rolled_back", a.reg.model("adp-r0001")["status"] == "rolled_back")
    check("base registry record unchanged", a.reg.model("base") == pre["base"])
    cc = a.consistency_check()
    check("registry consistent after rollback", cc["consistent"], cc["problems"])
    rep = a.reproduce("base")
    check("dev + regression suite re-run from scratch match recorded results", rep["reproduced"], rep["checks"])
    check("re-run results equal the round-1 incumbent results",
          all(a.reg.get_eval("base", x["suite"], a.reg.db.execute(
              "SELECT config_hash FROM evals WHERE model_id='base' AND suite=?", (x["suite"],)).fetchone()[0]
          )["results_sha256"] == pre["base_evals"][x["suite"]] for x in rep["checks"]))
    rep2 = a.reproduce("adp-r0001")
    check("archived candidate restored from manifest (hash verified) and evals reproduced", rep2["reproduced"])
    for c in (a, b, bad):
        c.close()

    # D. hardware-dependent checks -------------------------------------------------
    blocked = []
    docker_cmd = "python scripts/acceptance.py --docker   # requires a running docker daemon + python:3.12-slim"
    if args.docker:
        print("== D0. docker sandbox self-test ==")
        from bst.selftest import run_selftest
        from bst.verifier import build_verifier
        rep = run_selftest(build_verifier({"backend": "docker", "workers": 4}))
        (out / "docker_selftest.json").write_text(json.dumps(rep, indent=2))
        check("docker sandbox: all self-test cases classified correctly", rep["passed"],
              [x for x in rep["cases"] if not x["correct"]])
        check("docker sandbox: isolation probe (no network, uid!=0, read-only workdir) -> secure_sandbox",
              rep["secure_sandbox"], rep["isolation_probe"])
    else:
        blocked.append(("Docker sandbox self-test reports secure_sandbox=true",
                        "not requested (run with --docker on a host with a docker daemon)", docker_cmd))
    blocked += [
        ("3B QLoRA one-step max-length training memory smoke test",
         "no CUDA GPU; torch/transformers/peft/trl/bitsandbytes not installed",
         "BST_GPU_TESTS=1 python -m pytest -q tests/test_hardware.py -k '3b and train'"),
        ("3B generation memory smoke test at rollout length",
         "no CUDA GPU; GPU stack not installed",
         "BST_GPU_TESTS=1 python -m pytest -q tests/test_hardware.py -k '3b and generate'"),
        ("7B QLoRA train + generation memory smoke tests (16 GB)",
         "no CUDA GPU; must follow passing 3B run",
         "BST_GPU_TESTS=1 python -m pytest -q tests/test_hardware.py -k 7b"),
        ("Real generate -> verify -> train -> evaluate -> promote -> rollback cycle",
         "requires GPU, pinned base revision, docker sandbox, real task files",
         "bst -c configs/rtx5060ti_16gb_3b.toml init && ... selftest && ... round && ... reproduce <id> && ... rollback --reason test"),
        ("BF16 merge of an accepted adapter (merge_bf16 strategy)",
         "requires real adapter weights and the GPU stack",
         "set training.strategy='merge_bf16' in the 3B config, then promote a held candidate"),
        ("GRPO training", "intentionally out of scope for v0.1 (SFT/RFT baseline first)", "n/a"),
    ]
    print("== D. hardware-dependent checks ==")
    for name, why, cmd in blocked:
        RESULTS.append({"check": name, "status": "NOT RUN / HARDWARE-BLOCKED", "why": why, "command": cmd})
        print(f"[NOT RUN / HARDWARE-BLOCKED] {name}\n    why: {why}\n    run: {cmd}")

    report = {"results": RESULTS,
              "passed": sum(r["status"] == "PASS" for r in RESULTS),
              "failed": sum(r["status"] == "FAIL" for r in RESULTS),
              "not_run": sum(r["status"].startswith("NOT RUN") for r in RESULTS),
              "manifest_sha256": ra["manifest_sha256"]}
    (out / "acceptance_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"\nPASS={report['passed']} FAIL={report['failed']} NOT_RUN={report['not_run']} "
          f"-> {out / 'acceptance_report.json'}")
    return 1 if report["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
