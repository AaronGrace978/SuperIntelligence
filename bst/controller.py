"""CPU controller: owns tasks, seeds, hashes, lineage, and promotion decisions.

The model never writes to anything here. Generated text is parsed into code,
executed only inside the verifier sandbox, and stored as data.

This performs *iterative RFT/SFT* (offline generate -> verify -> train ->
evaluate), not online GRPO. See ``bst.grpo`` for the GRPO reward hook, which
is meant to be used only after an SFT/RFT baseline exists.
"""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path

from . import __version__
from .config import resolve_path
from .dataset import curriculum_health, load_jsonl, replay_slice, select_verified, write_jsonl
from .generate import build_generator
from .hashing import canonical_json, sha256_file, sha256_json, sha256_text, sha256_tree
from .prompts import extract_code
from .promotion import decide
from .registry import Registry
from .selftest import run_selftest
from .stats import paired_compare
from .tasks import check_split_overlap, load_tasks, split_by_family, write_tasks
from .train import build_trainer, train_hparams
from .verifier import build_verifier

LOOP_LABEL = "iterative RFT/SFT (offline generate -> verify -> train -> evaluate); not online GRPO"


def code_sha256() -> str:
    here = Path(__file__).parent
    return sha256_json({p.name: sha256_file(p) for p in sorted(here.glob("*.py"))})


def config_sha256(cfg: dict) -> str:
    return sha256_json({k: v for k, v in cfg.items() if k not in ("_config_dir", "workspace")})


class ControllerError(RuntimeError):
    pass


class Controller:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.ws = Path(cfg["workspace"]).expanduser()
        if not self.ws.is_absolute():
            self.ws = (Path(cfg["_config_dir"]) / self.ws).resolve()
        self._reg: Registry | None = None
        self._verifier = None
        self._generator = None
        self._trainer = None

    # lazily built components ------------------------------------------------
    @property
    def reg(self) -> Registry:
        if self._reg is None:
            if not (self.ws / "registry.sqlite").exists():
                raise ControllerError(f"workspace {self.ws} is not initialised; run `bst init` first")
            self._reg = Registry(self.ws / "registry.sqlite")
        return self._reg

    @property
    def verifier(self):
        if self._verifier is None:
            self._verifier = build_verifier(self.cfg["verifier"])
        return self._verifier

    @property
    def generator(self):
        if self._generator is None:
            self._generator = build_generator(self.cfg["generation"], lambda p: resolve_path(self.cfg, p))
        return self._generator

    @property
    def trainer(self):
        if self._trainer is None:
            self._trainer = build_trainer(self.cfg["training"])
        return self._trainer

    def rel(self, p: Path) -> str:
        return Path(p).resolve().relative_to(self.ws.resolve()).as_posix()

    def close(self):
        if self._reg:
            self._reg.close()
            self._reg = None

    # init / base ------------------------------------------------------------
    def _base_identity(self) -> dict:
        b = self.cfg["base_model"]
        if b.get("local_path"):
            p = resolve_path(self.cfg, b["local_path"])
            return {"source": str(p), "revision": None, "sha256": sha256_tree(p, skip_hidden=True), "kind": "local"}
        if not b.get("name"):
            raise ControllerError("base_model.name or base_model.local_path is required")
        if self.cfg["generation"]["backend"] == "hf" and not b.get("revision"):
            raise ControllerError("base_model.revision must be pinned to a commit hash for real runs")
        return {"source": b["name"], "revision": b.get("revision") or None,
                "sha256": sha256_text(f"hub:{b['name']}@{b.get('revision', '')}"), "kind": "hub"}

    def _check_backends(self) -> None:
        g, t = self.cfg["generation"]["backend"], self.cfg["training"]["backend"]
        if g == "hf" and t == "noop":
            raise ControllerError("hf generation with noop training would load placeholder adapters; refusing")
        if self.cfg["training"]["strategy"] not in ("retrain_from_base", "merge_bf16"):
            raise ControllerError("training.strategy must be retrain_from_base or merge_bf16")

    def init(self) -> dict:
        self._check_backends()
        for d in ["", "splits", "rounds", "models", "evals", "selftests", "tmp"]:
            (self.ws / d).mkdir(parents=True, exist_ok=True)
        os.chmod(self.ws, 0o700)  # controller-owned; sandboxed code runs as another uid
        self._reg = Registry(self.ws / "registry.sqlite")
        base = self._base_identity()
        existing = self.reg.model("base")
        if existing:
            if existing["sha256"] != base["sha256"]:
                raise ControllerError("base model hash differs from the registered immutable base")
        else:
            self.reg.add_model("base", "base", None, base["source"], base["sha256"], "base",
                               meta={"revision": base["revision"], "kind": base["kind"]})
            self.reg.set("accepted_stack", ["base"])
            self.reg.event("init", "base", {"base_sha256": base["sha256"], "config_sha256": config_sha256(self.cfg),
                                            "code_sha256": code_sha256(), "bst_version": __version__})
        out = {"workspace": str(self.ws), "base": base}
        if self.cfg["tasks"]["source"] and not (self.ws / "splits" / "split_manifest.json").exists():
            out["splits"] = self.split()
        return out

    def verify_base(self) -> str:
        base = self._base_identity()
        if base["sha256"] != self.reg.model("base")["sha256"]:
            raise ControllerError("immutable base model has changed on disk; refusing to continue")
        return base["sha256"]

    # splits -----------------------------------------------------------------
    def split(self) -> dict:
        tcfg = self.cfg["tasks"]
        tasks = load_tasks(resolve_path(self.cfg, tcfg["source"]))
        splits = split_by_family(tasks, tuple(tcfg["ratios"]), tcfg["split_salt"])
        issues = check_split_overlap(splits)
        if issues:
            raise ControllerError("split leakage detected:\n" + "\n".join(issues[:20]))
        man = {"schema": "bst.splits/1", "salt": tcfg["split_salt"], "ratios": tcfg["ratios"],
               "source_sha256": sha256_file(resolve_path(self.cfg, tcfg["source"])), "splits": {}}
        for name, ts in splits.items():
            path = self.ws / "splits" / f"{name}.jsonl"
            write_tasks(path, ts)
            man["splits"][name] = {"file": self.rel(path), "sha256": sha256_file(path), "n_tasks": len(ts),
                                   "families": sorted({t.family for t in ts})}
        (self.ws / "splits" / "split_manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True))
        return {k: {"n_tasks": v["n_tasks"], "n_families": len(v["families"])} for k, v in man["splits"].items()}

    def split_tasks(self, name: str):
        return load_tasks(self.ws / "splits" / f"{name}.jsonl")

    def check_splits(self) -> list[str]:
        return check_split_overlap({n: self.split_tasks(n) for n in ("train", "dev", "test")})

    # selftest ---------------------------------------------------------------
    def selftest(self) -> dict:
        return self.record_selftest(run_selftest(self.verifier))

    def record_selftest(self, report: dict) -> dict:
        if report["verifier_hash"] != self.verifier.verifier_hash:
            raise ControllerError("self-test report is for a different verifier hash")
        self.reg.add_selftest(report)
        path = self.ws / "selftests" / f"selftest-{report['verifier_hash'][:16]}.json"
        path.write_text(json.dumps(report, indent=2, sort_keys=True))
        return report

    # model references ---------------------------------------------------------
    def model_ref(self, model_id: str) -> dict:
        m = self.reg.model(model_id)
        if not m:
            raise ControllerError(f"unknown model {model_id}")
        rtag = [f"round:{m['round']}"] if m["round"] else []
        if m["kind"] == "base":
            base = self._base_identity()
            return {"id": "base", "kind": "base", "base": base["source"], "revision": base["revision"],
                    "adapter": None, "merged_path": None, "tags": ["base"]}
        if m["kind"] == "merged":
            ref = self.model_ref("base")
            ref.update(id=model_id, kind="merged", merged_path=str(self.ws / m["path"]), adapter=None,
                       tags=[model_id, "merged", *rtag])
            return ref
        parent = self.model_ref(m["parent_id"])
        if parent["adapter"]:
            raise ControllerError("adapter stacking is not allowed")
        parent.update(id=model_id, kind="adapter", adapter=str(self.ws / m["path"]), tags=[model_id, "adapter", *rtag])
        return parent

    # evaluation ---------------------------------------------------------------
    def _suite_files(self) -> dict[str, Path]:
        return {name: resolve_path(self.cfg, p) for name, p in sorted(self.cfg["tasks"]["regression_suites"].items())}

    def evaluate(self, model_id: str, suite: str, tasks, tasks_sha: str, use_cache: bool = True) -> dict:
        ecfg = self.cfg["evaluation"]
        model = self.reg.model(model_id)
        config_hash = sha256_json({"suite": suite, "tasks_sha256": tasks_sha, "verifier": self.verifier.verifier_hash,
                                   "eval": ecfg, "seed": self.cfg["seed"], "model_sha256": model["sha256"],
                                   "generator": self.cfg["generation"]["backend"]})
        if use_cache:
            hit = self.reg.get_eval(model_id, suite, config_hash)
            if hit:
                return hit["results"]
        n = int(ecfg["samples_per_task"])
        comps = self.generator.generate(self.model_ref(model_id), tasks, n, float(ecfg["temperature"]), 1.0,
                                        int(ecfg["max_new_tokens"]), int(self.cfg["seed"]),
                                        workdir=self.ws / "tmp" / f"eval-{model_id}-{suite}")
        items = [(t, extract_code(c)) for t in tasks for c in comps[t.task_id]]
        vrs = self.verifier.verify_many(items)
        per_task: dict[str, list[bool]] = {}
        for (t, _), vr in zip(items, vrs):
            per_task.setdefault(t.task_id, []).append(vr.passed)
        outcomes = {tid: (sum(v) / len(v)) >= 0.5 for tid, v in sorted(per_task.items())}
        results = {"model_id": model_id, "suite": suite, "config_hash": config_hash,
                   "outcomes": outcomes, "n_pass": sum(outcomes.values()), "n_tasks": len(outcomes)}
        rsha = sha256_json(results)
        out_dir = self.ws / "evals" / model_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{suite.replace(':', '_')}-{config_hash[:16]}.json").write_text(
            json.dumps(results, indent=2, sort_keys=True))
        if use_cache:
            self.reg.add_eval(model_id, suite, config_hash, results, rsha)
        return results

    def _eval_suites(self, model_id: str) -> dict[str, dict]:
        out = {"dev": self.evaluate(model_id, "dev", self.split_tasks("dev"),
                                    sha256_file(self.ws / "splits" / "dev.jsonl"))}
        for name, path in self._suite_files().items():
            out[f"regression:{name}"] = self.evaluate(model_id, f"regression:{name}", load_tasks(path), sha256_file(path))
        return out

    # round --------------------------------------------------------------------
    def _accumulated_examples(self, new_rows: list[dict]) -> list[dict]:
        if self.cfg["training"]["strategy"] != "retrain_from_base":
            return list(new_rows)
        rows, seen = [], set()
        for mid in self.reg.accepted_stack()[1:]:
            m = self.reg.model(mid)
            ds_id = m["meta"].get("new_dataset_id")
            if ds_id:
                rows.extend(load_jsonl(self.ws / self.reg.dataset(ds_id)["path"]))
        rows.extend(new_rows)
        out = []
        for r in rows:
            key = (r["provenance"]["task_id"], r["provenance"]["normalized_hash"])
            if key not in seen:
                seen.add(key)
                out.append(r)
        return out

    def run_round(self, sweep: bool = False, learning_rate: float | None = None) -> dict:
        self._check_backends()
        base_sha = self.verify_base()
        cfg, reg = self.cfg, self.reg
        r = reg.next_round()
        rdir = self.ws / "rounds" / f"round_{r:04d}"
        rdir.mkdir(parents=True, exist_ok=False)
        incumbent = reg.current_model()
        seeds = {"generation": cfg["seed"] + 1000 * r, "training": cfg["seed"] + 1000 * r + 1,
                 "evaluation": cfg["seed"], "replay": cfg["seed"]}
        selftest = reg.latest_selftest(self.verifier.verifier_hash)

        # 1. generate (GPU worker exits before training starts)
        g = cfg["generation"]
        train_tasks = self.split_tasks("train")
        tasks_by_id = {t.task_id: t for t in train_tasks}
        comps = self.generator.generate(self.model_ref(incumbent), train_tasks, int(g["candidates_per_task"]),
                                        float(g["temperature"]), float(g["top_p"]), int(g["max_new_tokens"]),
                                        seeds["generation"], workdir=self.ws / "tmp" / f"gen-r{r:04d}")
        gen_rows = [{"task_id": t.task_id, "sample_idx": i, "model_id": incumbent, "completion": c}
                    for t in train_tasks for i, c in enumerate(comps[t.task_id])]
        gen_sha = write_jsonl(rdir / "generation.jsonl", gen_rows)

        # 2. verify in the sandbox
        items = [(tasks_by_id[row["task_id"]], extract_code(row["completion"])) for row in gen_rows]
        vrs = self.verifier.verify_many(items)
        ver_rows, timing_rows, records = [], [], []
        for row, (t, code), vr in zip(gen_rows, items, vrs):
            d = vr.to_dict()
            timing_rows.append({"task_id": row["task_id"], "sample_idx": row["sample_idx"],
                                "wall_s": [c.pop("wall_s") for c in d["cases"]]})
            ver_rows.append({"task_id": row["task_id"], "sample_idx": row["sample_idx"], **d})
            records.append({"task_id": row["task_id"], "sample_idx": row["sample_idx"], "code": code,
                            "model_id": incumbent, "verification": d})
        ver_sha = write_jsonl(rdir / "verification.jsonl", ver_rows)
        write_jsonl(rdir / "timings.jsonl", timing_rows)  # non-deterministic; excluded from the manifest
        by_task: dict[str, list[bool]] = {}
        for vr in vrs:
            by_task.setdefault(vr.task_id, []).append(vr.passed)
        health = curriculum_health(by_task)
        warnings = []
        if health["mixed_fraction"] < float(cfg["curriculum"]["min_mixed_fraction"]):
            warnings.append(f"curriculum: only {health['mixed_fraction']:.0%} of train tasks have mixed outcomes; "
                            "SFT data growth and GRPO advantage signal will stall")

        # 3. dataset: prompt + verified solution only
        new_rows = select_verified(tasks_by_id, records, int(cfg["dataset"]["max_per_task"]))
        new_ds_id = f"ds-r{r:04d}"
        new_path = rdir / "dataset_new.jsonl"
        new_sha = write_jsonl(new_path, new_rows)
        reg.add_dataset(new_ds_id, r, self.rel(new_path), new_sha, len(new_rows), {"kind": "new_verified"})
        verified = self._accumulated_examples(new_rows)
        replay_path = resolve_path(cfg, cfg["tasks"]["replay"]) if cfg["tasks"]["replay"] else None
        replay = replay_slice(replay_path, len(verified), float(cfg["tasks"]["replay_ratio"]), seeds["replay"])
        train_rows = verified + replay
        train_path = rdir / "dataset_train.jsonl"
        train_sha = write_jsonl(train_path, train_rows)

        manifest = {
            "schema": "bst.round/1", "round": r, "loop": LOOP_LABEL, "bst_version": __version__,
            "code_sha256": code_sha256(), "config_sha256": config_sha256(cfg),
            "base": {"id": "base", "sha256": base_sha},
            "incumbent": {"id": incumbent, "sha256": reg.model(incumbent)["sha256"]},
            "verifier": {"hash": self.verifier.verifier_hash, "sandbox": self.verifier.sandbox.describe(),
                         "selftest_passed": bool(selftest and selftest["passed"]),
                         "selftest_secure_sandbox": bool(selftest and selftest["secure_sandbox"])},
            "splits": {n: sha256_file(self.ws / "splits" / f"{n}.jsonl") for n in ("train", "dev")},
            "seeds": seeds,
            "generation": {"backend": g["backend"], "n_per_task": g["candidates_per_task"],
                           "temperature": g["temperature"], "top_p": g["top_p"], "max_new_tokens": g["max_new_tokens"],
                           "file": self.rel(rdir / "generation.jsonl"), "sha256": gen_sha},
            "verification": {"file": self.rel(rdir / "verification.jsonl"), "sha256": ver_sha,
                             "n_candidates": len(vrs), "n_passed": sum(v.passed for v in vrs)},
            "curriculum": health, "warnings": warnings,
            "dataset": {"new": {"id": new_ds_id, "sha256": new_sha, "n": len(new_rows)},
                        "train": {"file": self.rel(train_path), "sha256": train_sha, "n": len(train_rows),
                                  "n_verified": len(verified), "n_replay": len(replay),
                                  "replay_source_sha256": sha256_file(replay_path) if replay_path else None,
                                  "strategy": cfg["training"]["strategy"]}},
        }

        if not new_rows:
            manifest["decision"] = {"action": "no_verified_data", "checks": {},
                                    "reasons": ["no verified solutions this round; nothing to train"]}
            return self._finish_round(r, rdir, manifest, incumbent, None, None)

        # 4. train candidate adapter(s): parent is the base or a merged BF16 checkpoint, never an adapter
        parent_id = "base" if cfg["training"]["strategy"] == "retrain_from_base" else incumbent
        parent_ref = self.model_ref(parent_id)
        if parent_ref["adapter"]:
            raise ControllerError("adapter stacking is not allowed")
        lrs = [float(x) for x in cfg["training"]["lr_sweep"]] if sweep else \
            [float(learning_rate if learning_rate is not None else cfg["training"]["learning_rate"])]
        candidates = []
        for lr in lrs:
            cid = f"adp-r{r:04d}" if len(lrs) == 1 else f"adp-r{r:04d}-lr{lr:g}"
            out_dir = self.ws / "models" / cid
            hp = train_hparams(cfg["training"], lr)
            metrics = self.trainer.train(parent_ref, train_path, out_dir, hp, seeds["training"])
            sha = sha256_tree(out_dir)
            reg.add_model(cid, "adapter", parent_id, self.rel(out_dir), sha, "candidate", r,
                          meta={"new_dataset_id": new_ds_id, "train_dataset_sha256": train_sha, "hparams": hp,
                                "trainer": self.trainer.name, "real_training": self.trainer.real, "metrics": metrics})
            (out_dir.parent / f"{cid}.manifest.json").write_text(json.dumps(
                {"id": cid, "parent": parent_id, "parent_sha256": reg.model(parent_id)["sha256"], "sha256": sha,
                 "train_dataset_sha256": train_sha, "hparams": hp, "seed": seeds["training"],
                 "trainer": self.trainer.name, "real_training": self.trainer.real}, indent=2, sort_keys=True))
            candidates.append({"id": cid, "lr": lr, "sha256": sha, "parent": parent_id, "hparams": hp,
                               "trainer": self.trainer.name, "real_training": self.trainer.real})

        # 5. evaluate incumbent vs candidate(s): paired per-task on dev + fixed regression suites
        inc_evals = self._eval_suites(incumbent)
        cand_evals = {c["id"]: self._eval_suites(c["id"]) for c in candidates}
        if len(candidates) > 1:  # LR sweep: select on dev (dev is a selection signal, not a held-out test)
            chosen = max(candidates, key=lambda c: (cand_evals[c["id"]]["dev"]["n_pass"], -c["lr"]))
            for c in candidates:
                if c is not chosen:
                    reg.set_status(c["id"], "rejected", "lr sweep: not selected")
        else:
            chosen = candidates[0]
        ce = cand_evals[chosen["id"]]
        dev = paired_compare(inc_evals["dev"]["outcomes"], ce["dev"]["outcomes"])
        regressions = {s.split(":", 1)[1]: paired_compare(inc_evals[s]["outcomes"], ce[s]["outcomes"])
                       for s in inc_evals if s.startswith("regression:")}
        decision = decide(dev, regressions, selftest, cfg["promotion"])
        manifest["candidates"] = candidates
        manifest["candidate"] = chosen
        manifest["evaluation"] = {
            "seed": seeds["evaluation"], "settings": cfg["evaluation"],
            "incumbent": {s: {"config_hash": v["config_hash"], "results_sha256": sha256_json(v), "n_pass": v["n_pass"]}
                          for s, v in inc_evals.items()},
            "candidates": {cid: {s: {"config_hash": v["config_hash"], "results_sha256": sha256_json(v),
                                     "n_pass": v["n_pass"]} for s, v in ev.items()} for cid, ev in cand_evals.items()},
            "dev_paired": dev, "regression_paired": regressions,
            "lr_selection_used_dev": len(candidates) > 1,
        }
        manifest["decision"] = decision.to_dict()
        return self._finish_round(r, rdir, manifest, incumbent, chosen["id"], new_ds_id)

    def _finish_round(self, r, rdir, manifest, incumbent, candidate, new_ds_id) -> dict:
        path = rdir / "round_manifest.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        msha = sha256_file(path)
        action = manifest["decision"]["action"]
        self.reg.add_round(r, incumbent, candidate, new_ds_id, action, self.rel(path), msha)
        if candidate:
            if action == "promote":
                self._promote(candidate, "automatic: all gates passed")
            elif action == "reject":
                self.reg.set_status(candidate, "rejected", "; ".join(manifest["decision"]["reasons"]))
            else:
                self.reg.set_status(candidate, "held", "awaiting manual review")
        return {"round": r, "manifest": str(path), "manifest_sha256": msha, "decision": manifest["decision"],
                "candidate": candidate, "incumbent": incumbent, "warnings": manifest["warnings"]}

    # promotion / rollback -------------------------------------------------------
    def _promote(self, cid: str, reason: str) -> str:
        m = self.reg.model(cid)
        accepted = cid
        if self.cfg["training"]["strategy"] == "merge_bf16":
            mid = f"bf16-r{m['round']:04d}"
            out_dir = self.ws / "models" / mid
            self.trainer.merge(self.model_ref(m["parent_id"]), self.ws / m["path"], out_dir)
            self.reg.add_model(mid, "merged", cid, self.rel(out_dir), sha256_tree(out_dir), "accepted", m["round"],
                               meta={"from_adapter": cid, "real_merge": self.trainer.real})
            accepted = mid
        self.reg.set_status(cid, "accepted", reason)
        self.reg.push_accepted(accepted, reason)
        return accepted

    def promote(self, model_id: str, reason: str, force: bool = False) -> dict:
        m = self.reg.model(model_id)
        if not m or m["kind"] != "adapter":
            raise ControllerError(f"{model_id} is not a candidate adapter")
        if m["status"] not in ("held", "candidate") and not force:
            raise ControllerError(f"{model_id} has status {m['status']!r}; only held candidates can be promoted "
                                  "(use --force with a reason to override; the override is logged)")
        rnd = next(x for x in self.reg.rounds() if x["candidate_id"] == model_id)
        if self.reg.current_model() != rnd["incumbent_id"] and not force:
            raise ControllerError("the incumbent has changed since this candidate was evaluated; re-run a round")
        self.verify_artifact(model_id)
        if force:
            self.reg.event("forced_promotion", model_id, {"reason": reason})
        accepted = self._promote(model_id, f"manual: {reason}")
        return {"promoted": model_id, "current": accepted}

    def rollback(self, reason: str) -> dict:
        removed, restored = self.reg.pop_accepted(reason)
        m = self.reg.model(removed)
        self.reg.set_status(removed, "rolled_back", reason)
        if m["kind"] == "merged":
            self.reg.set_status(m["parent_id"], "rolled_back", reason)
        self.verify_artifact(restored)
        return {"rolled_back": removed, "current": restored}

    # integrity / reproducibility ---------------------------------------------
    def verify_artifact(self, model_id: str) -> str:
        m = self.reg.model(model_id)
        if m["kind"] == "base":
            return self.verify_base()
        sha = sha256_tree(self.ws / m["path"])
        if sha != m["sha256"]:
            raise ControllerError(f"artifact {model_id} hash mismatch: registry {m['sha256']} vs disk {sha}")
        return sha

    def reproduce(self, model_id: str) -> dict:
        """Restore a model from its manifest and re-run its recorded evaluations from scratch."""
        sha = self.verify_artifact(model_id)
        rows = self.reg.db.execute("SELECT suite, config_hash, results_sha256 FROM evals WHERE model_id=?",
                                   (model_id,)).fetchall()
        checks = []
        for row in rows:
            suite = row["suite"]
            if suite == "dev":
                path = self.ws / "splits" / "dev.jsonl"
            elif suite.startswith("regression:"):
                path = self._suite_files()[suite.split(":", 1)[1]]
            else:
                continue
            fresh = self.evaluate(model_id, suite, load_tasks(path), sha256_file(path), use_cache=False)
            checks.append({"suite": suite, "config_hash_match": fresh["config_hash"] == row["config_hash"],
                           "results_match": sha256_json(fresh) == row["results_sha256"]})
        ok = bool(checks) and all(c["config_hash_match"] and c["results_match"] for c in checks)
        return {"model_id": model_id, "artifact_sha256": sha, "checks": checks, "reproduced": ok}

    def confirm_sealed(self, model_id: str) -> dict:
        uses = len(self.reg.events("sealed_use"))
        limit = int(self.cfg["sealed"]["max_uses"])
        if uses >= limit:
            raise ControllerError(f"sealed test budget exhausted ({uses}/{limit}); it must not become a dev signal")
        path = self.ws / "splits" / "test.jsonl"
        res = self.evaluate(model_id, "sealed", load_tasks(path), sha256_file(path))
        self.reg.event("sealed_use", model_id, {"n_pass": res["n_pass"], "n_tasks": res["n_tasks"]})
        from .stats import wilson_interval
        return {"model_id": model_id, "n_pass": res["n_pass"], "n_tasks": res["n_tasks"],
                "wilson95": wilson_interval(res["n_pass"], res["n_tasks"]), "uses": uses + 1, "limit": limit}

    def status(self) -> dict:
        return {
            "workspace": str(self.ws), "current": self.reg.current_model(), "accepted_stack": self.reg.accepted_stack(),
            "models": [{k: m[k] for k in ("id", "kind", "parent_id", "status", "round", "sha256")} for m in self.reg.models()],
            "rounds": [{k: r[k] for k in ("round", "incumbent_id", "candidate_id", "decision", "manifest_sha256")}
                       for r in self.reg.rounds()],
            "sealed_uses": len(self.reg.events("sealed_use")),
            "environment": {"python": platform.python_version(), "bst": __version__},
        }

    # using models --------------------------------------------------------------
    def _require_real(self, what: str) -> None:
        if self.cfg["generation"]["backend"] != "hf":
            raise ControllerError(f"{what} needs a real model: this config uses '{self.cfg['generation']['backend']}' "
                                  "generation (dry run). Use a config from `bst quickstart`.")

    def chat(self, model_id: str, prompts: list[str] | None, compare_base: bool = False,
             max_new_tokens: int = 512) -> dict | None:
        """Talk to a registered model. prompts=None -> interactive session in this terminal."""
        import subprocess
        import sys
        self._require_real("chat")
        self.verify_artifact(model_id)
        ref = self.model_ref(model_id)
        work = self.ws / "tmp" / "chat"
        work.mkdir(parents=True, exist_ok=True)
        spec = {"model": ref, "prompts": prompts or [], "interactive": prompts is None,
                "compare_base": compare_base, "max_new_tokens": max_new_tokens,
                "load_in_4bit": bool(self.cfg["generation"].get("load_in_4bit", True)),
                "output": str(work / "chat_output.json")}
        (work / "chat_spec.json").write_text(json.dumps(spec, indent=2))
        subprocess.run([sys.executable, "-m", "bst.worker", "chat", str(work / "chat_spec.json")], check=True)
        if prompts is None:
            return None
        return json.loads((work / "chat_output.json").read_text())

    def export(self, model_id: str, ollama_name: str | None = None, quantize: str = "q4_K_M") -> dict:
        """Merge an ACCEPTED model into BF16 safetensors, write an Ollama Modelfile, optionally `ollama create`."""
        import re
        import shutil
        import subprocess
        m = self.reg.model(model_id)
        if not m:
            raise ControllerError(f"unknown model {model_id}")
        if m["kind"] != "base" and m["status"] != "accepted":
            raise ControllerError(f"{model_id} has status {m['status']!r}; only accepted models can be exported")
        if m["meta"].get("real_training") is False or m["meta"].get("real_merge") is False:
            raise ControllerError(f"{model_id} is a dry-run placeholder; there are no weights to export")
        if ollama_name and not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}(:[a-z0-9._-]{1,32})?", ollama_name):
            raise ControllerError("Ollama model names are lowercase letters, digits, '.', '_', '-' (optional :tag)")
        self.verify_artifact(model_id)
        ref = self.model_ref(model_id)
        if ref["adapter"]:
            out_dir = self.ws / "exports" / f"{model_id}-bf16"
            if not (out_dir / "config.json").exists():
                self._require_real("export")
                self.trainer.merge({**ref, "adapter": None}, Path(ref["adapter"]), out_dir)
        else:
            out_dir = Path(ref["merged_path"] or ref["base"])
            if not out_dir.is_dir():
                raise ControllerError("the base is a Hugging Face id, not a local folder; nothing to export")
        modelfile = self.ws / "exports" / f"{model_id}.Modelfile"
        modelfile.parent.mkdir(parents=True, exist_ok=True)
        modelfile.write_text(f"FROM {out_dir.resolve().as_posix()}\nPARAMETER temperature 0.2\n")
        result = {"model_id": model_id, "weights": str(out_dir), "modelfile": str(modelfile), "ollama": None}
        if ollama_name:
            exe = shutil.which("ollama")
            if not exe:
                raise ControllerError("ollama is not on PATH; install it from ollama.com, or run the printed command later")
            cmd = [exe, "create", ollama_name, "-f", str(modelfile), "--quantize", quantize]
            p = subprocess.run(cmd, capture_output=True, text=True)
            result["ollama"] = {"name": ollama_name, "command": " ".join(cmd), "returncode": p.returncode,
                                "output": (p.stdout + p.stderr)[-2000:]}
            if p.returncode != 0:
                raise ControllerError(f"ollama create failed: {(p.stdout + p.stderr)[-500:]}")
        self.reg.event("export", model_id, {k: v for k, v in result.items() if k != "ollama"} |
                       {"ollama_name": ollama_name})
        return result

    def round_manifest(self, round_no: int) -> dict:
        row = next((r for r in self.reg.rounds() if r["round"] == round_no), None)
        if row is None:
            raise ControllerError(f"no round {round_no}")
        path = self.ws / row["manifest_path"]
        if sha256_file(path) != row["manifest_sha256"]:
            raise ControllerError(f"round {round_no} manifest does not match its registered hash")
        manifest = json.loads(path.read_text())
        statuses = {m["id"]: m["status"] for m in self.reg.models()}
        return {"manifest": manifest, "manifest_sha256": row["manifest_sha256"],
                "candidate_status": statuses.get(row["candidate_id"]), "current": self.reg.current_model()}

    def consistency_check(self) -> dict:
        """Registry invariants: stack integrity, statuses, artifact hashes, no adapter stacking."""
        problems = []
        stack = self.reg.accepted_stack()
        if stack[0] != "base":
            problems.append("accepted stack does not start at base")
        for mid in stack[1:]:
            m = self.reg.model(mid)
            if m is None:
                problems.append(f"stack references unknown model {mid}")
            elif m["status"] != "accepted":
                problems.append(f"{mid} is on the accepted stack with status {m['status']}")
        for m in self.reg.models():
            if m["kind"] == "base":
                continue
            if m["status"] == "accepted" and m["id"] not in stack and m["kind"] != "adapter":
                problems.append(f"{m['id']} accepted but not on stack")
            if m["kind"] == "adapter":
                parent = self.reg.model(m["parent_id"])
                if parent is None or parent["kind"] == "adapter":
                    problems.append(f"{m['id']} has invalid parent {m['parent_id']}")
                if m["status"] == "accepted" and m["id"] not in stack and \
                        not any(self.reg.model(s)["parent_id"] == m["id"] for s in stack[1:]):
                    problems.append(f"adapter {m['id']} accepted but neither it nor its merge is on the stack")
            try:
                self.verify_artifact(m["id"])
            except ControllerError as e:
                problems.append(str(e))
        try:
            self.verify_base()
        except ControllerError as e:
            problems.append(str(e))
        return {"consistent": not problems, "problems": problems, "current": stack[-1]}
