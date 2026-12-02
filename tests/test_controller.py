"""End-to-end dry runs. These exercise the real controller, registry, sandboxed
verifier, gate, promotion and rollback. Generation is canned (fixture) and
training is a labelled no-op: they prove the control flow, not learning."""
import json
import shutil
from pathlib import Path

import pytest

from bst.config import load_config
from bst.controller import Controller, ControllerError
from bst.hashing import sha256_file

from conftest import CONFIGS


_SELFTEST = {}


def ctl_for(tmp_path, name="dryrun.toml", **over):
    cfg = load_config(CONFIGS / name, {"workspace": str(tmp_path), **over})
    c = Controller(cfg)
    c.init()
    key = c.verifier.verifier_hash
    if key not in _SELFTEST:  # full selftest once per verifier hash per session (it includes deliberate timeouts)
        _SELFTEST[key] = c.selftest()
    else:
        c.record_selftest(_SELFTEST[key])
    return c


def snapshot(ws: Path) -> dict:
    """Every deterministic artifact the run produced, by relative path -> sha256."""
    skip = {"registry.sqlite", "timings.jsonl"}
    return {p.relative_to(ws).as_posix(): sha256_file(p) for p in sorted(ws.rglob("*"))
            if p.is_file() and p.name not in skip and "tmp" not in p.relative_to(ws).parts}


def test_two_clean_dry_runs_are_identical(tmp_path):
    a, b = ctl_for(tmp_path / "a"), ctl_for(tmp_path / "b")
    ra, rb = a.run_round(), b.run_round()
    ma = json.loads(Path(ra["manifest"]).read_text())
    mb = json.loads(Path(rb["manifest"]).read_text())
    assert ra["manifest_sha256"] == rb["manifest_sha256"]
    assert ma == mb
    for key in ("code_sha256", "config_sha256", "seeds", "splits", "verifier", "dataset", "candidate"):
        assert ma[key] == mb[key]
    assert ma["candidate"]["real_training"] is False and ma["candidate"]["trainer"] == "noop"
    assert ma["loop"].startswith("iterative RFT/SFT")
    sa, sb = snapshot(a.ws), snapshot(b.ws)
    assert sa == sb, {k for k in sa.keys() | sb.keys() if sa.get(k) != sb.get(k)}
    assert a.reg.model("adp-r0001")["sha256"] == b.reg.model("adp-r0001")["sha256"]


def test_forced_bad_candidate_is_rejected(tmp_path):
    c = ctl_for(tmp_path, "dryrun_bad.toml")
    r = c.run_round()
    assert r["decision"]["action"] == "reject"
    assert not r["decision"]["checks"]["regression:core"]
    assert c.reg.model("adp-r0001")["status"] == "rejected"
    assert c.reg.current_model() == "base"
    with pytest.raises(ControllerError):
        c.promote("adp-r0001", "should fail")
    assert c.consistency_check()["consistent"]


def test_bad_candidate_rejected_even_with_auto_promote(tmp_path):
    c = ctl_for(tmp_path, "dryrun_bad.toml", promotion={"auto_promote": True})
    assert c.run_round()["decision"]["action"] == "reject"
    assert c.reg.current_model() == "base"


def test_promote_then_rollback_restores_prior_state(tmp_path):
    c = ctl_for(tmp_path)
    r = c.run_round()
    assert r["decision"]["action"] == "hold_for_review"  # auto-promotion disabled
    assert c.reg.current_model() == "base"
    before = c.status()
    base_evals = {s: c.reg.get_eval("base", s, e["config_hash"])["results_sha256"]
                  for s, e in json.loads(Path(r["manifest"]).read_text())["evaluation"]["incumbent"].items()}

    c.promote("adp-r0001", "manual review ok")
    assert c.reg.current_model() == "adp-r0001" and c.reg.model("adp-r0001")["status"] == "accepted"
    assert c.consistency_check()["consistent"]

    out = c.rollback("test rollback")
    assert out == {"rolled_back": "adp-r0001", "current": "base"}
    assert c.reg.current_model() == "base" and c.reg.accepted_stack() == ["base"]
    assert c.reg.model("adp-r0001")["status"] == "rolled_back"
    chk = c.consistency_check()
    assert chk["consistent"], chk["problems"]
    # regression suite + dev re-run from scratch on the restored model match the recorded results
    rep = c.reproduce("base")
    assert rep["reproduced"], rep
    for s, sha in base_evals.items():
        assert any(x["suite"] == s and x["results_match"] for x in rep["checks"])
    # only lineage changed; the base record is untouched
    after = c.status()
    assert [m for m in after["models"] if m["id"] == "base"] == [m for m in before["models"] if m["id"] == "base"]
    with pytest.raises(ValueError):
        c.rollback("nothing left")  # cannot roll back past the immutable base
    assert [e["kind"] for e in c.reg.events() if e["kind"] in ("promote", "rollback")] == ["promote", "rollback"]


def test_archived_adapter_restore_and_tamper_detection(tmp_path):
    c = ctl_for(tmp_path)
    c.run_round()
    man = json.loads((c.ws / "models" / "adp-r0001.manifest.json").read_text())
    assert c.verify_artifact("adp-r0001") == man["sha256"]
    rep = c.reproduce("adp-r0001")
    assert rep["reproduced"] and all(x["config_hash_match"] for x in rep["checks"])
    (c.ws / "models" / "adp-r0001" / "NOT_A_REAL_ADAPTER.json").write_text("tampered")
    with pytest.raises(ControllerError):
        c.verify_artifact("adp-r0001")
    with pytest.raises(ControllerError):
        c.promote("adp-r0001", "tampered artifact must not be promoted")
    assert not c.consistency_check()["consistent"]


def test_rejected_round_is_archived(tmp_path):
    c = ctl_for(tmp_path, "dryrun_bad.toml")
    r = c.run_round()
    rdir = Path(r["manifest"]).parent
    for f in ("generation.jsonl", "verification.jsonl", "dataset_new.jsonl", "dataset_train.jsonl", "round_manifest.json"):
        assert (rdir / f).exists()
    assert (c.ws / "models" / "adp-r0001").exists()
    assert c.reg.rounds()[0]["decision"] == "reject"


def test_base_model_is_immutable(tmp_path):
    base = tmp_path / "base_model"
    base.mkdir()
    (base / "weights.bin").write_bytes(b"\x00" * 64)
    c = ctl_for(tmp_path / "ws", base_model={"name": "", "local_path": str(base)})
    (base / "weights.bin").write_bytes(b"\x01" * 64)
    with pytest.raises(ControllerError, match="immutable base"):
        c.run_round()
    with pytest.raises(ValueError):
        c.reg.set_status("base", "rejected")


def test_registry_entries_cannot_be_overwritten(tmp_path):
    c = ctl_for(tmp_path)
    with pytest.raises(ValueError):
        c.reg.add_model("base", "base", None, "x", "y", "base")


def test_no_adapter_stacking_with_merge_strategy(tmp_path):
    c = ctl_for(tmp_path, training={"strategy": "merge_bf16"})
    c.run_round()
    c.promote("adp-r0001", "ok")
    assert c.reg.current_model() == "bf16-r0001"
    merged = c.reg.model("bf16-r0001")
    assert merged["kind"] == "merged" and merged["parent_id"] == "adp-r0001"
    r2 = c.run_round()
    cand = c.reg.model(r2["candidate"])
    assert cand["parent_id"] == "bf16-r0001"  # new adapter sits on the merged checkpoint, not on an adapter
    assert c.model_ref(r2["candidate"])["adapter"] and c.model_ref(r2["candidate"])["merged_path"]
    c.rollback("undo merge")
    assert c.reg.current_model() == "base"
    assert c.reg.model("adp-r0001")["status"] == "rolled_back"
    assert c.consistency_check()["consistent"]


def test_retrain_from_base_accumulates_accepted_data(tmp_path):
    c = ctl_for(tmp_path)
    c.run_round()
    c.promote("adp-r0001", "ok")
    r2 = c.run_round()
    m2 = json.loads(Path(r2["manifest"]).read_text())
    assert c.reg.model(r2["candidate"])["parent_id"] == "base"
    assert m2["dataset"]["train"]["n_verified"] >= 16
    # promoted adapter solves everything -> no mixed groups -> curriculum warning
    assert m2["curriculum"]["all_pass"] == 16 and m2["warnings"]


def test_lr_sweep_trains_one_candidate_per_lr(tmp_path):
    c = ctl_for(tmp_path)
    r = c.run_round(sweep=True)
    m = json.loads(Path(r["manifest"]).read_text())
    assert [x["lr"] for x in m["candidates"]] == [2e-5, 5e-5, 1e-4]
    assert m["evaluation"]["lr_selection_used_dev"] is True
    statuses = sorted(c.reg.model(x["id"])["status"] for x in m["candidates"])
    assert statuses.count("rejected") == 2


def test_sealed_test_is_rate_limited(tmp_path):
    c = ctl_for(tmp_path, sealed={"max_uses": 2})
    c.confirm_sealed("base")
    c.confirm_sealed("base")
    with pytest.raises(ControllerError, match="budget exhausted"):
        c.confirm_sealed("base")


def test_sealed_split_never_used_in_rounds(tmp_path):
    c = ctl_for(tmp_path)
    r = c.run_round()
    m = json.loads(Path(r["manifest"]).read_text())
    assert set(m["splits"]) == {"train", "dev"}
    assert not any(e for e in c.reg.events("sealed_use"))


def test_no_verified_data_round(tmp_path):
    empty = tmp_path / "empty_fixture.jsonl"
    empty.write_text("")
    c = ctl_for(tmp_path / "ws", generation={"fixture_path": str(empty)})
    r = c.run_round()
    assert r["decision"]["action"] == "no_verified_data" and r["candidate"] is None


def test_hf_generation_with_noop_training_refused(tmp_path):
    cfg = load_config(CONFIGS / "dryrun.toml", {"workspace": str(tmp_path), "generation": {"backend": "hf"}})
    with pytest.raises(ControllerError):
        Controller(cfg).init()


def test_unpinned_real_base_refused(tmp_path):
    cfg = load_config(CONFIGS / "rtx5060ti_16gb_3b.toml", {"workspace": str(tmp_path)})
    with pytest.raises(ControllerError, match="pinned"):
        Controller(cfg).init()


def test_round_manifest_is_hash_checked(tmp_path):
    c = ctl_for(tmp_path)
    c.run_round()
    out = c.round_manifest(1)
    assert out["manifest"]["round"] == 1 and out["candidate_status"] == "held"
    path = c.ws / c.reg.rounds()[0]["manifest_path"]
    path.write_text(path.read_text().replace('"round": 1', '"round": 1 '))
    with pytest.raises(ControllerError, match="registered hash"):
        c.round_manifest(1)
