"""quickstart / doctor / chat / export: the parts that run without a GPU."""
import json
from pathlib import Path

import pytest

from bst.config import load_config
from bst.controller import Controller, ControllerError
from bst.easy import check_local_model, doctor, quickstart

from conftest import ROOT


def fake_model(dir_: Path) -> Path:
    """Laid out like a `hf download --local-dir` of Qwen2.5-Coder-3B-Instruct (tiny placeholder bytes)."""
    dir_.mkdir(parents=True)
    for f in ["config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json",
              "merges.txt", "model.safetensors.index.json", "LICENSE", "README.md", ".gitattributes"]:
        (dir_ / f).write_text("{}")
    (dir_ / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 32)
    (dir_ / "model-00002-of-00002.safetensors").write_bytes(b"\1" * 32)
    (dir_ / ".cache" / "huggingface").mkdir(parents=True)
    (dir_ / ".cache" / "huggingface" / "download.metadata").write_text("v1")
    return dir_


@pytest.fixture
def repo(tmp_path):
    """A scratch copy of configs/ + examples/ so quickstart writes there, not into the real repo."""
    import shutil
    r = tmp_path / "repo"
    shutil.copytree(ROOT / "configs", r / "configs")
    shutil.copytree(ROOT / "examples", r / "examples")
    return r


def test_local_model_checks(tmp_path):
    good = fake_model(tmp_path / "Qwen2.5-Coder-3B-Instruct")
    assert check_local_model(good) == []
    gguf = tmp_path / "Qwen2.5-Coder-3B-Instruct-GGUF"
    gguf.mkdir()
    (gguf / "qwen2.5-coder-3b-instruct-q4_k_m.gguf").write_bytes(b"GGUF")
    probs = check_local_model(gguf)
    assert any("safetensors" in p for p in probs) and any("gguf" in p for p in probs)
    od = fake_model(tmp_path / "OneDrive" / "Desktop" / "m")
    assert any(p.startswith("warning:") and "OneDrive" in p for p in check_local_model(od))


def test_quickstart_hub_model_pins_revision(repo):
    sha = "a" * 40
    out = quickstart("qwen2.5-coder-3b", repo_root=repo, resolver=lambda n: sha,
                     downloader=lambda n, r: f"/cache/{n}@{r}")
    cfg = load_config(out["config_path"])
    assert cfg["base_model"]["name"] == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert cfg["base_model"]["revision"] == sha
    assert cfg["generation"]["backend"] == "hf" and cfg["training"]["backend"] == "hf"
    assert cfg["verifier"]["backend"] == "docker" and cfg["promotion"]["auto_promote"] is False
    for p in [cfg["tasks"]["source"], cfg["tasks"]["replay"], cfg["tasks"]["regression_suites"]["core"]]:
        assert (Path(out["config_path"]).parent / p).resolve().exists()
    assert out["next_steps"][0].endswith("init")


def test_quickstart_local_folder(repo, tmp_path):
    m = fake_model(tmp_path / "OneDrive" / "Desktop" / "Superintelligence" / "models" / "Qwen2.5-Coder-3B-Instruct")
    out = quickstart("ignored", repo_root=repo, local_path=str(m),
                     resolver=lambda n: pytest.fail("must not hit the hub"), downloader=lambda n, r: pytest.fail("no"))
    cfg = load_config(out["config_path"])
    assert Path(cfg["base_model"]["local_path"]) == m.resolve()
    assert out["warnings"] and "OneDrive" in out["warnings"][0]
    # init hashes the folder, ignoring .cache; changing .cache is fine, changing weights is refused
    c = Controller(load_config(out["config_path"], {"workspace": str(tmp_path / "ws")}))
    c.init()
    (m / ".cache" / "huggingface" / "download.metadata").write_text("v2")
    assert c.verify_base()
    (m / "model-00002-of-00002.safetensors").write_bytes(b"\2" * 32)
    with pytest.raises(ControllerError, match="immutable base"):
        c.verify_base()


def test_quickstart_rejects_gguf_folder(repo, tmp_path):
    g = tmp_path / "Qwen2.5-Coder-3B-Instruct-GGUF"
    g.mkdir()
    (g / "x.gguf").write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="not a usable model folder"):
        quickstart("x", repo_root=repo, local_path=str(g))


def test_quickstart_rejects_bad_names(repo):
    with pytest.raises(ValueError):
        quickstart("../../etc", repo_root=repo, resolver=lambda n: "a" * 40, downloader=lambda n, r: "")


def test_doctor_reports_without_changing_anything(tmp_path):
    rep = doctor(load_config(ROOT / "configs" / "dryrun.toml"))
    names = {c["name"] for c in rep["checks"]}
    assert {"Python 3.11+", "Task file", "Replay file"} <= names
    assert all(set(c) == {"name", "ok", "detail", "fix", "required"} for c in rep["checks"])
    assert all(c["fix"] for c in rep["checks"] if not c["ok"])  # every failure says how to fix it


def test_chat_and_export_refuse_dry_runs(tmp_path):
    c = Controller(load_config(ROOT / "configs" / "dryrun.toml", {"workspace": str(tmp_path)}))
    c.init()
    with pytest.raises(ControllerError, match="dry run"):
        c.chat("base", ["hi"])
    c.record_selftest(json.loads(json.dumps(__import__("bst.selftest", fromlist=["x"]).run_selftest(c.verifier))))
    c.run_round()
    with pytest.raises(ControllerError, match="only accepted"):
        c.export("adp-r0001")
    c.promote("adp-r0001", "test export guard")
    with pytest.raises(ControllerError, match="placeholder"):
        c.export("adp-r0001")
    with pytest.raises(ControllerError):
        c.export("adp-r0001", ollama_name="Bad Name; rm")
