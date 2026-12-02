"""Hardware-dependent checks. These are SKIPPED (reported as NOT RUN /
HARDWARE-BLOCKED) unless BST_GPU_TESTS=1 and a CUDA GPU plus the `gpu` extra
are present. A skip is not a pass."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bst.config import load_config
from bst.train import train_hparams

from conftest import CONFIGS, ROOT


def _gpu_ready() -> str | None:
    if os.environ.get("BST_GPU_TESTS") != "1":
        return "NOT RUN / HARDWARE-BLOCKED: set BST_GPU_TESTS=1 on a CUDA machine with `pip install -e .[gpu]`"
    try:
        import torch  # noqa: F401
        import peft, transformers, trl, bitsandbytes  # noqa: F401,E401
    except ImportError as e:
        return f"NOT RUN / HARDWARE-BLOCKED: missing dependency {e.name}"
    import torch
    if not torch.cuda.is_available():
        return "NOT RUN / HARDWARE-BLOCKED: no CUDA device"
    return None


BLOCKED = _gpu_ready()
pytestmark = pytest.mark.skipif(BLOCKED is not None, reason=BLOCKED or "")


def _memcheck(config: str, phase: str, tmp_path: Path) -> dict:
    # BST_HW_CONFIG points at your own config (e.g. the one `bst quickstart` wrote); it is used for
    # the size it matches (3B tests take a non-7B config, 7B tests a 7B one).
    override = os.environ.get("BST_HW_CONFIG")
    if override and (("7b" in Path(override).name.lower()) == ("7b" in config)):
        cfg = load_config(override)
    else:
        cfg = load_config(CONFIGS / config)
    b = cfg["base_model"]
    if b.get("local_path"):
        from bst.config import resolve_path
        ref = {"id": "base", "base": str(resolve_path(cfg, b["local_path"])), "revision": None,
               "adapter": None, "merged_path": None}
    else:
        assert b["revision"], "pin base_model.revision (or run `bst quickstart` and set BST_HW_CONFIG)"
        ref = {"id": "base", "base": b["name"], "revision": b["revision"], "adapter": None, "merged_path": None}
    spec = {"phase": phase, "model": ref, "hparams": train_hparams(cfg["training"]), "load_in_4bit": True,
            "prompt_tokens": 512, "max_new_tokens": cfg["generation"]["max_new_tokens"],
            "n": cfg["generation"]["candidates_per_task"], "output": str(tmp_path / f"{phase}.json")}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    subprocess.run([sys.executable, "-m", "bst.worker", "memcheck", str(tmp_path / "spec.json")], check=False, cwd=ROOT)
    return json.loads((tmp_path / f"{phase}.json").read_text())


@pytest.mark.parametrize("phase", ["train", "generate"])
def test_3b_memory_smoke(tmp_path, phase):
    rep = _memcheck("rtx5060ti_16gb_3b.toml", phase, tmp_path)
    assert rep["ok"], rep


@pytest.mark.parametrize("phase", ["train", "generate"])
def test_7b_memory_smoke(tmp_path, phase):
    rep = _memcheck("rtx5060ti_16gb_7b.toml", phase, tmp_path)
    assert rep["ok"], rep
