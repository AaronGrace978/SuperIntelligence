"""Training backends.

* NoopTrainer -- dry-run. Writes a clearly labelled placeholder (NOT_A_REAL_ADAPTER.json)
  so the control flow, lineage, and rollback can be tested. No weights are trained.
* HFSubprocessTrainer -- runs ``python -m bst.worker train`` (QLoRA SFT via
  Transformers/PEFT/TRL) in a child process, after generation has exited.

Lineage rules (enforced by the controller):
  * Adapters are never stacked. An adapter's parent is the immutable base or a
    merged BF16 checkpoint.
  * Quantized weights are never re-saved; each round loads BF16 weights and
    quantizes them fresh to NF4.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .hashing import canonical_json, sha256_file

PLACEHOLDER = "NOT_A_REAL_ADAPTER.json"


def train_hparams(tcfg: dict, learning_rate: float | None = None) -> dict:
    keys = ["lora_r", "lora_alpha", "lora_dropout", "target_modules", "max_seq_len", "micro_batch_size",
            "grad_accum", "epochs", "warmup_ratio", "lr_scheduler", "gradient_checkpointing", "bf16"]
    h = {k: tcfg[k] for k in keys}
    h["learning_rate"] = float(learning_rate if learning_rate is not None else tcfg["learning_rate"])
    h["effective_batch_size"] = h["micro_batch_size"] * h["grad_accum"]
    h["quantization"] = {"load_in_4bit": True, "quant_type": "nf4", "double_quant": True,
                         "compute_dtype": "bfloat16" if h["bf16"] else "float16"}
    return h


class NoopTrainer:
    name = "noop"
    real = False

    def train(self, parent_ref: dict, dataset_path: Path, out_dir: Path, hparams: dict, seed: int) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / PLACEHOLDER).write_text(canonical_json({
            "warning": "dry-run placeholder; no training was performed",
            "parent": parent_ref["id"], "dataset_sha256": sha256_file(dataset_path),
            "hparams": hparams, "seed": seed,
        }) + "\n")
        return {"backend": "noop", "trained": False, "steps": 0}

    def merge(self, parent_ref: dict, adapter_dir: Path, out_dir: Path) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / PLACEHOLDER).write_text(canonical_json({
            "warning": "dry-run placeholder; no merge was performed",
            "parent": parent_ref["id"], "adapter": adapter_dir.name}) + "\n")
        return {"backend": "noop", "merged": False}


class HFSubprocessTrainer:
    name = "hf"
    real = True

    def _run(self, cmd: str, spec: dict, spec_path: Path) -> dict:
        spec_path.write_text(json.dumps(spec, indent=2))
        subprocess.run([sys.executable, "-m", "bst.worker", cmd, str(spec_path)], check=True)
        return json.loads(Path(spec["metrics_out"]).read_text())

    def train(self, parent_ref: dict, dataset_path: Path, out_dir: Path, hparams: dict, seed: int) -> dict:
        out_dir.mkdir(parents=True, exist_ok=True)
        spec = {"model": parent_ref, "dataset": str(dataset_path), "output_dir": str(out_dir),
                "hparams": hparams, "seed": seed, "metrics_out": str(out_dir.parent / f"{out_dir.name}.metrics.json")}
        return self._run("train", spec, out_dir.parent / f"{out_dir.name}.train_spec.json")

    def merge(self, parent_ref: dict, adapter_dir: Path, out_dir: Path) -> dict:
        spec = {"model": parent_ref, "adapter": str(adapter_dir), "output_dir": str(out_dir),
                "metrics_out": str(out_dir.parent / f"{out_dir.name}.metrics.json")}
        return self._run("merge", spec, out_dir.parent / f"{out_dir.name}.merge_spec.json")


def build_trainer(tcfg: dict):
    if tcfg["backend"] == "noop":
        return NoopTrainer()
    if tcfg["backend"] == "hf":
        return HFSubprocessTrainer()
    raise ValueError(f"unknown training backend {tcfg['backend']!r}")
