"""Configuration: TOML file deep-merged over defaults."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

DEFAULTS: dict[str, Any] = {
    "workspace": "runs/default",
    "seed": 1234,
    "base_model": {
        # Hub id + pinned revision (commit hash), or a local_path that gets hashed.
        "name": "",
        "revision": "",
        "local_path": "",
    },
    "tasks": {
        "source": "",
        "split_salt": "v1",
        "ratios": [0.64, 0.16, 0.20],  # 500 families -> 320 / 80 / 100
        "replay": "",
        "replay_ratio": 0.5,  # replay examples per new verified example
        "regression_suites": {},  # name -> path to a fixed task file
    },
    "generation": {
        "backend": "fixture",  # fixture | hf
        "fixture_path": "",
        "candidates_per_task": 4,
        "temperature": 0.8,
        "top_p": 0.95,
        "max_new_tokens": 1024,
        "batch_size": 4,
        "load_in_4bit": True,
    },
    "verifier": {
        "backend": "process",  # docker | process (process is dev-only; not a security boundary)
        "python": "",
        "docker_image": "python:3.12-slim",
        "docker_runtime": "",  # e.g. "runsc" for gVisor
        "docker_startup_grace_s": 3.0,
        "wall_s": 5.0,
        "cpu_s": 4,
        "memory_mb": 512,
        "max_procs": 32,
        "max_output_bytes": 65536,
        "max_file_bytes": 1048576,
        "max_solution_chars": 20000,
        "require_hidden_tests": True,
        "workers": 4,
        "scratch_dir": "",
    },
    "dataset": {"max_per_task": 1},
    "training": {
        "backend": "noop",  # noop | hf
        "strategy": "retrain_from_base",  # retrain_from_base | merge_bf16
        "learning_rate": 5e-5,
        "lr_sweep": [2e-5, 5e-5, 1e-4],
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "max_seq_len": 2048,
        "micro_batch_size": 1,
        "grad_accum": 16,
        "epochs": 1,
        "warmup_ratio": 0.03,
        "lr_scheduler": "cosine",
        "gradient_checkpointing": True,
        "bf16": True,
    },
    "evaluation": {"samples_per_task": 1, "temperature": 0.0, "max_new_tokens": 1024},
    "promotion": {
        "auto_promote": False,
        "min_net_wins": 2,
        "alpha": 0.05,
        "regression_tolerance": 0,
        "require_secure_sandbox": True,
        "require_selftest": True,
    },
    "curriculum": {"min_mixed_fraction": 0.1},
    "sealed": {"max_uses": 3},
}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "regression_suites":
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    base_dir = Path.cwd()
    if path:
        path = Path(path)
        base_dir = path.resolve().parent
        with open(path, "rb") as f:
            cfg = deep_merge(cfg, tomllib.load(f))
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["_config_dir"] = str(base_dir)
    return cfg


def resolve_path(cfg: dict, p: str) -> Path:
    """Resolve a path from the config relative to the config file's directory."""
    if not p:
        return Path(p)
    q = Path(p).expanduser()
    return q if q.is_absolute() else Path(cfg.get("_config_dir", ".")) / q
