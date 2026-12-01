"""Candidate generation backends.

* FixtureGenerator -- deterministic canned completions for dry runs and tests.
  It performs no inference.
* HFSubprocessGenerator -- runs ``python -m bst.worker generate`` in a child
  process so the GPU is fully released (the process exits) before training.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from .prompts import task_prompt
from .tasks import Task


class FixtureGenerator:
    name = "fixture"

    def __init__(self, path: str | Path):
        self.entries: dict[tuple[str, str], list[str]] = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    self.entries[(d["task_id"], d.get("model", "*"))] = list(d["completions"])

    def generate(self, model_ref: dict, tasks: list[Task], n: int, temperature: float, top_p: float,
                 max_new_tokens: int, seed: int, workdir: Path | None = None) -> dict[str, list[str]]:
        out = {}
        for t in tasks:
            comps = None
            for tag in model_ref.get("tags", []) + ["*"]:
                comps = self.entries.get((t.task_id, tag))
                if comps is not None:
                    break
            if not comps:
                out[t.task_id] = [""] * n
                continue
            if temperature == 0:
                out[t.task_id] = [comps[0]] * n
            else:
                out[t.task_id] = [comps[i % len(comps)] for i in range(n)]
        return out


class HFSubprocessGenerator:
    name = "hf"

    def __init__(self, gcfg: dict):
        self.gcfg = gcfg

    def generate(self, model_ref: dict, tasks: list[Task], n: int, temperature: float, top_p: float,
                 max_new_tokens: int, seed: int, workdir: Path | None = None) -> dict[str, list[str]]:
        assert workdir is not None
        workdir.mkdir(parents=True, exist_ok=True)
        spec = {
            "model": model_ref,
            "prompts": [{"task_id": t.task_id, "text": task_prompt(t)} for t in tasks],
            "n": n, "temperature": temperature, "top_p": top_p, "max_new_tokens": max_new_tokens,
            "seed": seed, "batch_size": int(self.gcfg.get("batch_size", 4)),
            "load_in_4bit": bool(self.gcfg.get("load_in_4bit", True)),
            "output": str(workdir / "gen_output.json"),
        }
        spec_path = workdir / "gen_spec.json"
        spec_path.write_text(json.dumps(spec, indent=2))
        subprocess.run([sys.executable, "-m", "bst.worker", "generate", str(spec_path)], check=True)
        return json.loads((workdir / "gen_output.json").read_text())


def build_generator(gcfg: dict, resolve):
    if gcfg["backend"] == "fixture":
        return FixtureGenerator(resolve(gcfg["fixture_path"]))
    if gcfg["backend"] == "hf":
        return HFSubprocessGenerator(gcfg)
    raise ValueError(f"unknown generation backend {gcfg['backend']!r}")
