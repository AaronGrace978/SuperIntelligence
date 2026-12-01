"""Versioned tasks, family-level splitting, and leak checks."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .hashing import sha256_json, sha256_text

MODES = ("function", "stdio")


@dataclass(frozen=True)
class Task:
    task_id: str
    family: str
    prompt: str
    public_tests: list
    hidden_tests: list
    mode: str = "function"
    entry_point: str = "solve"
    version: int = 1
    time_limit_s: float | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        d = asdict(self)
        d.pop("metadata", None)
        return sha256_json(d)

    def to_dict(self) -> dict:
        return asdict(self)


def task_from_dict(d: dict[str, Any]) -> Task:
    t = Task(
        task_id=str(d["task_id"]),
        family=str(d.get("family") or d["task_id"]),
        prompt=str(d["prompt"]),
        public_tests=list(d.get("public_tests", [])),
        hidden_tests=list(d.get("hidden_tests", [])),
        mode=d.get("mode", "function"),
        entry_point=d.get("entry_point", "solve"),
        version=int(d.get("version", 1)),
        time_limit_s=d.get("time_limit_s"),
        metadata=dict(d.get("metadata", {})),
    )
    validate_task(t)
    return t


def validate_task(t: Task) -> None:
    if t.mode not in MODES:
        raise ValueError(f"{t.task_id}: mode must be one of {MODES}")
    if not t.entry_point.isidentifier():
        raise ValueError(f"{t.task_id}: entry_point must be an identifier")
    for case in t.public_tests + t.hidden_tests:
        if "input" not in case or "output" not in case:
            raise ValueError(f"{t.task_id}: each test needs 'input' and 'output'")
        if t.mode == "function" and not isinstance(case["input"], list):
            raise ValueError(f"{t.task_id}: function-mode input must be a list of positional args")
        if t.mode == "stdio" and not isinstance(case["input"], str):
            raise ValueError(f"{t.task_id}: stdio-mode input must be a string")


def load_tasks(path: str | Path) -> list[Task]:
    tasks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tasks.append(task_from_dict(json.loads(line)))
    ids = [t.task_id for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate task_id in {path}")
    return tasks


def write_tasks(path: str | Path, tasks: list[Task]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict(), sort_keys=True) + "\n")


def split_by_family(tasks: list[Task], ratios=(0.64, 0.16, 0.20), salt: str = "v1") -> dict[str, list[Task]]:
    """Deterministically assign whole families (templates) to train/dev/test."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    fams = sorted({t.family for t in tasks}, key=lambda f: sha256_text(f"{salt}:{f}"))
    n = len(fams)
    n_train = round(n * ratios[0])
    n_dev = round(n * ratios[1])
    assign = {}
    for i, f in enumerate(fams):
        assign[f] = "train" if i < n_train else "dev" if i < n_train + n_dev else "test"
    out: dict[str, list[Task]] = {"train": [], "dev": [], "test": []}
    for t in tasks:
        out[assign[t.family]].append(t)
    return out


def _norm_prompt(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\d+", "0", text)
    return re.sub(r"[^a-z0]+", " ", text).strip()


def _norm_tests(t: Task) -> str:
    return sha256_json(sorted(json.dumps(c, sort_keys=True) for c in t.public_tests + t.hidden_tests))


def check_split_overlap(splits: dict[str, list[Task]]) -> list[str]:
    """Return a list of leakage issues across splits (empty list == clean)."""
    issues = []
    owners: dict[tuple[str, str], str] = {}
    for split, tasks in splits.items():
        for t in tasks:
            keys = [
                ("family", t.family),
                ("task_id", t.task_id),
                ("prompt", sha256_text(_norm_prompt(t.prompt))),
                ("tests", _norm_tests(t)),
            ]
            for key in keys:
                prev = owners.get(key)
                if prev is not None and prev != split:
                    issues.append(f"{key[0]} overlap between {prev} and {split}: task {t.task_id}")
                owners.setdefault(key, split)
    return issues
