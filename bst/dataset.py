"""Verified-solution selection, deduplication, and replay mixing."""
from __future__ import annotations

import ast
import json
import math
import random
import re
from pathlib import Path

from .hashing import sha256_file, sha256_text
from .prompts import task_prompt, training_completion
from .tasks import Task


def normalize_code(code: str) -> str:
    """Strip comments/docstrings and normalize formatting for dedup."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return re.sub(r"\s+", " ", code).strip()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def select_verified(tasks_by_id: dict[str, Task], records: list[dict], max_per_task: int = 1) -> list[dict]:
    """records: dicts with task_id, sample_idx, code, verification (dict), model_id.

    Keeps passing, deduplicated solutions; at most ``max_per_task`` per task,
    preferring shorter normalized code (ties broken by hash, deterministic).
    """
    by_task: dict[str, dict[str, dict]] = {}
    for r in records:
        if not r["verification"]["passed"]:
            continue
        norm = normalize_code(r["code"])
        key = sha256_text(norm)
        cand = by_task.setdefault(r["task_id"], {})
        if key not in cand:
            cand[key] = {**r, "normalized_hash": key, "_rank": (norm.count("\n"), len(norm), key)}
    out = []
    for task_id in sorted(by_task):
        ranked = sorted(by_task[task_id].values(), key=lambda x: x["_rank"])[:max_per_task]
        for r in ranked:
            t = tasks_by_id[task_id]
            v = r["verification"]
            out.append({
                "prompt": task_prompt(t),
                "completion": training_completion(r["code"]),
                "source": "verified",
                "provenance": {
                    "task_id": task_id, "task_hash": t.content_hash, "task_version": t.version,
                    "solution_hash": v["solution_hash"], "normalized_hash": r["normalized_hash"],
                    "verifier_hash": v["verifier_hash"], "generator_model": r["model_id"],
                    "sample_idx": r["sample_idx"], "cases_executed": v["cases_executed"],
                },
            })
    return out


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> str:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    return sha256_file(path)


def replay_slice(replay_path: Path | None, n_new: int, ratio: float, seed: int) -> list[dict]:
    """Fixed trusted replay slice: a seeded permutation that does not depend on the round."""
    if not replay_path or not n_new or ratio <= 0:
        return []
    rows = load_jsonl(replay_path)
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    k = min(len(rows), math.ceil(n_new * ratio))
    return [{"prompt": rows[i]["prompt"], "completion": rows[i]["completion"], "source": "replay",
             "provenance": {"replay_index": i}} for i in sorted(order[:k])]


def curriculum_health(results_by_task: dict[str, list[bool]]) -> dict:
    n = len(results_by_task)
    all_pass = sorted(t for t, r in results_by_task.items() if r and all(r))
    none_pass = sorted(t for t, r in results_by_task.items() if not any(r))
    mixed = sorted(t for t in results_by_task if t not in set(all_pass) | set(none_pass))
    return {
        "n_tasks": n,
        "all_pass": len(all_pass), "none_pass": len(none_pass), "mixed": len(mixed),
        "mixed_fraction": (len(mixed) / n) if n else 0.0,
        "mixed_task_ids": mixed,  # GRPO-informative: group contains both successes and failures
    }
