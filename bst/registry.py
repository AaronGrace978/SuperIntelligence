"""Controller-owned model/dataset/eval registry (SQLite).

Wall-clock timestamps live only here (in ``created_at`` columns), never inside
the hashed manifests, so two identical runs produce identical manifests.
"""
from __future__ import annotations

import datetime as _dt
import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS models(
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, parent_id TEXT, path TEXT, sha256 TEXT NOT NULL,
  status TEXT NOT NULL, round INTEGER, meta TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS datasets(
  id TEXT PRIMARY KEY, round INTEGER, path TEXT, sha256 TEXT NOT NULL, n_examples INTEGER, meta TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS rounds(
  round INTEGER PRIMARY KEY, incumbent_id TEXT, candidate_id TEXT, new_dataset_id TEXT, decision TEXT,
  manifest_path TEXT, manifest_sha256 TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS evals(
  id INTEGER PRIMARY KEY AUTOINCREMENT, model_id TEXT, suite TEXT, config_hash TEXT, results TEXT,
  results_sha256 TEXT, created_at TEXT, UNIQUE(model_id, suite, config_hash));
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, model_id TEXT, detail TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS selftests(
  id INTEGER PRIMARY KEY AUTOINCREMENT, verifier_hash TEXT, passed INTEGER, secure INTEGER, report TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
"""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


class Registry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.db.commit()

    def close(self):
        self.db.close()

    # kv -------------------------------------------------------------------
    def get(self, key: str, default=None):
        row = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def set(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO kv(key,value) VALUES(?,?)", (key, json.dumps(value)))
        self.db.commit()

    # events ---------------------------------------------------------------
    def event(self, kind: str, model_id: str | None, detail: dict) -> None:
        self.db.execute("INSERT INTO events(kind,model_id,detail,created_at) VALUES(?,?,?,?)",
                        (kind, model_id, json.dumps(detail, sort_keys=True), _now()))
        self.db.commit()

    def events(self, kind: str | None = None) -> list[dict]:
        q = "SELECT * FROM events" + (" WHERE kind=?" if kind else "") + " ORDER BY id"
        return [dict(r) for r in self.db.execute(q, (kind,) if kind else ())]

    # models ---------------------------------------------------------------
    def add_model(self, id: str, kind: str, parent_id: str | None, path: str, sha256: str, status: str,
                  round: int | None = None, meta: dict | None = None) -> None:
        if self.model(id):
            raise ValueError(f"model {id} already registered (registry entries are immutable)")
        self.db.execute("INSERT INTO models VALUES(?,?,?,?,?,?,?,?,?)",
                        (id, kind, parent_id, path, sha256, status, round, json.dumps(meta or {}, sort_keys=True), _now()))
        self.db.commit()

    def model(self, id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM models WHERE id=?", (id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["meta"] = json.loads(d["meta"])
        return d

    def models(self) -> list[dict]:
        return [self.model(r["id"]) for r in self.db.execute("SELECT id FROM models ORDER BY created_at, id")]

    def set_status(self, id: str, status: str, reason: str = "") -> None:
        if id == "base":
            raise ValueError("the base model's status is immutable")
        self.db.execute("UPDATE models SET status=? WHERE id=?", (status, id))
        self.db.commit()
        self.event("status", id, {"status": status, "reason": reason})

    # lineage pointer --------------------------------------------------------
    def current_model(self) -> str:
        stack = self.get("accepted_stack", ["base"])
        return stack[-1]

    def accepted_stack(self) -> list[str]:
        return list(self.get("accepted_stack", ["base"]))

    def push_accepted(self, model_id: str, reason: str) -> None:
        stack = self.accepted_stack()
        stack.append(model_id)
        self.set("accepted_stack", stack)
        self.event("promote", model_id, {"reason": reason, "stack": stack})

    def pop_accepted(self, reason: str) -> tuple[str, str]:
        stack = self.accepted_stack()
        if len(stack) <= 1:
            raise ValueError("nothing to roll back: the immutable base is the only accepted model")
        removed = stack.pop()
        self.set("accepted_stack", stack)
        self.event("rollback", removed, {"reason": reason, "restored": stack[-1], "stack": stack})
        return removed, stack[-1]

    # datasets ---------------------------------------------------------------
    def add_dataset(self, id: str, round: int, path: str, sha256: str, n: int, meta: dict) -> None:
        self.db.execute("INSERT INTO datasets VALUES(?,?,?,?,?,?,?)",
                        (id, round, path, sha256, n, json.dumps(meta, sort_keys=True), _now()))
        self.db.commit()

    def dataset(self, id: str) -> dict | None:
        row = self.db.execute("SELECT * FROM datasets WHERE id=?", (id,)).fetchone()
        return dict(row) if row else None

    # rounds -----------------------------------------------------------------
    def next_round(self) -> int:
        row = self.db.execute("SELECT MAX(round) AS r FROM rounds").fetchone()
        return (row["r"] or 0) + 1

    def add_round(self, round: int, incumbent: str, candidate: str | None, new_dataset: str | None,
                  decision: str, manifest_path: str, manifest_sha: str) -> None:
        self.db.execute("INSERT INTO rounds VALUES(?,?,?,?,?,?,?,?)",
                        (round, incumbent, candidate, new_dataset, decision, manifest_path, manifest_sha, _now()))
        self.db.commit()

    def rounds(self) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM rounds ORDER BY round")]

    # evals ------------------------------------------------------------------
    def get_eval(self, model_id: str, suite: str, config_hash: str) -> dict | None:
        row = self.db.execute("SELECT * FROM evals WHERE model_id=? AND suite=? AND config_hash=?",
                              (model_id, suite, config_hash)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["results"] = json.loads(d["results"])
        return d

    def add_eval(self, model_id: str, suite: str, config_hash: str, results: dict, results_sha: str) -> None:
        self.db.execute("INSERT INTO evals(model_id,suite,config_hash,results,results_sha256,created_at) VALUES(?,?,?,?,?,?)",
                        (model_id, suite, config_hash, json.dumps(results, sort_keys=True), results_sha, _now()))
        self.db.commit()

    # selftests --------------------------------------------------------------
    def add_selftest(self, report: dict) -> None:
        self.db.execute("INSERT INTO selftests(verifier_hash,passed,secure,report,created_at) VALUES(?,?,?,?,?)",
                        (report["verifier_hash"], int(report["passed"]), int(report["secure_sandbox"]),
                         json.dumps(report, sort_keys=True), _now()))
        self.db.commit()

    def latest_selftest(self, verifier_hash: str) -> dict | None:
        row = self.db.execute("SELECT * FROM selftests WHERE verifier_hash=? ORDER BY id DESC LIMIT 1",
                              (verifier_hash,)).fetchone()
        return json.loads(row["report"]) if row else None
