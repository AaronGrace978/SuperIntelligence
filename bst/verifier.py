"""External verifier: runs each test case in a fresh sandbox and compares outside it.

Design points:
  * Expected outputs never enter the sandbox. The sandbox receives one case's
    input; the trusted controller compares the returned value.
  * Each case runs in its own fresh workdir and process, so tampering with the
    runner or files cannot affect other cases.
  * "Tests actually ran" is evidenced per case: the trusted runner must emit
    exactly one result frame tagged with a fresh random nonce. A process that
    exits 0 without producing that frame (sys.exit / os._exit at import,
    crash, timeout) fails. exit_code == 0 is never sufficient.
  * Results cross the boundary as strict JSON, so objects with a rigged
    ``__eq__`` cannot pass.
  * A task with no hidden tests is rejected when ``require_hidden_tests``.
"""
from __future__ import annotations

import json
import math
import re
import secrets
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .hashing import canonical_json, sha256_file, sha256_json, sha256_text
from .sandbox import Limits, Sandbox
from .tasks import Task

RUNNER_SRC = r'''
import importlib.util, io, json, os, runpy, sys

def _main():
    req = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    nonce = req["nonce"]
    mode = req["mode"]
    out_fd = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    buf = io.StringIO()
    sys.stdout = buf
    sys.stdin = io.StringIO(req["input"] if mode == "stdio" else "")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "solution.py")
    try:
        if mode == "function":
            spec = importlib.util.spec_from_file_location("solution", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, req["entry_point"])
            payload = {"ok": True, "result": fn(*req["input"])}
        else:
            try:
                runpy.run_path(path, run_name="__main__")
            except SystemExit as e:
                if e.code not in (None, 0):
                    raise
            payload = {"ok": True, "stdout": buf.getvalue()}
    except SystemExit:
        payload = {"ok": False, "error": "SystemExit"}
    except BaseException as e:
        payload = {"ok": False, "error": type(e).__name__}
    try:
        line = json.dumps(payload, allow_nan=False)
    except BaseException:
        line = json.dumps({"ok": False, "error": "UnserializableResult"})
    os.write(out_fd, b"\n@@RESULT " + nonce.encode() + b" " + line.encode() + b"\n")
    os._exit(0)

_main()
'''

_FRAME = re.compile(rb"^@@RESULT ([0-9a-f]{32}) (.*)$", re.MULTILINE)


@dataclass
class CaseResult:
    kind: str  # public | hidden
    index: int
    executed: bool  # exactly one valid result frame was received
    passed: bool
    reason: str
    wall_s: float


@dataclass
class VerificationResult:
    task_id: str
    task_hash: str
    solution_hash: str
    verifier_hash: str
    sandbox: str
    passed: bool
    public_passed: bool
    hidden_passed: bool
    n_public: int
    n_hidden: int
    cases_expected: int
    cases_executed: int
    reason: str
    cases: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _values_equal(actual, expected, abs_tol: float | None) -> bool:
    if abs_tol is not None:
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            return (isinstance(actual, (int, float)) and not isinstance(actual, bool)
                    and math.isfinite(actual) and abs(actual - expected) <= abs_tol)
        if isinstance(expected, list):
            return (isinstance(actual, list) and len(actual) == len(expected)
                    and all(_values_equal(a, e, abs_tol) for a, e in zip(actual, expected)))
        if isinstance(expected, dict):
            return (isinstance(actual, dict) and actual.keys() == expected.keys()
                    and all(_values_equal(actual[k], expected[k], abs_tol) for k in expected))
    return canonical_json(actual) == canonical_json(expected)


def _norm_stdout(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.strip("\n").splitlines())


class Verifier:
    def __init__(self, sandbox: Sandbox, limits: Limits, require_hidden_tests: bool = True,
                 max_solution_chars: int = 20000, workers: int = 4, scratch_dir: str | None = None):
        self.sandbox = sandbox
        self.limits = limits
        self.require_hidden_tests = require_hidden_tests
        self.max_solution_chars = max_solution_chars
        self.workers = max(1, workers)
        self.scratch_dir = scratch_dir or None

    @property
    def verifier_hash(self) -> str:
        here = Path(__file__).parent
        return sha256_json({
            "runner": sha256_text(RUNNER_SRC),
            "verifier_py": sha256_file(here / "verifier.py"),
            "sandbox_py": sha256_file(here / "sandbox.py"),
            "sandbox": self.sandbox.describe(),
            "limits": asdict(self.limits),
            "require_hidden_tests": self.require_hidden_tests,
            "max_solution_chars": self.max_solution_chars,
        })

    def _run_case(self, task: Task, code: str, case: dict, kind: str, idx: int) -> CaseResult:
        limits = self.limits
        if task.time_limit_s:
            limits = replace(limits, wall_s=min(float(task.time_limit_s), limits.wall_s))
        workdir = Path(tempfile.mkdtemp(prefix="bst-case-", dir=self.scratch_dir))
        try:
            (workdir / "solution.py").write_text(code, encoding="utf-8")
            (workdir / "runner.py").write_text(RUNNER_SRC, encoding="utf-8")
            self.sandbox.prepare_workdir(workdir)
            nonce = secrets.token_hex(16)
            req = {"nonce": nonce, "mode": task.mode, "entry_point": task.entry_point, "input": case["input"]}
            res = self.sandbox.run(workdir, [self.sandbox.python, "-I", "-B", "runner.py"],
                                   json.dumps(req).encode("utf-8"), limits)
        finally:
            for p in [workdir, *workdir.rglob("*")]:
                try:
                    p.chmod(0o700)
                except OSError:
                    pass
            shutil.rmtree(workdir, ignore_errors=True)

        if res.timed_out:
            return CaseResult(kind, idx, False, False, "timeout", res.wall_s)
        if res.output_truncated:
            return CaseResult(kind, idx, False, False, "output_limit", res.wall_s)
        frames = _FRAME.findall(res.stdout)
        mine = [f for f in frames if f[0].decode() == nonce]
        if len(frames) != len(mine):
            return CaseResult(kind, idx, False, False, "forged_frame", res.wall_s)
        if len(mine) != 1:
            reason = "no_result_frame" if not mine else "multiple_result_frames"
            return CaseResult(kind, idx, False, False, f"{reason}(rc={res.returncode})", res.wall_s)
        try:
            payload = json.loads(mine[0][1])
        except json.JSONDecodeError:
            return CaseResult(kind, idx, False, False, "bad_frame", res.wall_s)
        if not payload.get("ok"):
            return CaseResult(kind, idx, True, False, f"error:{payload.get('error')}", res.wall_s)
        if task.mode == "function":
            ok = _values_equal(payload.get("result"), case["output"], case.get("abs_tol"))
        else:
            ok = _norm_stdout(str(payload.get("stdout", ""))) == _norm_stdout(str(case["output"]))
        return CaseResult(kind, idx, True, ok, "ok" if ok else "wrong_answer", res.wall_s)

    def verify(self, task: Task, code: str, stop_on_public_failure: bool = True) -> VerificationResult:
        n_pub, n_hid = len(task.public_tests), len(task.hidden_tests)
        base = dict(task_id=task.task_id, task_hash=task.content_hash, solution_hash=sha256_text(code),
                    verifier_hash=self.verifier_hash, sandbox=self.sandbox.name, n_public=n_pub,
                    n_hidden=n_hid, cases_expected=n_pub + n_hid)
        if self.require_hidden_tests and n_hid == 0:
            return VerificationResult(**base, passed=False, public_passed=False, hidden_passed=False,
                                      cases_executed=0, reason="task_has_no_hidden_tests")
        if not code.strip():
            return VerificationResult(**base, passed=False, public_passed=False, hidden_passed=False,
                                      cases_executed=0, reason="empty_solution")
        if len(code) > self.max_solution_chars:
            return VerificationResult(**base, passed=False, public_passed=False, hidden_passed=False,
                                      cases_executed=0, reason="solution_too_long")
        cases: list[CaseResult] = []
        for i, c in enumerate(task.public_tests):
            cases.append(self._run_case(task, code, c, "public", i))
        public_ok = all(c.passed for c in cases)
        if public_ok or not stop_on_public_failure:
            for i, c in enumerate(task.hidden_tests):
                cases.append(self._run_case(task, code, c, "hidden", i))
        hidden = [c for c in cases if c.kind == "hidden"]
        hidden_ok = len(hidden) == n_hid and all(c.passed for c in hidden)
        executed = sum(c.executed for c in cases)
        passed = public_ok and hidden_ok and executed == n_pub + n_hid
        failing = next((c for c in cases if not c.passed), None)
        reason = "pass" if passed else (f"{failing.kind}[{failing.index}]:{failing.reason}" if failing
                                        else "not_all_cases_executed")
        return VerificationResult(**base, passed=passed, public_passed=public_ok, hidden_passed=hidden_ok,
                                  cases_executed=executed, reason=reason, cases=[asdict(c) for c in cases])

    def verify_many(self, items: list[tuple[Task, str]]) -> list[VerificationResult]:
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            return list(ex.map(lambda it: self.verify(*it), items))


def build_verifier(vcfg: dict) -> Verifier:
    from .sandbox import build_sandbox, limits_from_config
    return Verifier(build_sandbox(vcfg), limits_from_config(vcfg),
                    require_hidden_tests=bool(vcfg.get("require_hidden_tests", True)),
                    max_solution_chars=int(vcfg.get("max_solution_chars", 20000)),
                    workers=int(vcfg.get("workers", 4)), scratch_dir=vcfg.get("scratch_dir") or None)
