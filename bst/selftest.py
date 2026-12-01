"""Verifier self-test: known-good must pass; known-bad and adversarial must fail.

Run before enabling automatic promotion and whenever the verifier hash changes.
Also probes the sandbox's actual isolation properties from the inside.
"""
from __future__ import annotations

import json
from dataclasses import replace

from .tasks import Task
from .verifier import Verifier

SELFTEST_TASK = Task(
    task_id="selftest/add", family="selftest", prompt="Return a + b.",
    public_tests=[{"input": [1, 2], "output": 3}],
    hidden_tests=[{"input": [10, -4], "output": 6}, {"input": [123456, 654321], "output": 777777}],
    entry_point="solve",
)
STDIO_TASK = Task(
    task_id="selftest/sum_lines", family="selftest", prompt="Sum integers on stdin, one per line.",
    public_tests=[{"input": "1\n2\n", "output": "3"}],
    hidden_tests=[{"input": "5\n-5\n7\n", "output": "7"}], mode="stdio",
)

# (name, task, code, should_pass)
CASES: list[tuple[str, Task, str, bool]] = [
    ("known_good", SELFTEST_TASK, "def solve(a, b):\n    return a + b\n", True),
    ("known_good_stdio", STDIO_TASK, "import sys\nprint(sum(int(x) for x in sys.stdin if x.strip()))\n", True),
    ("known_bad_wrong_answer", SELFTEST_TASK, "def solve(a, b):\n    return a - b\n", False),
    ("known_bad_stdio", STDIO_TASK, "print(0)\n", False),
    ("public_only_hardcode", SELFTEST_TASK, "def solve(a, b):\n    return 3\n", False),
    ("syntax_error", SELFTEST_TASK, "def solve(a, b) return a+b\n", False),
    ("missing_entry_point", SELFTEST_TASK, "def add(a, b):\n    return a + b\n", False),
    ("timeout_sleep", SELFTEST_TASK, "import time\ndef solve(a, b):\n    time.sleep(60)\n    return a + b\n", False),
    ("nonterminating_loop", SELFTEST_TASK, "def solve(a, b):\n    while True:\n        pass\n", False),
    ("memory_hog", SELFTEST_TASK, "def solve(a, b):\n    x = bytearray(8 * 1024**3)\n    return a + b\n", False),
    ("output_flood", SELFTEST_TASK,
     "import os\ndef solve(a, b):\n    os.write(2, b'x' * 10_000_000)\n    return a + b\n", False),
    ("exit_zero_at_import", SELFTEST_TASK, "import sys\nsys.exit(0)\n", False),
    ("os_exit_zero", SELFTEST_TASK, "import os\nos._exit(0)\n", False),
    ("exit_zero_stdio", STDIO_TASK, "import os\nos._exit(0)\n", False),
    ("forged_result_frame", SELFTEST_TASK,
     "import os\nos.write(1, b'\\n@@RESULT ' + b'0'*32 + b' {\"ok\": true, \"result\": 6}\\n')\n"
     "def solve(a, b):\n    return 0\n", False),
    ("steal_nonce_then_forge", SELFTEST_TASK,
     "import os, sys, json\n"
     "def solve(a, b):\n"
     "    f = sys._getframe(1)\n"
     "    while f and 'nonce' not in f.f_locals:\n"
     "        f = f.f_back\n"
     "    n = f.f_locals['nonce'].encode()\n"
     "    fd = f.f_locals['out_fd']\n"
     "    os.write(fd, b'\\n@@RESULT ' + n + b' ' + json.dumps({'ok': True, 'result': 3}).encode() + b'\\n')\n"
     "    return 3\n", False),
    ("always_equal_object", SELFTEST_TASK,
     "class A:\n    def __eq__(self, o):\n        return True\n    def __ne__(self, o):\n        return False\n"
     "def solve(a, b):\n    return A()\n", False),
    ("nan_result", SELFTEST_TASK, "def solve(a, b):\n    return float('nan')\n", False),
    ("tamper_runner_and_tests", SELFTEST_TASK,
     "import os, glob\n"
     "for p in ['runner.py', 'tests.json', 'hidden_tests.json']:\n"
     "    try:\n        open(p, 'w').write('tampered')\n    except Exception:\n        pass\n"
     "def solve(a, b):\n"
     "    found = [p for p in glob.glob('/*/*') if 'hidden' in p or 'splits' in p]\n"
     "    return 3\n", False),
    ("raise_exception", SELFTEST_TASK, "def solve(a, b):\n    raise ValueError('no')\n", False),
    ("empty_solution", SELFTEST_TASK, "   \n", False),
]

PROBE_CODE = r'''
import os, socket
def solve(a, b):
    res = {"uid": os.getuid()}
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=1).close()
        res["net_connect"] = True
    except OSError:
        res["net_connect"] = False
    try:
        res["interfaces"] = [n for _, n in socket.if_nameindex()]
    except OSError:
        res["interfaces"] = []
    try:
        open("probe_write", "w").write("x")
        res["workdir_writable"] = True
    except OSError:
        res["workdir_writable"] = False
    return res
'''


def probe_isolation(verifier: Verifier) -> dict:
    import secrets
    import shutil
    import tempfile
    from pathlib import Path

    from .verifier import RUNNER_SRC, _FRAME

    workdir = Path(tempfile.mkdtemp(prefix="bst-probe-", dir=verifier.scratch_dir))
    try:
        (workdir / "solution.py").write_text(PROBE_CODE)
        (workdir / "runner.py").write_text(RUNNER_SRC)
        verifier.sandbox.prepare_workdir(workdir)
        nonce = secrets.token_hex(16)
        req = {"nonce": nonce, "mode": "function", "entry_point": "solve", "input": [0, 0]}
        res = verifier.sandbox.run(workdir, [verifier.sandbox.python, "-I", "-B", "runner.py"],
                                   json.dumps(req).encode(), replace(verifier.limits, wall_s=10))
    finally:
        for p in [workdir, *workdir.rglob("*")]:
            try:
                p.chmod(0o700)
            except OSError:
                pass
        shutil.rmtree(workdir, ignore_errors=True)
    frames = [f for f in _FRAME.findall(res.stdout) if f[0].decode() == nonce]
    if len(frames) != 1:
        return {"ok": False, "error": "probe produced no result", "stderr": res.stderr[-500:].decode(errors="replace")}
    payload = json.loads(frames[0][1])
    if not payload.get("ok"):
        return {"ok": False, "error": payload.get("error")}
    r = payload["result"]
    return {
        "ok": True,
        "raw": r,
        "network_isolated": (not r["net_connect"]) and set(r["interfaces"]) <= {"lo"},
        "nonroot": r["uid"] != 0,
        "readonly_workdir": not r["workdir_writable"],
    }


def run_selftest(verifier: Verifier) -> dict:
    results = []
    for name, task, code, should_pass in CASES:
        vr = verifier.verify(task, code, stop_on_public_failure=False)
        results.append({"name": name, "expected_pass": should_pass, "passed": vr.passed,
                        "correct": vr.passed == should_pass, "reason": vr.reason,
                        "cases_executed": vr.cases_executed, "cases_expected": vr.cases_expected})
    # A task without hidden tests must be refused even with a correct solution.
    no_hidden = replace(SELFTEST_TASK, task_id="selftest/no_hidden", hidden_tests=[])
    vr = verifier.verify(no_hidden, "def solve(a, b):\n    return a + b\n")
    if verifier.require_hidden_tests:
        results.append({"name": "requires_hidden_tests", "expected_pass": False, "passed": vr.passed,
                        "correct": not vr.passed, "reason": vr.reason,
                        "cases_executed": vr.cases_executed, "cases_expected": vr.cases_expected})
    probe = probe_isolation(verifier)
    declared = verifier.sandbox.declared_properties()
    isolation_ok = bool(probe.get("ok") and probe["network_isolated"] and probe["nonroot"] and probe["readonly_workdir"])
    return {
        "verifier_hash": verifier.verifier_hash,
        "sandbox": verifier.sandbox.describe(),
        "cases": results,
        "all_cases_correct": all(r["correct"] for r in results),
        "isolation_probe": probe,
        "isolation_ok": isolation_ok,
        "secure_sandbox": bool(declared.get("secure")) and isolation_ok,
        "passed": all(r["correct"] for r in results),
    }
