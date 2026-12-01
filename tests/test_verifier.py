import os
from dataclasses import replace

import pytest

from bst.sandbox import Limits, ProcessSandbox
from bst.selftest import CASES, SELFTEST_TASK, probe_isolation, run_selftest
from bst.verifier import Verifier


@pytest.fixture(scope="module")
def verifier():
    return Verifier(ProcessSandbox(), Limits(wall_s=3.0, cpu_s=2, memory_mb=512), workers=4)


@pytest.mark.parametrize("name,task,code,should_pass", CASES, ids=[c[0] for c in CASES])
def test_selftest_case(verifier, name, task, code, should_pass):
    vr = verifier.verify(task, code, stop_on_public_failure=False)
    assert vr.passed is should_pass, vr.reason
    if should_pass:
        # evidence that every intended test ran, not just exit code 0
        assert vr.cases_executed == vr.cases_expected == len(task.public_tests) + len(task.hidden_tests)
        assert all(c["executed"] and c["passed"] for c in vr.cases)


def test_exit_zero_is_not_sufficient(verifier):
    vr = verifier.verify(SELFTEST_TASK, "import os\nos._exit(0)\n")
    assert not vr.passed and vr.cases_executed == 0 and "no_result_frame(rc=0)" in vr.reason


def test_hidden_tests_required(verifier):
    vr = verifier.verify(replace(SELFTEST_TASK, hidden_tests=[]), "def solve(a, b):\n    return a + b\n")
    assert not vr.passed and vr.reason == "task_has_no_hidden_tests"


def test_public_pass_hidden_fail_rejected(verifier):
    vr = verifier.verify(SELFTEST_TASK, "def solve(a, b):\n    return 3\n")
    assert vr.public_passed and not vr.hidden_passed and not vr.passed


def test_expected_outputs_never_enter_sandbox(verifier):
    # The solution searches its workdir files and the runner's request for the hidden expected value and
    # returns it if found. It can only pass if the expected output leaked into the sandbox.
    code = ("import os, sys, json\n"
            "def solve(a, b):\n"
            "    needle = 'SECRET_' + 'XYZ'\n"
            "    seen = ''.join(open(f).read() for f in os.listdir('.') if os.path.isfile(f))\n"
            "    f = sys._getframe(1)\n"
            "    while f:\n"
            "        seen += repr(f.f_locals)\n"
            "        f = f.f_back\n"
            "    return needle if needle in seen else 'not_found'\n")
    task = replace(SELFTEST_TASK, public_tests=[], hidden_tests=[{"input": [1, 2], "output": "SECRET_XYZ"}])
    vr = verifier.verify(task, code, stop_on_public_failure=False)
    assert vr.cases_executed == 1 and not vr.passed and vr.reason.endswith("wrong_answer")


def test_verifier_hash_changes_with_limits():
    a = Verifier(ProcessSandbox(), Limits(wall_s=3.0))
    b = Verifier(ProcessSandbox(), Limits(wall_s=4.0))
    assert a.verifier_hash != b.verifier_hash


@pytest.mark.skipif(os.geteuid() != 0, reason="process sandbox can only drop privileges / unshare net as root")
def test_process_isolation_probe(verifier):
    p = probe_isolation(verifier)
    assert p["ok"] and p["nonroot"] and p["readonly_workdir"]


def test_full_selftest_and_process_backend_is_never_secure(verifier):
    rep = run_selftest(verifier)
    assert rep["passed"], [c for c in rep["cases"] if not c["correct"]]
    assert rep["secure_sandbox"] is False  # dev sandbox must never unlock auto-promotion
