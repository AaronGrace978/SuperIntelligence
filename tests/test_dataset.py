from bst.dataset import curriculum_health, normalize_code, replay_slice, select_verified
from bst.prompts import extract_code
from bst.tasks import Task

T = Task(task_id="t", family="f", prompt="p", public_tests=[{"input": [1], "output": 1}],
         hidden_tests=[{"input": [2], "output": 2}])


def rec(code, passed, i):
    return {"task_id": "t", "sample_idx": i, "code": code, "model_id": "base",
            "verification": {"passed": passed, "solution_hash": str(i), "verifier_hash": "v", "cases_executed": 2}}


def test_normalize_ignores_comments_and_docstrings():
    a = "def solve(x):\n    '''doc'''\n    # c\n    return x\n"
    b = "def solve(x):  # other\n    return x\n"
    assert normalize_code(a) == normalize_code(b)


def test_select_dedups_keeps_max_and_only_passing():
    recs = [rec("def solve(x):\n    return x\n", True, 0), rec("def solve(x):  # same\n    return x\n", True, 1),
            rec("def solve(x):\n    y = x\n    return y\n", True, 2), rec("def solve(x):\n    return 0\n", False, 3)]
    one = select_verified({"t": T}, recs, 1)
    two = select_verified({"t": T}, recs, 2)
    assert len(one) == 1 and len(two) == 2
    assert all(r["source"] == "verified" for r in two)
    # training target is prompt + verified code only; no self-graded prose
    assert one[0]["completion"].startswith("```python\n") and "return x" in one[0]["completion"]
    assert "Here is" not in one[0]["completion"]


def test_selection_is_order_independent():
    recs = [rec("def solve(x):\n    return x\n", True, 0), rec("def solve(x):\n    y = x\n    return y\n", True, 1)]
    assert select_verified({"t": T}, recs, 1) == select_verified({"t": T}, list(reversed(recs)), 1)


def test_extract_code():
    assert extract_code("blah\n```python\nx = 1\n```\nmore") == "x = 1\n"
    assert extract_code("x = 2") == "x = 2\n"


def test_replay_slice_fixed(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text("".join(f'{{"prompt": "p{i}", "completion": "c{i}"}}\n' for i in range(10)))
    a = replay_slice(p, 4, 0.5, seed=1)
    assert len(a) == 2 and a == replay_slice(p, 4, 0.5, seed=1)
    assert [r["prompt"] for r in replay_slice(p, 8, 0.5, seed=1)][:0] == []


def test_curriculum_health():
    h = curriculum_health({"a": [True, True], "b": [False, False], "c": [True, False]})
    assert (h["all_pass"], h["none_pass"], h["mixed"]) == (1, 1, 1) and h["mixed_task_ids"] == ["c"]
