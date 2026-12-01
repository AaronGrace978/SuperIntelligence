from bst.config import DEFAULTS
from bst.promotion import decide

P = dict(DEFAULTS["promotion"])
GOOD_SELFTEST = {"passed": True, "secure_sandbox": True}


def dev(w, l, p):
    return {"wins": w, "losses": l, "p_value": p}


def reg(i, c):
    return {"incumbent_pass": i, "candidate_pass": c, "loss_tasks": []}


def test_auto_promotion_disabled_by_default():
    assert DEFAULTS["promotion"]["auto_promote"] is False
    d = decide(dev(10, 1, 0.01), {"core": reg(5, 5)}, GOOD_SELFTEST, P)
    assert d.action == "hold_for_review"


def test_auto_promote_when_enabled():
    assert decide(dev(10, 1, 0.01), {"core": reg(5, 5)}, GOOD_SELFTEST, {**P, "auto_promote": True}).action == "promote"


def test_regression_blocks():
    d = decide(dev(10, 1, 0.01), {"core": reg(5, 4)}, GOOD_SELFTEST, {**P, "auto_promote": True})
    assert d.action == "reject" and not d.checks["regression:core"]


def test_not_significant_blocks():
    assert decide(dev(3, 1, 0.62), {}, GOOD_SELFTEST, P).action == "reject"


def test_insecure_sandbox_blocks():
    d = decide(dev(10, 1, 0.01), {}, {"passed": True, "secure_sandbox": False}, {**P, "auto_promote": True})
    assert d.action == "reject" and not d.checks["secure_sandbox"]


def test_missing_selftest_blocks():
    assert decide(dev(10, 1, 0.01), {}, None, P).action == "reject"
