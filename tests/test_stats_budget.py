from bst.budget import budget
from bst.stats import mcnemar_exact, paired_compare, wilson_interval


def test_wilson_50_of_100():
    lo, hi = wilson_interval(50, 100)
    assert round(lo * 100, 1) == 40.4 and round(hi * 100, 1) == 59.6


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(4, 0) - 0.125) < 1e-12
    assert mcnemar_exact(8, 1) < 0.05


def test_paired_compare_requires_same_tasks():
    import pytest
    with pytest.raises(ValueError):
        paired_compare({"a": True}, {"b": True})
    r = paired_compare({"a": True, "b": False, "c": True}, {"a": False, "b": True, "c": True})
    assert (r["wins"], r["losses"], r["ties"]) == (1, 1, 1)


def test_budget_arithmetic():
    b = budget()
    assert b["split"] == {"train": 320, "dev": 80, "test": 100}
    assert b["candidates_per_round"] == 1280
    assert b["output_tokens_per_round"] == 1_536_000
    assert b["original_400_by_8_candidates"] == 3200
    assert b["raw_weight_gib"]["3B"] == {"4bit": 1.40, "bf16": 5.59}
    assert b["raw_weight_gib"]["7B"] == {"4bit": 3.26, "bf16": 13.04}
    assert b["raw_weight_gib"]["14B"] == {"4bit": 6.52, "bf16": 26.08}
    assert b["wilson95_50_of_100"] == [40.4, 59.6]
    assert b["raw_storage_ten_7B_bf16_snapshots_gib"] == 130.39
