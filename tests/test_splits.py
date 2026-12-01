from dataclasses import replace

from bst.tasks import Task, check_split_overlap, split_by_family


def word(n: int) -> str:  # digit-free, unique per family (prompt normalization maps digits to 0)
    return "".join("abcdefghij"[int(d)] for d in str(n))


def make(n_fam=500, per=2):
    return [Task(task_id=f"f{f}/t{i}", family=f"f{f}", prompt=f"family {word(f)} variant {word(i)} task",
                 public_tests=[{"input": [f, i], "output": f + i}],
                 hidden_tests=[{"input": [f, i, 1], "output": f * 1000 + i}]) for f in range(n_fam) for i in range(per)]


def test_500_families_split_320_80_100():
    s = split_by_family(make(), (0.64, 0.16, 0.20), "v1")
    fams = {k: {t.family for t in v} for k, v in s.items()}
    assert {k: len(v) for k, v in fams.items()} == {"train": 320, "dev": 80, "test": 100}
    assert not (fams["train"] & fams["dev"]) and not (fams["train"] & fams["test"]) and not (fams["dev"] & fams["test"])
    # whole families stay together
    assert all(len([t for t in v if t.family == f]) == 2 for v in s.values() for f in {t.family for t in v})


def test_split_is_deterministic_and_salted():
    a = split_by_family(make(50), salt="v1")
    b = split_by_family(list(reversed(make(50))), salt="v1")
    c = split_by_family(make(50), salt="v2")
    ids = lambda s: {k: sorted(t.task_id for t in v) for k, v in s.items()}
    assert ids(a) == ids(b)
    assert ids(a) != ids(c)


def test_clean_split_has_no_issues():
    assert check_split_overlap(split_by_family(make(100))) == []


def test_detects_family_leak():
    s = split_by_family(make(20))
    leaked = replace(s["train"][0], task_id="leak/1")
    s["test"].append(leaked)
    issues = check_split_overlap(s)
    assert any("family overlap" in i for i in issues)


def test_detects_near_duplicate_prompt_across_families():
    s = split_by_family(make(20))
    src = s["train"][0]
    dup = Task(task_id="other/1", family="other", prompt=src.prompt.upper().replace("variant", "VARIANT  "),
               public_tests=[{"input": [999], "output": 1}], hidden_tests=[{"input": [998], "output": 2}])
    # digits differ, whitespace/case differ -> still flagged as the same normalized prompt
    dup = replace(dup, prompt=dup.prompt.replace("0", "7"))
    s["dev"].append(dup)
    assert any("prompt overlap" in i for i in check_split_overlap(s))


def test_detects_shared_tests_across_families():
    s = split_by_family(make(20))
    src = s["train"][0]
    s["dev"].append(Task(task_id="z/1", family="z", prompt="totally different words here",
                         public_tests=src.public_tests, hidden_tests=src.hidden_tests))
    assert any("tests overlap" in i for i in check_split_overlap(s))
