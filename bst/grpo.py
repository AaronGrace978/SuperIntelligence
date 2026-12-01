"""GRPO support -- to be used only AFTER an SFT/RFT baseline exists.

What is here:
  * ``make_reward_fn``: wraps the external verifier as a TRL-style reward
    function ``f(prompts, completions, task_id, **kw) -> list[float]``.
  * ``informative_groups``: keeps only tasks whose rollout group contains
    both successes and failures; all-pass / all-fail groups give zero
    group-relative advantage.

What is NOT here: an online GRPO trainer run. The controller's loop is
offline generate -> verify -> train, i.e. iterative RFT/SFT, and must not be
described as online GRPO. Wiring this reward into ``trl.GRPOTrainer`` is a
separate, unvalidated step (see README, "GRPO").
"""
from __future__ import annotations

from .prompts import extract_code
from .tasks import Task
from .verifier import Verifier


def _text(completion) -> str:
    if isinstance(completion, list):  # conversational format: list of messages
        return "".join(m.get("content", "") for m in completion if m.get("role") == "assistant")
    return str(completion)


def make_reward_fn(verifier: Verifier, tasks_by_id: dict[str, Task]):
    def reward(prompts, completions, task_id, **kwargs) -> list[float]:
        items = [(tasks_by_id[tid], extract_code(_text(c))) for tid, c in zip(task_id, completions)]
        return [1.0 if vr.passed else 0.0 for vr in verifier.verify_many(items)]

    reward.__name__ = "external_verifier_reward"
    return reward


def informative_groups(results_by_task: dict[str, list[bool]]) -> list[str]:
    return sorted(t for t, r in results_by_task.items() if any(r) and not all(r))
