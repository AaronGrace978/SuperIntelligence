"""Prompt construction and code extraction shared by generation and training."""
from __future__ import annotations

import json
import re

from .tasks import Task

INSTRUCTION = ("Solve the following programming task in Python.\n"
               "Respond with exactly one ```python code block containing the complete solution.")


def task_prompt(task: Task) -> str:
    parts = [INSTRUCTION, "", task.prompt.strip(), ""]
    if task.mode == "function":
        parts.append(f"Define a function named `{task.entry_point}`.")
        for c in task.public_tests:
            args = ", ".join(json.dumps(a) for a in c["input"])
            parts.append(f"Example: {task.entry_point}({args}) == {json.dumps(c['output'])}")
    else:
        parts.append("Read from standard input and write the answer to standard output.")
        for c in task.public_tests:
            parts.append(f"Example input:\n{c['input']}\nExample output:\n{c['output']}")
    return "\n".join(parts)


def render_chat(tokenizer, user_text: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                             add_generation_prompt=True)
    return user_text + "\n\n"


_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code(completion: str) -> str:
    blocks = _BLOCK.findall(completion)
    if blocks:
        return blocks[-1].strip("\n") + "\n"
    return completion.strip() + "\n"


def training_completion(code: str) -> str:
    """Training target: the verified solution only, no self-graded prose."""
    return f"```python\n{code.strip()}\n```"
