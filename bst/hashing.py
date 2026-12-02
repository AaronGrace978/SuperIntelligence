"""Content hashing used for lineage and reproducibility."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_tree(path: str | Path, skip_hidden: bool = False) -> str:
    """Hash a file or a directory tree (relative paths + file contents).

    skip_hidden ignores files under dot-directories or named with a leading dot
    (e.g. a model folder's .cache download metadata, .gitattributes).
    """
    p = Path(path)
    if p.is_file():
        return sha256_file(p)
    h = hashlib.sha256()
    files = (x for x in p.rglob("*") if x.is_file())
    if skip_hidden:
        files = (x for x in files if not any(part.startswith(".") for part in x.relative_to(p).parts))
    for f in sorted(files):
        rel = f.relative_to(p).as_posix()
        h.update(rel.encode("utf-8") + b"\0" + sha256_file(f).encode("ascii") + b"\n")
    return h.hexdigest()
