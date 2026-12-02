"""The easy path: check the PC (doctor) and get a pinned model + ready config (quickstart).

Neither function trains or evaluates anything. quickstart resolves the model's
current commit on Hugging Face, pins it, optionally downloads that exact
revision, and writes a config that points at the example tasks.
"""
from __future__ import annotations

import importlib
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parents[1]

# Licence notes are as remembered when this was written: check the model card before commercial use.
PRESETS: dict[str, dict] = {
    "qwen2.5-coder-1.5b": {
        "name": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "template": "rtx5060ti_16gb_3b.toml",
        "size": "1.5B (~3 GB download)", "licence": "Apache-2.0 (verify on the model card)",
        "note": "Fastest. Best first run on a 16 GB card.",
    },
    "qwen2.5-coder-3b": {
        "name": "Qwen/Qwen2.5-Coder-3B-Instruct", "template": "rtx5060ti_16gb_3b.toml",
        "size": "3B (~6 GB download)", "licence": "Qwen Research licence, non-commercial (verify on the model card)",
        "note": "Recommended stage 1 model for personal experiments.",
    },
    "qwen2.5-coder-7b": {
        "name": "Qwen/Qwen2.5-Coder-7B-Instruct", "template": "rtx5060ti_16gb_7b.toml",
        "size": "7B (~15 GB download)", "licence": "Apache-2.0 (verify on the model card)",
        "note": "Only after the 7B memory test passes on your GPU.",
    },
}

MODEL_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")


# --------------------------------------------------------------------------- doctor

def _check(name: str, ok: bool, detail: str = "", fix: str = "", required: bool = True) -> dict:
    return {"name": name, "ok": bool(ok), "detail": detail, "fix": "" if ok else fix, "required": required}


def _run(cmd: list[str], timeout: float = 20) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, str(e)


def _version(mod: str) -> str | None:
    try:
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "installed")
    except Exception:  # noqa: BLE001 - any import failure means "not usable"
        return None


def doctor(cfg: dict | None = None) -> dict:
    """Check everything a real run needs. Never changes anything."""
    checks = []
    py_ok = sys.version_info >= (3, 11)
    checks.append(_check("Python 3.11+", py_ok, platform.python_version(), "Install Python 3.12 from python.org"))
    checks.append(_check("Operating system", True, f"{platform.system()} {platform.release()}", required=False))

    docker = shutil.which("docker")
    if not docker:
        checks.append(_check("Docker", False, "not found", "Install Docker Desktop and start it"))
    else:
        rc, out = _run([docker, "info", "--format", "{{.ServerVersion}}"])
        checks.append(_check("Docker running", rc == 0, out.splitlines()[0] if rc == 0 and out else out[-200:],
                             "Start Docker Desktop (whale icon) and wait until it says running"))
        if rc == 0:
            rc2, _ = _run([docker, "image", "inspect", "python:3.12-slim"])
            checks.append(_check("Sandbox image python:3.12-slim", rc2 == 0, "present" if rc2 == 0 else "missing",
                                 "Run: docker pull python:3.12-slim (the first self-test also pulls it)"))

    torch_v = _version("torch")
    if not torch_v:
        checks.append(_check("PyTorch", False, "not installed",
                             "pip install torch --index-url https://download.pytorch.org/whl/cu128"))
    else:
        import torch
        cuda = torch.cuda.is_available()
        detail = f"torch {torch_v}, CUDA build {torch.version.cuda}"
        checks.append(_check("PyTorch with CUDA", cuda, detail,
                             "Reinstall the CUDA build: pip install --force-reinstall torch --index-url "
                             "https://download.pytorch.org/whl/cu128 (and update the NVIDIA driver)"))
        if cuda:
            p = torch.cuda.get_device_properties(0)
            gib = p.total_memory / 2**30
            checks.append(_check("GPU", True, f"{p.name}, {gib:.1f} GiB, compute {p.major}.{p.minor}", required=False))
            checks.append(_check("BF16 support", torch.cuda.is_bf16_supported(), "",
                                 "Set training.bf16 = false in the config", required=False))
    for mod, pkg in [("transformers", "transformers"), ("peft", "peft"), ("trl", "trl"),
                     ("bitsandbytes", "bitsandbytes"), ("datasets", "datasets"), ("huggingface_hub", "huggingface_hub")]:
        v = _version(mod)
        checks.append(_check(f"Package {pkg}", bool(v), v or "missing", "pip install -e .[gpu]"))
    ollama = shutil.which("ollama")
    checks.append(_check("Ollama (only for Export to Ollama)", bool(ollama), ollama or "not found",
                         "Optional: install from ollama.com to use trained models in WorkBot", required=False))

    if cfg is not None:
        checks.extend(_config_checks(cfg))
    required_ok = all(c["ok"] for c in checks if c["required"])
    return {"ready_for_real_runs": required_ok, "checks": checks}


def _config_checks(cfg: dict) -> list[dict]:
    from .config import resolve_path
    out = []
    b = cfg["base_model"]
    real = cfg["generation"]["backend"] == "hf"
    out.append(_check("Config", True, f"{cfg['generation']['backend']} generation, {cfg['training']['backend']} training, "
                      f"{cfg['verifier']['backend']} sandbox", required=False))
    if real and b.get("local_path"):
        lp = resolve_path(cfg, b["local_path"])
        probs = check_local_model(lp)
        fatal = [p for p in probs if not p.startswith("warning:")]
        out.append(_check("Local model folder", not fatal, str(lp) if not probs else "; ".join(probs),
                          "Point base_model.local_path at the safetensors model folder"))
        if not fatal and probs:
            out.append(_check("Model location", False, probs[0], probs[0], required=False))
    elif real:
        out.append(_check("Base model pinned", bool(b.get("revision")), f"{b.get('name')}@{(b.get('revision') or '')[:12]}",
                          "Run: bst quickstart"))
        if b.get("revision") and _version("huggingface_hub"):
            try:
                from huggingface_hub import snapshot_download
                snapshot_download(b["name"], revision=b["revision"], local_files_only=True)
                out.append(_check("Model downloaded", True, "in the Hugging Face cache"))
            except Exception:  # noqa: BLE001
                out.append(_check("Model downloaded", False, "not in the local cache",
                                  "Run: bst quickstart (or the first round downloads it)", required=False))
    for label, p in [("Task file", cfg["tasks"]["source"]), ("Replay file", cfg["tasks"]["replay"]),
                     *[(f"Regression suite {k}", v) for k, v in cfg["tasks"]["regression_suites"].items()]]:
        if p:
            path = resolve_path(cfg, p)
            out.append(_check(label, path.exists(), str(path), "Fix the path in the config or run bst quickstart"))
    if cfg["verifier"]["backend"] == "process" and os.name == "nt":
        out.append(_check("Sandbox backend", False, "process", "Use verifier.backend = 'docker' on Windows"))
    return out


# --------------------------------------------------------------------------- quickstart

def resolve_revision(name: str) -> str:
    from huggingface_hub import HfApi
    sha = HfApi().model_info(name).sha
    if not sha or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError(f"could not resolve a commit hash for {name}")
    return sha


def download_revision(name: str, revision: str) -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(name, revision=revision)


def _set(text: str, section: str, key: str, value: str) -> str:
    """Replace `key = ...` inside [section] (first occurrence), keeping the rest of the line's comment."""
    pattern = re.compile(rf"(^\[{re.escape(section)}\]\s*$.*?^{re.escape(key)}\s*=\s*)(\"[^\"]*\"|[^#\n]+)",
                         re.MULTILINE | re.DOTALL)
    new, n = pattern.subn(lambda m: m.group(1) + value, text, count=1)
    if n != 1:
        raise RuntimeError(f"template has no {key} in [{section}]")
    return new


REQUIRED_MODEL_FILES = ("config.json", "tokenizer_config.json")


def check_local_model(path: Path) -> list[str]:
    """Problems with a local Hugging Face (safetensors) model folder; empty list == usable."""
    problems = []
    if not path.is_dir():
        return [f"{path} is not a folder"]
    for f in REQUIRED_MODEL_FILES:
        if not (path / f).is_file():
            problems.append(f"missing {f}")
    if not any(path.glob("*.safetensors")):
        problems.append("no .safetensors weights (a GGUF folder is for Ollama/llama.cpp, not for training)")
    if any(path.glob("*.gguf")):
        problems.append("contains .gguf files: point at the safetensors folder instead")
    if "onedrive" in str(path).lower():
        problems.append("warning: inside OneDrive; move it out (e.g. C:/AI/models) or set it to "
                        "'Always keep on this device' so weights are not uploaded or turned into placeholders")
    return problems


def quickstart(model: str, download: bool = True, repo_root: Path = REPO_ROOT,
               resolver: Callable[[str], str] = resolve_revision,
               downloader: Callable[[str, str], str] = download_revision,
               local_path: str | None = None) -> dict:
    if local_path:
        lp = Path(local_path).expanduser().resolve()
        problems = check_local_model(lp)
        fatal = [p for p in problems if not p.startswith("warning:")]
        if fatal:
            raise ValueError(f"{lp} is not a usable model folder: " + "; ".join(fatal))
        preset, name, revision, path = None, lp.name, "", str(lp)
        template = "rtx5060ti_16gb_7b.toml" if re.search(r"(?i)\b7b\b|-7b", lp.name) else "rtx5060ti_16gb_3b.toml"
    else:
        problems = []
        preset = PRESETS.get(model)
        name = preset["name"] if preset else model
        if not MODEL_NAME.match(name):
            raise ValueError("model must be a preset or a Hugging Face id like owner/name")
        template = (preset or {}).get("template", "rtx5060ti_16gb_3b.toml")
        revision = resolver(name)
        path = downloader(name, revision) if download else None

    slug = re.sub(r"[^a-z0-9]+", "-", name.split("/")[-1].lower()).strip("-")
    text = (repo_root / "configs" / template).read_text(encoding="utf-8")
    text = _set(text, "base_model", "name", f'"{name}"')
    text = _set(text, "base_model", "revision", f'"{revision}"')
    if local_path:
        # The folder is hashed at `bst init` and re-checked every round (immutable base).
        text = re.sub(r'(^\[base_model\]\s*$.*?^revision\s*=.*?$)',
                      lambda m: m.group(1) + f'\nlocal_path = "{Path(path).as_posix()}"', text, count=1,
                      flags=re.MULTILINE | re.DOTALL)
    text = re.sub(r'^workspace = .*$', f'workspace = "../runs/{slug}"', text, count=1, flags=re.MULTILINE)
    text = _set(text, "tasks", "source", '"../examples/tasks.jsonl"')
    text = _set(text, "tasks", "replay", '"../examples/replay.jsonl"')
    text = _set(text, "tasks.regression_suites", "core", '"../examples/regression.jsonl"')
    pin = (f"# Local folder {Path(path).as_posix()} (hashed at init; any change is refused).\n" if local_path
           else f"# Revision pinned to {revision} (the model's commit at generation time).\n")
    header = (f"# Generated by `bst quickstart` for {name}.\n" + pin +
              "# Uses the 24 example tasks: enough to prove the pipeline end to end, not to train a better model.\n"
              "# Swap tasks.source / replay / regression for real task files when you have them.\n\n")
    out = repo_root / "configs" / f"my-{slug}.toml"
    out.write_text(header + text, encoding="utf-8")
    from .config import load_config
    load_config(out)  # must parse
    return {
        "model": name, "revision": revision, "config_path": str(out),
        "downloaded_to": path, "preset": model if preset else None,
        "licence": (preset or {}).get("licence", "check the model card"),
        "warnings": [p for p in problems if p.startswith("warning:")],
        "next_steps": [f"bst -c {out.relative_to(repo_root).as_posix()} {c}" for c in ("init", "selftest", "round")],
    }
