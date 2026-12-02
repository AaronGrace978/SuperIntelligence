"""Execution sandboxes for untrusted, model-generated code.

Backends:
  * DockerSandbox  -- disposable container: --network none, --read-only root,
    read-only workdir mount, non-root user, all capabilities dropped,
    no-new-privileges, pids/memory/CPU limits, small noexec tmpfs. Optionally
    run under gVisor (``docker_runtime = "runsc"``). This is the minimum for
    automatic promotion. A microVM backend (e.g. Firecracker) can implement the
    same ``Sandbox.run`` interface for stronger isolation.
  * ProcessSandbox -- local development only. rlimits (CPU, address space,
    file size, open files, processes), a fresh network namespace and a drop to
    uid 65534 when started as root. It shares the host kernel and filesystem
    view, so it is NOT a security boundary and is reported as insecure.

Every run gets a fresh workdir created by the caller; nothing persists.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

NOBODY_UID = 65534
NOBODY_GID = 65534


@dataclass(frozen=True)
class Limits:
    wall_s: float = 5.0
    cpu_s: int = 4
    memory_mb: int = 512
    max_procs: int = 32
    max_output_bytes: int = 65536
    max_file_bytes: int = 1 << 20


@dataclass
class ExecResult:
    returncode: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool
    output_truncated: bool
    wall_s: float


def _communicate(proc: subprocess.Popen, stdin: bytes, wall_s: float, cap: int, kill) -> tuple[bytes, bytes, bool, bool]:
    out: list[bytes] = []
    err: list[bytes] = []
    truncated = [False]

    def reader(stream, sink):
        total = 0
        while True:
            try:
                chunk = stream.read1(65536)
            except (OSError, ValueError):
                break
            if not chunk:
                break
            room = cap - total
            if room > 0:
                sink.append(chunk[:room])
            total += len(chunk)
            if total > cap:
                truncated[0] = True
                kill()
                break

    def writer():
        try:
            proc.stdin.write(stdin)
            proc.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass

    threads = [
        threading.Thread(target=reader, args=(proc.stdout, out), daemon=True),
        threading.Thread(target=reader, args=(proc.stderr, err), daemon=True),
        threading.Thread(target=writer, daemon=True),
    ]
    for t in threads:
        t.start()
    timed_out = False
    try:
        proc.wait(timeout=wall_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
    for t in threads:
        t.join(timeout=5)
    return b"".join(out), b"".join(err), timed_out, truncated[0]


class Sandbox:
    name = "abstract"
    python = "python3"

    def run(self, workdir: Path, argv: list[str], stdin: bytes, limits: Limits) -> ExecResult:
        raise NotImplementedError

    def declared_properties(self) -> dict:
        raise NotImplementedError

    def prepare_workdir(self, workdir: Path) -> None:
        """Make the case directory readable but not writable by the sandbox user."""
        for p in workdir.rglob("*"):
            os.chmod(p, 0o555 if p.is_dir() else 0o444)
        os.chmod(workdir, 0o555)

    def describe(self) -> dict:
        return {"name": self.name, **self.declared_properties()}


# Executed by the trusted wrapper process before exec'ing the sandboxed command.
_WRAPPER_SRC = r"""
import json, os, resource, sys
cfg = json.loads(sys.argv[1])
argv = sys.argv[3:]
def lim(r, v):
    try:
        resource.setrlimit(r, (v, v))
    except (ValueError, OSError):
        pass
lim(resource.RLIMIT_CPU, cfg["cpu_s"])
lim(resource.RLIMIT_AS, cfg["memory_mb"] * 1024 * 1024)
lim(resource.RLIMIT_FSIZE, cfg["max_file_bytes"])
lim(resource.RLIMIT_CORE, 0)
lim(resource.RLIMIT_NOFILE, 64)
if cfg["isolate_net"] and hasattr(os, "unshare"):
    try:
        os.unshare(os.CLONE_NEWNET)
    except OSError:
        if cfg["strict"]:
            sys.exit(97)
if os.geteuid() == 0 and cfg["drop_to"]:
    os.setgroups([])
    os.setgid(cfg["drop_to"][1])
    os.setuid(cfg["drop_to"][0])
lim(resource.RLIMIT_NPROC, cfg["max_procs"])
os.execvp(argv[0], argv)
"""


class ProcessSandbox(Sandbox):
    """Development-only sandbox. Not a security boundary."""

    name = "process"

    def __init__(self, python: str = "", strict_network: bool = False):
        self.python = python or ("/usr/bin/python3" if os.path.exists("/usr/bin/python3") else sys.executable)
        self.strict_network = strict_network
        self._is_root = os.geteuid() == 0

    def declared_properties(self) -> dict:
        return {
            "secure": False,
            "network_isolated": self._is_root and hasattr(os, "unshare"),
            "nonroot": self._is_root,  # only when we can drop privileges
            "readonly_workdir": True,
            "note": "shares host kernel and filesystem view; development only",
        }

    def run(self, workdir: Path, argv: list[str], stdin: bytes, limits: Limits) -> ExecResult:
        cfg = {
            "cpu_s": int(limits.cpu_s),
            "memory_mb": int(limits.memory_mb),
            "max_file_bytes": int(limits.max_file_bytes),
            "max_procs": int(limits.max_procs),
            "isolate_net": True,
            "strict": self.strict_network,
            "drop_to": [NOBODY_UID, NOBODY_GID] if self._is_root else None,
        }
        full = [self.python, "-I", "-S", "-c", _WRAPPER_SRC, json.dumps(cfg), "--", *argv]
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": str(workdir),
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"}
        start = time.monotonic()
        proc = subprocess.Popen(full, cwd=workdir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, start_new_session=True, close_fds=True)

        def kill():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

        out, err, timed_out, trunc = _communicate(proc, stdin, limits.wall_s, limits.max_output_bytes, kill)
        kill()  # reap any stragglers left in the process group
        return ExecResult(proc.returncode, out, err, timed_out, trunc, time.monotonic() - start)


class DockerSandbox(Sandbox):
    name = "docker"
    python = "python3"

    def __init__(self, image: str = "python:3.12-slim", runtime: str = "", startup_grace_s: float = 3.0,
                 docker_bin: str = "docker"):
        self.image = image
        self.runtime = runtime
        self.startup_grace_s = startup_grace_s
        self.docker_bin = docker_bin

    def declared_properties(self) -> dict:
        return {"secure": True, "network_isolated": True, "nonroot": True, "readonly_workdir": True,
                "image": self.image, "runtime": self.runtime or "runc"}

    def run(self, workdir: Path, argv: list[str], stdin: bytes, limits: Limits) -> ExecResult:
        name = f"bst-{uuid.uuid4().hex[:16]}"
        cmd = [
            self.docker_bin, "run", "--rm", "-i", "--name", name,
            "--network", "none",
            "--read-only",
            "--user", f"{NOBODY_UID}:{NOBODY_GID}",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(limits.max_procs),
            "--memory", f"{limits.memory_mb}m",
            "--memory-swap", f"{limits.memory_mb}m",
            "--cpus", "1",
            "--ulimit", f"cpu={limits.cpu_s}:{limits.cpu_s}",
            "--ulimit", "core=0:0",
            "--ulimit", f"fsize={limits.max_file_bytes}:{limits.max_file_bytes}",
            "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,size=16m",
            "-v", f"{workdir.resolve()}:/work:ro",
            "-w", "/work",
            "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "PYTHONHASHSEED=0",
        ]
        if self.runtime:
            cmd += ["--runtime", self.runtime]
        cmd += [self.image, *argv]
        start = time.monotonic()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        def kill():
            # Bounded: a wedged daemon must not hang the verifier. The case is still
            # recorded as a timeout/failure even if the container outlives the kill.
            for args in (["kill", name], ["rm", "-f", name]):
                try:
                    subprocess.run([self.docker_bin, *args], capture_output=True, timeout=15)
                except subprocess.TimeoutExpired:
                    pass
            try:
                proc.kill()
            except ProcessLookupError:
                pass

        out, err, timed_out, trunc = _communicate(proc, stdin, limits.wall_s + self.startup_grace_s,
                                                  limits.max_output_bytes, kill)
        return ExecResult(proc.returncode, out, err, timed_out, trunc, time.monotonic() - start)


def build_sandbox(vcfg: dict) -> Sandbox:
    backend = vcfg.get("backend", "process")
    if backend == "docker":
        if not shutil.which("docker"):
            raise RuntimeError("verifier.backend = 'docker' but docker is not on PATH")
        return DockerSandbox(vcfg.get("docker_image", "python:3.12-slim"), vcfg.get("docker_runtime", ""),
                             float(vcfg.get("docker_startup_grace_s", 3.0)))
    if backend == "process":
        if os.name == "nt":
            raise RuntimeError("verifier.backend = 'process' is Linux/macOS only; use 'docker' on Windows "
                               "(Docker Desktop), e.g. configs/dryrun_docker.toml")
        return ProcessSandbox(vcfg.get("python", ""))
    raise ValueError(f"unknown verifier backend {backend!r}")


def limits_from_config(vcfg: dict) -> Limits:
    fields = asdict(Limits())
    return Limits(**{k: type(v)(vcfg[k]) for k, v in fields.items() if k in vcfg})
