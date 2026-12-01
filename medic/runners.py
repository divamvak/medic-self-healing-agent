"""Where the patient's tests run: a local subprocess, a Docker sandbox or an E2B microVM.

The test command executes code an LLM edited, so by default it runs in a
container with no network, no secrets, capped memory/processes and a
READ-ONLY view of the workdir. The host workdir stays the single source of
truth: apply_patch and rollback never run inside the sandbox.

Trust-based routing (MEDIC_RUNNER=auto, the default): a target listed in
MEDIC_TRUSTED_TARGETS (our own repos) runs in Docker; ANY other target runs in
E2B. If E2B is unavailable the run fails (fail-closed) and never falls back to
Docker, whose container shares the host kernel. The list comes only from the
operator's environment, never from the LLM or from a file inside the target.
MEDIC_RUNNER=docker | e2b | local forces one backend (operator's explicit choice).

The backend is encoded in the sandbox id ("docker:<name>", "e2b:<id>", "local"),
so stopping never depends on the environment variable still being the same.
"""

import os
import resource
import subprocess
import sys
from pathlib import Path

TEST_TIMEOUT_S = 60  # a fix that loops forever must not hang the agent
MEMORY_LIMIT_BYTES = 2 * 1024**3  # 2 GB cap for the test process
EXIT_TIMEOUT = 124  # same code the `timeout` command uses
EXIT_KILLED = 137  # 128 + SIGKILL: our in-container timeout or the memory limit

IMAGE = "medic-sandbox:py3.12-pytest9.1.1"  # built from sandbox/Dockerfile
PYTEST_ARGS = ["-q", "--tb=short", "-p", "no:cacheprovider"]
LABEL = "medic.run"  # every Medic container carries it, for cleanup

# E2B twin of IMAGE, built by sandbox/e2b_template.py. Always by explicit tag (like a digest).
E2B_TEMPLATE = "medic-sandbox:py3.12-pytest9.1.1"
E2B_LIFETIME_S = 15 * 60  # E2B kills the VM itself after this, even if we crash before stop()
E2B_WORKDIR = "/home/user/work"
MAX_UPLOAD_BYTES = 20 * 1024**2  # a patient bigger than this is not a "small repo" -> refuse
BACKENDS = ("auto", "docker", "e2b", "local")


class SandboxError(RuntimeError):
    """The sandbox could not be created (Docker down, image missing...)."""


def backend() -> str:
    """The configured mode (may be 'auto'); see choose_backend for the real one."""
    name = os.getenv("MEDIC_RUNNER", "auto")
    if name not in BACKENDS:
        raise SandboxError(f"MEDIC_RUNNER must be one of {BACKENDS}, got {name!r}")
    return name


def trusted_targets() -> set[Path]:
    """Resolved paths from MEDIC_TRUSTED_TARGETS (os.pathsep-separated). Empty = trust nothing."""
    raw = os.getenv("MEDIC_TRUSTED_TARGETS", "")
    return {Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p.strip()}


def choose_backend(target_dir: str) -> str:
    """'docker' for an allow-listed target, 'e2b' for everything else (fail closed).
    Decided ONCE per run, before any of the target's code (conftest, tests) executes."""
    mode = backend()
    if mode != "auto":
        return mode
    return "docker" if Path(target_dir).resolve() in trusted_targets() else "e2b"


def container_name(run_id: str) -> str:
    return f"medic-{run_id}"


# ------------------------------------------------------------------ lifecycle
def start(run_id: str, workdir: str, target_dir: str | None = None) -> str:
    """Create the sandbox for one Medic run; returns its id."""
    chosen = choose_backend(target_dir or workdir)
    if chosen == "local":
        return "local"
    if chosen == "e2b":
        return _e2b_start(run_id)
    name = container_name(run_id)
    cmd = [
        "docker", "run", "--detach", "--name", name, "--label", f"{LABEL}={run_id}",
        "--network", "none",                       # LLM-written code cannot phone home
        "--memory", "2g", "--memory-swap", "2g",   # no swap on top of the cap
        "--pids-limit", "128", "--cpus", "1",      # fork bombs / CPU hogs stay small
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--read-only", "--tmpfs", "/tmp:rw,size=64m",
        # Host uid: can read the workdir without chmod; the mount is read-only,
        # so the same uid still cannot write back to the host.
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--mount", f"type=bind,src={workdir},dst=/work,readonly",
        "--workdir", "/work",
        IMAGE,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        hint = f" (build it: docker build -t {IMAGE} sandbox/)" if "Unable to find image" in proc.stderr \
            or "pull access denied" in proc.stderr else ""
        raise SandboxError(f"docker run failed{hint}: {proc.stderr.strip()[:300]}")
    return f"docker:{name}"


def stop(sandbox_id: str) -> None:
    """Remove the sandbox. Safe to call twice or on a sandbox that never started."""
    if sandbox_id.startswith("docker:"):
        subprocess.run(["docker", "rm", "--force", sandbox_id.removeprefix("docker:")],
                       capture_output=True, timeout=30)
    elif sandbox_id.startswith("e2b:"):
        _e2b_kill(sandbox_id.removeprefix("e2b:"))


def stop_run(run_id: str) -> None:
    """Last-resort cleanup by run id (Ctrl-C, crash before finish), called in the SAME process
    (run.py's finally). Tries every backend that could have been chosen ('auto' decides per target).
    If the process itself dies (kill -9, power loss) nothing runs at all: E2B_LIFETIME_S is the backstop."""
    mode = backend()
    if mode in ("docker", "auto"):
        try:
            stop(f"docker:{container_name(run_id)}")
        except (OSError, subprocess.SubprocessError):
            pass  # Docker not installed / not running: nothing to clean there
    # VMs this process opened: killed directly. No list lookup: E2B's list is eventually
    # consistent and can miss a VM created a moment ago.
    for sid, rid in list(_E2B_RUN.items()):
        if rid == run_id:
            _e2b_kill(sid)


# ---------------------------------------------------------------------- run
def run_pytest(sandbox_id: str, workdir: str) -> tuple[int, str]:
    """Run the patient's tests; returns (exit_code, combined output)."""
    if sandbox_id.startswith("docker:"):
        return _docker_pytest(sandbox_id.removeprefix("docker:"))
    if sandbox_id.startswith("e2b:"):
        return _e2b_pytest(sandbox_id.removeprefix("e2b:"), workdir)
    return _local_pytest(workdir)


def _docker_pytest(name: str) -> tuple[int, str]:
    # Fixed command, no interpolation of anything the LLM wrote. /tmp is wiped
    # first so one attempt's leftovers cannot influence the next (persistent sandbox).
    script = (f"find /tmp -mindepth 1 -delete 2>/dev/null; "
              f"exec timeout -s KILL {TEST_TIMEOUT_S} python -m pytest {' '.join(PYTEST_ARGS)}")
    try:
        proc = subprocess.run(["docker", "exec", name, "sh", "-c", script],
                              capture_output=True, text=True, timeout=TEST_TIMEOUT_S + 15)
    except subprocess.TimeoutExpired:
        return EXIT_TIMEOUT, f"pytest timed out after {TEST_TIMEOUT_S}s (docker exec hung)"
    if proc.returncode == EXIT_KILLED:
        return EXIT_TIMEOUT, (f"pytest was killed: over {TEST_TIMEOUT_S}s or over the 2 GB memory limit\n"
                              + proc.stdout[-2000:])
    return proc.returncode, proc.stdout + proc.stderr


def _limit_memory() -> None:
    """Runs in the child process just before pytest starts."""
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))


# Harmless stderr noise from `import readline` on this machine (no terminfo).
_STDERR_NOISE = ("Cannot read termcap database;", "using dumb terminal settings.")


def _clean_stderr(stderr: str) -> str:
    return "\n".join(l for l in stderr.splitlines() if l.strip() not in _STDERR_NOISE)


def _local_pytest(workdir: str) -> tuple[int, str]:
    """Phase 1 runner: no isolation beyond limits. For unit tests and debugging."""
    # Minimal environment: the code under test must NOT see our API keys.
    safe_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run([sys.executable, "-m", "pytest", *PYTEST_ARGS], cwd=workdir,
                              env=safe_env, capture_output=True, text=True,
                              timeout=TEST_TIMEOUT_S, preexec_fn=_limit_memory)
        return proc.returncode, proc.stdout + _clean_stderr(proc.stderr)
    except subprocess.TimeoutExpired:
        return EXIT_TIMEOUT, f"pytest timed out after {TEST_TIMEOUT_S}s"


# ---------------------------------------------------------------------- E2B
# One Firecracker microVM per run: own kernel, no network, no secrets. Unlike Docker
# there is no bind mount, so the host workdir is UPLOADED before every test pass
# (old copy deleted first): the VM never holds a state the host does not have.
_E2B_OPEN: dict = {}  # sandbox id -> Sandbox object of this process (avoids reconnecting)
_E2B_RUN: dict = {}   # sandbox id -> run id, for stop_run without a (lagging) list call


def _e2b_start(run_id: str) -> str:
    if not os.getenv("E2B_API_KEY"):
        raise SandboxError("E2B_API_KEY is not set (untrusted targets run only in E2B; no Docker fallback)")
    try:
        from e2b import Sandbox
        sb = Sandbox.create(
            E2B_TEMPLATE,
            timeout=E2B_LIFETIME_S,
            allow_internet_access=False,          # LLM-written code cannot phone home
            metadata={LABEL: run_id},             # shows the run id in the E2B dashboard
            envs={},                              # nothing from our environment goes in
        )
    except Exception as e:  # noqa: BLE001 — any failure = no sandbox = fail closed
        raise SandboxError(f"E2B sandbox could not be created: {type(e).__name__}: {str(e)[:200]}") from None
    _E2B_OPEN[sb.sandbox_id] = sb
    _E2B_RUN[sb.sandbox_id] = run_id
    return f"e2b:{sb.sandbox_id}"


def _e2b_get(sid: str):
    sb = _E2B_OPEN.get(sid)
    if sb is None:
        from e2b import Sandbox
        sb = _E2B_OPEN[sid] = Sandbox.connect(sid)
    return sb


def _e2b_kill(sid: str) -> None:
    _E2B_RUN.pop(sid, None)
    sb = _E2B_OPEN.pop(sid, None)
    try:
        if sb is not None:
            sb.kill()
        else:
            from e2b import Sandbox
            Sandbox.kill(sid)
    except Exception:  # noqa: BLE001 — already gone / network: E2B_LIFETIME_S is the backstop
        pass


def _upload_entries(workdir: str) -> list[dict]:
    """Regular files of the workdir, relative paths. Symlinks are skipped (never followed)."""
    root = Path(workdir)
    entries, total = [], 0
    for p in sorted(root.rglob("*")):
        if p.is_symlink() or not p.is_file() or "__pycache__" in p.parts:
            continue
        data = p.read_bytes()
        total += len(data)
        if total > MAX_UPLOAD_BYTES:
            raise SandboxError(f"workdir is larger than {MAX_UPLOAD_BYTES // 1024**2} MB; refusing to upload")
        entries.append({"path": f"{E2B_WORKDIR}/{p.relative_to(root).as_posix()}", "data": data})
    return entries


def _e2b_pytest(sid: str, workdir: str) -> tuple[int, str]:
    from e2b import CommandExitException, TimeoutException
    sb = _e2b_get(sid)
    # Fresh copy every pass: delete the old tree and /tmp, then upload the host's current files.
    sb.commands.run(f"rm -rf {E2B_WORKDIR} && find /tmp -mindepth 1 -delete 2>/dev/null; "
                    f"mkdir -p {E2B_WORKDIR}", timeout=30)
    entries = _upload_entries(workdir)
    if entries:
        sb.files.write_files(entries)
    # Fixed command, no interpolation of anything the LLM wrote.
    script = f"cd {E2B_WORKDIR} && exec timeout -s KILL {TEST_TIMEOUT_S} python -m pytest {' '.join(PYTEST_ARGS)}"
    try:
        r = sb.commands.run(script, timeout=TEST_TIMEOUT_S + 15)
    except CommandExitException as e:            # non-zero exit = normal for failing tests
        r = e
    except TimeoutException:
        return EXIT_TIMEOUT, f"pytest timed out after {TEST_TIMEOUT_S}s (E2B command hung)"
    # A process ended by a signal comes back as exit -1 + error "signal: killed" (Go's os/exec
    # semantics in E2B's envd), not as the shell's 137. Both mean: our timeout or out of memory.
    killed = r.exit_code == EXIT_KILLED or (r.exit_code == -1 and "killed" in (getattr(r, "error", "") or ""))
    if killed:
        return EXIT_TIMEOUT, (f"pytest was killed: over {TEST_TIMEOUT_S}s or out of the VM's memory\n"
                              + r.stdout[-2000:])
    return r.exit_code, r.stdout + r.stderr
