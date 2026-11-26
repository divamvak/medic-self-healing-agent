"""Where the patient's tests run: a local subprocess or a Docker sandbox.

The test command executes code an LLM edited, so by default it runs in a
container with no network, no secrets, capped memory/processes and a
READ-ONLY view of the workdir. The host workdir stays the single source of
truth: apply_patch and rollback never run inside the sandbox.

Choose with MEDIC_RUNNER=docker (default) | local. The backend is encoded
in the sandbox id ("docker:<name>", "local"), so stopping never depends on
the environment variable still being the same.
"""

import os
import resource
import subprocess
import sys

TEST_TIMEOUT_S = 60  # a fix that loops forever must not hang the agent
MEMORY_LIMIT_BYTES = 2 * 1024**3  # 2 GB cap for the test process
EXIT_TIMEOUT = 124  # same code the `timeout` command uses
EXIT_KILLED = 137  # 128 + SIGKILL: our in-container timeout or the memory limit

IMAGE = "medic-sandbox:py3.12-pytest9.1.1"  # built from sandbox/Dockerfile
PYTEST_ARGS = ["-q", "--tb=short", "-p", "no:cacheprovider"]
LABEL = "medic.run"  # every Medic container carries it, for cleanup


class SandboxError(RuntimeError):
    """The sandbox could not be created (Docker down, image missing...)."""


def backend() -> str:
    name = os.getenv("MEDIC_RUNNER", "docker")
    if name not in ("docker", "local"):
        raise SandboxError(f"MEDIC_RUNNER must be 'docker' or 'local', got {name!r}")
    return name


def container_name(run_id: str) -> str:
    return f"medic-{run_id}"


# ------------------------------------------------------------------ lifecycle
def start(run_id: str, workdir: str) -> str:
    """Create the sandbox for one Medic run; returns its id."""
    if backend() == "local":
        return "local"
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


def stop_run(run_id: str) -> None:
    """Last-resort cleanup by run id (Ctrl-C, crash before finish)."""
    if backend() == "docker":
        stop(f"docker:{container_name(run_id)}")


# ---------------------------------------------------------------------- run
def run_pytest(sandbox_id: str, workdir: str) -> tuple[int, str]:
    """Run the patient's tests; returns (exit_code, combined output)."""
    if sandbox_id.startswith("docker:"):
        return _docker_pytest(sandbox_id.removeprefix("docker:"))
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
