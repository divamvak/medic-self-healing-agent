"""Deterministic nodes (no LLM): copy the patient, run its tests.

Rule: anything mechanical lives here, in plain Python, so it behaves
the same way every time and costs nothing.
"""

import os
import re
import resource
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

from medic.state import MedicState

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = PROJECT_ROOT / "workspace"

TEST_TIMEOUT_S = 60  # a fix that loops forever must not hang the agent
MEMORY_LIMIT_BYTES = 2 * 1024**3  # 2 GB cap for the test process
MAX_OUTPUT_CHARS = 4000  # cost + prompt-injection surface
EXIT_TIMEOUT = 124  # same code the `timeout` command uses

# Never copied into the workspace: secrets, envs, caches, git internals.
COPY_IGNORE = shutil.ignore_patterns(
    ".env", ".env.*", ".venv", ".git", "__pycache__", ".pytest_cache", "*.pyc"
)


def checkout(state: MedicState) -> dict:
    """Copy target_dir into a fresh workspace folder. The original is never touched."""
    target = Path(state["target_dir"]).resolve()
    if not target.is_dir():
        raise ValueError(f"target_dir is not a directory: {target}")

    workdir = WORKSPACE / f"run-{uuid.uuid4().hex[:8]}"
    # symlinks=True copies links AS links, so a link to e.g. ~/.ssh/id_rsa never
    # turns into a real file (with the secret inside) in the workspace.
    shutil.copytree(target, workdir, ignore=COPY_IGNORE, symlinks=True)
    return {"workdir": str(workdir), "iteration": 0, "status": "running"}


def _limit_memory() -> None:
    """Runs in the child process just before pytest starts."""
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))


def _truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    """Keep the start (first failure) and the end (summary line)."""
    if len(text) <= limit:
        return text
    head, tail = text[: limit - 1000], text[-1000:]
    return f"{head}\n\n... [{len(text) - limit} chars truncated] ...\n\n{tail}"


# Harmless stderr noise from `import readline` on this machine (no terminfo).
# Dropped so it doesn't waste tokens or confuse the LLM.
_STDERR_NOISE = ("Cannot read termcap database;", "using dumb terminal settings.")


def _clean_stderr(stderr: str) -> str:
    return "\n".join(l for l in stderr.splitlines() if l.strip() not in _STDERR_NOISE)


WORST = 10**9  # "failing tests" score for runs we cannot count (syntax error, timeout)
_SUMMARY_LINE = re.compile(r"\d+ (passed|failed|errors?|skipped)")


def count_failures(exit_code: int, output: str) -> int:
    """Health score of the patient: how many tests fail (lower is better)."""
    if exit_code == 0:
        return 0
    if exit_code != 1:  # collection error, timeout, crash: worse than any count
        return WORST
    summary = [l for l in output.splitlines() if _SUMMARY_LINE.search(l)]
    if not summary:
        return WORST
    return sum(int(n) for n, _ in re.findall(r"(\d+) (failed|errors?)\b", summary[-1]))


def _pytest(workdir: str) -> tuple[int, str]:
    # Minimal environment: the code under test may be LLM-written, so it
    # must NOT see our API keys (they live in os.environ via .env).
    safe_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    cmd = [sys.executable, "-m", "pytest", "-q", "--tb=short", "-p", "no:cacheprovider"]
    try:
        proc = subprocess.run(
            cmd,
            cwd=workdir,
            env=safe_env,
            capture_output=True,
            text=True,
            timeout=TEST_TIMEOUT_S,
            preexec_fn=_limit_memory,
        )
        return proc.returncode, proc.stdout + _clean_stderr(proc.stderr)
    except subprocess.TimeoutExpired:
        return EXIT_TIMEOUT, f"pytest timed out after {TEST_TIMEOUT_S}s"


def run_tests(state: MedicState) -> dict:
    """Run pytest; after a fix, keep it only if it lowered the failing-test count."""
    exit_code, output = _pytest(state["workdir"])
    failures = count_failures(exit_code, output)
    measured = {"exit_code": exit_code, "test_output": _truncate(output), "failures": failures}

    if state.get("iteration", 0) == 0:  # first run: just measure the baseline
        return measured

    before = state["failures"]
    attempt = {
        "iteration": state["iteration"],
        "summary": state["proposal"]["summary"],
        "exit_code": exit_code,
        "failures": failures,
    }
    if failures < before:  # progress: keep the fix, the new numbers become the baseline
        return measured | {"attempts": [attempt | {"outcome": "kept"}]}

    # No progress (same or worse): undo the edit. exit_code / test_output /
    # failures stay as they were, because they describe the restored code.
    _restore(state["workdir"], state["patched_file"])
    return {"attempts": [attempt | {"outcome": "reverted"}]}


# ---------------------------------------------------------------- apply_patch
PATCH_REJECTED = -1  # exit_code recorded in attempts when the guard refuses a patch


class PatchRejected(Exception):
    """The proposal broke a rule; the reason is shown to the LLM next round."""


def _is_test_path(rel: Path) -> bool:
    return (
        rel.name.startswith("test_")
        or rel.name.endswith("_test.py")
        or rel.name == "conftest.py"
        or "tests" in rel.parts
    )


def _resolve_inside(workdir: Path, file: str) -> Path:
    """Turn the LLM's path into a real file inside workdir, or refuse."""
    root = workdir.resolve()
    target = (root / file).resolve()  # resolve() also follows symlinks
    if not target.is_relative_to(root):
        raise PatchRejected(f"path escapes the project: {file!r}")
    rel = target.relative_to(root)
    if _is_test_path(rel):
        raise PatchRejected(f"test files are read-only: {rel}")
    if target.suffix != ".py":
        raise PatchRejected(f"only .py source files may be edited: {rel}")
    if not target.is_file():
        raise PatchRejected(f"file does not exist: {rel}")
    return target


def _backup_path(workdir: str, rel: str) -> Path:
    """Backups live NEXT TO the workdir, not inside it: pytest and the LLM never see them."""
    wd = Path(workdir)
    return wd.parent / f"{wd.name}.backup" / rel


def _restore(workdir: str, rel: str) -> None:
    shutil.copy2(_backup_path(workdir, rel), Path(workdir) / rel)


def _check_and_apply(workdir: Path, proposal: dict) -> str:
    """Validate, back up the original, write. Returns the edited file's relative path."""
    target = _resolve_inside(workdir, proposal["file"])
    old, new = proposal["old_str"], proposal["new_str"]
    if not old:
        raise PatchRejected("old_str is empty")
    if old == new:
        raise PatchRejected("old_str and new_str are identical (no-op)")
    text = target.read_text()
    count = text.count(old)
    if count != 1:
        raise PatchRejected(f"old_str must occur exactly once, found {count} times")

    rel = str(target.relative_to(workdir.resolve()))
    backup = _backup_path(str(workdir), rel)
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, backup)  # one level of undo is all rollback needs
    target.write_text(text.replace(old, new, 1))
    return rel


def apply_patch(state: MedicState) -> dict:
    """Guard between the LLM and the disk: check every rule, only then write."""
    proposal = state["proposal"]
    try:
        rel = _check_and_apply(Path(state["workdir"]), proposal)
    except PatchRejected as e:
        reason = str(e)
        return {
            "patch_error": reason,
            "attempts": [{
                "iteration": state["iteration"],
                "summary": f"{proposal['summary']} [{reason}]",
                "exit_code": PATCH_REJECTED,
                "failures": state.get("failures", WORST),
                "outcome": "rejected",
            }],
        }
    return {"patch_error": "", "patched_file": rel}
