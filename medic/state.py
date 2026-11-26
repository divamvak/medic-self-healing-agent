"""Graph state for Medic: what the agent remembers between loop iterations."""

import operator
from typing import Annotated, Literal, TypedDict


class Attempt(TypedDict):
    """One pass through the loop: what was tried and how the tests reacted."""

    iteration: int
    summary: str  # the LLM's one-line explanation of its fix
    exit_code: int  # pytest exit code after applying that fix (-1 = patch rejected)
    failures: int  # failing tests after that fix
    outcome: Literal["kept", "reverted", "rejected"]  # kept only if failures went down


class MedicState(TypedDict):
    # --- set once at start (input) ---
    target_dir: str  # the original repo; NEVER modified
    max_iterations: int  # budget: stop trying after this many fixes
    run_id: str  # names the workdir and the sandbox; the CLI uses it for cleanup
    github_repo: str  # "owner/repo" to open a PR on when fixed; "" = no PR
    github_base: str  # branch the PR targets (e.g. "main")

    # --- set by checkout ---
    workdir: str  # a throw-away copy of target_dir; all edits happen here
    sandbox: str  # where tests run: "docker:<name>" or "local" (see medic/runners.py)

    # --- overwritten by run_tests on every iteration ---
    exit_code: int  # 0 = all green, 1 = failures, other = something is wrong
    test_output: str  # truncated pytest output = the grounded feedback
    failures: int  # health score of the CURRENT code: failing tests (lower = better)

    # --- written by propose_fix, consumed by apply_patch ---
    proposal: dict  # {file, old_str, new_str, summary}: checked before it touches disk
    patch_error: str  # "" = applied; otherwise why apply_patch refused it
    patched_file: str  # which file the last applied patch touched (for rollback)

    # --- loop bookkeeping ---
    iteration: int  # how many fixes we have tried so far
    attempts: Annotated[list[Attempt], operator.add]  # append-only history

    # --- final result ---
    error: str  # set by the error handler if a node crashed (e.g. API down)
    status: Literal["running", "healthy", "fixed", "gave_up", "error"]
    pr_url: str  # set by open_pr
    pr_error: str  # why no PR was opened (the fix itself still stands)
