"""The Medic loop: checkout -> run_tests -> (propose_fix -> apply_patch -> run_tests)* -> finish.

Every routing decision below is plain Python on numbers. The LLM never decides
when we are done.
"""

from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from medic import runners
from medic.fix import propose_fix
from medic.github import open_pr
from medic.plumbing import apply_patch, checkout, run_tests
from medic.state import MedicState

# pytest exit codes that no source edit can fix: internal error, usage error, no tests.
UNFIXABLE_EXIT_CODES = {3, 4, 5}


def _budget_left(state: MedicState) -> bool:
    return state["iteration"] < state["max_iterations"]


def route_after_tests(state: MedicState) -> str:
    if state["exit_code"] == 0:
        return "finish"  # green: done
    if state["exit_code"] in UNFIXABLE_EXIT_CODES:
        return "finish"  # nothing an edit can do
    if not _budget_left(state):
        return "finish"  # out of budget: give up
    return "propose_fix"  # 1 (failures), 2 (collection error), 124 (timeout): try a fix


def route_after_patch(state: MedicState) -> str:
    if not state["patch_error"]:
        return "run_tests"  # applied: check it against the real tests
    if _budget_left(state):
        return "propose_fix"  # rejected: tell the LLM why, try again
    return "finish"


def finish(state: MedicState) -> dict:
    """Remove the sandbox, then turn the final numbers into one status word."""
    runners.stop(state.get("sandbox", ""))
    if state.get("error"):
        status = "error"
    elif state["exit_code"] == 0:
        status = "fixed" if state["iteration"] > 0 else "healthy"
    elif state["exit_code"] in UNFIXABLE_EXIT_CODES:
        status = "error"
    else:
        status = "gave_up"
    return {"status": status}


def on_llm_error(state: MedicState, error: NodeError) -> Command:
    """propose_fix crashed (API down, bad key, refusal...): stop cleanly, keep the reason."""
    return Command(
        update={"error": f"{error.node}: {type(error.error).__name__}: {error.error}"},
        goto="finish",
    )


def on_sandbox_error(state: MedicState, error: NodeError) -> Command:
    """checkout could not create the sandbox (E2B down, no key, Docker image missing...).
    Fail closed: no test of the target ran anywhere; stop with the reason."""
    return Command(update={"error": f"sandbox: {type(error.error).__name__}: {error.error}",
                           "sandbox": "", "iteration": 0}, goto="finish")


def route_after_finish(state: MedicState) -> str:
    """A PR only for a real fix, and only when a repo was given."""
    return "open_pr" if state["status"] == "fixed" and state.get("github_repo") else END


def on_pr_error(state: MedicState, error: NodeError) -> Command:
    """No PR (bad token, stale target...): keep the fix and the reason, do not crash."""
    return Command(update={"pr_error": f"{type(error.error).__name__}: {error.error}"}, goto=END)


def build_app():
    g = StateGraph(MedicState)
    g.add_node("checkout", checkout, error_handler=on_sandbox_error)
    g.add_node("run_tests", run_tests)
    g.add_node("propose_fix", propose_fix, error_handler=on_llm_error)
    g.add_node("apply_patch", apply_patch)
    g.add_node("finish", finish)
    g.add_node("open_pr", open_pr, error_handler=on_pr_error)

    g.add_edge(START, "checkout")
    g.add_edge("checkout", "run_tests")
    g.add_conditional_edges("run_tests", route_after_tests, ["propose_fix", "finish"])
    g.add_edge("propose_fix", "apply_patch")
    g.add_conditional_edges("apply_patch", route_after_patch, ["run_tests", "propose_fix", "finish"])
    g.add_conditional_edges("finish", route_after_finish, ["open_pr", END])
    g.add_edge("open_pr", END)
    return g.compile()


def initial_state(target_dir: str, max_iterations: int = 3, run_id: str = "",
                  github_repo: str = "", github_base: str = "main") -> MedicState:
    return {
        "target_dir": target_dir,
        "max_iterations": max_iterations,
        "run_id": run_id,
        "github_repo": github_repo,
        "github_base": github_base,
        "workdir": "",
        "sandbox": "",
        "exit_code": -1,
        "test_output": "",
        "failures": -1,
        "proposal": {},
        "patch_error": "",
        "patched_file": "",
        "iteration": 0,
        "attempts": [],
        "error": "",
        "status": "running",
        "pr_url": "",
        "pr_error": "",
    }


def recursion_limit(max_iterations: int) -> int:
    """Super-steps the loop can need: checkout + first test + 3 per fix + finish + open_pr, plus slack."""
    return 4 + 3 * max_iterations + 5
