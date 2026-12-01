"""CLI: .venv/bin/python -m medic.run targets/toy_calc [--max-iterations 3]"""

import argparse
import difflib
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from medic import runners  # noqa: E402
from medic.graph import build_app, initial_state, recursion_limit  # noqa: E402


def _diff(original: Path, workdir: Path) -> str:
    """What Medic changed, as a unified diff (this is what a PR would show)."""
    out = []
    for new in sorted(workdir.rglob("*.py")):
        rel = new.relative_to(workdir)
        old = original / rel
        a = old.read_text().splitlines(keepends=True) if old.exists() else []
        b = new.read_text().splitlines(keepends=True)
        out += difflib.unified_diff(a, b, f"a/{rel}", f"b/{rel}")
    return "".join(out) or "(no changes)"


def main() -> None:
    p = argparse.ArgumentParser(description="Medic: self-healing bug-fix agent")
    p.add_argument("target_dir")
    p.add_argument("--max-iterations", type=int, default=3)
    p.add_argument("--github", default="", metavar="OWNER/REPO",
                   help="open a PR there when fixed (needs MEDIC_GITHUB_TOKEN); never merges")
    p.add_argument("--base", default="main", help="branch the PR targets")
    args = p.parse_args()

    app = build_app()
    run_id = uuid.uuid4().hex[:8]
    try:
        final = app.invoke(
            initial_state(args.target_dir, args.max_iterations, run_id, args.github, args.base),
            config={
                "recursion_limit": recursion_limit(args.max_iterations),
                "run_name": "medic",
                "tags": ["medic", "phase2", runners.choose_backend(args.target_dir)],
                "metadata": {"target": Path(args.target_dir).name, "run_id": run_id},
            },
        )
    finally:
        runners.stop_run(run_id)  # finish already did it; this covers Ctrl-C and crashes

    print(f"sandbox: {final['sandbox']}")
    print(f"status: {final['status']}  |  fixes tried: {final['iteration']}"
          f"/{final['max_iterations']}  |  last pytest exit: {final['exit_code']}")
    for a in final["attempts"]:
        print(f"  #{a['iteration']}  {a['outcome']:<8} exit={a['exit_code']:>3}  {a['summary']}")
    if final["error"]:
        print(f"error: {final['error']}")
    if final["pr_url"]:
        print(f"PR opened (review it, Medic never merges): {final['pr_url']}")
    if final["pr_error"]:
        print(f"no PR: {final['pr_error']}")
    if final["workdir"]:
        print(f"\nworkdir: {final['workdir']}\n")
        print(_diff(Path(args.target_dir).resolve(), Path(final["workdir"])))


if __name__ == "__main__":
    main()
