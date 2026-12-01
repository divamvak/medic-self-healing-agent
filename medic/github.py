"""Open a pull request with Medic's fix. Never merges: there is no merge code at all.

Uses only the GitHub REST API (the workdir has no .git on purpose), with a
fine-grained token limited to one repo: Contents RW + Pull requests RW.
The token comes from MEDIC_GITHUB_TOKEN and never reaches the sandbox.
"""

import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from medic.state import MedicState

API = "https://api.github.com"
BRANCH_PREFIX = "medic/fix-"
_REPO = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_BRANCH = re.compile(r"^[A-Za-z0-9._/-]+$")
MAX_SUMMARY_CHARS = 300


class GitHubError(RuntimeError):
    """A GitHub call failed or a safety check refused to write."""


# ------------------------------------------------------------------ transport
def _request(method: str, path: str, token: str, body: dict | None = None) -> dict:
    """One API call. Kept tiny so tests can replace it."""
    req = urllib.request.Request(
        API + path, method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {token}",
                 "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28",
                 "User-Agent": "medic-self-healing-agent"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        # The message only, never the request headers (they hold the token).
        detail = e.read().decode(errors="replace")[:200]
        raise GitHubError(f"{method} {path} -> {e.code}: {detail}") from None


# ------------------------------------------------------------------ helpers
def _safe_segments(*values: str) -> bool:
    """No '.'/'..' segments and no empty ones: these values go into API URLs, and
    'a/../..' would point the request at another endpoint (path traversal)."""
    return all(seg not in ("", ".", "..") for v in values for seg in v.split("/"))


def changed_files(target_dir: str, workdir: str) -> list[str]:
    """Source files Medic changed (relative paths). Only existing files can change."""
    target, work = Path(target_dir).resolve(), Path(workdir)
    out = []
    for new in sorted(work.rglob("*.py")):
        if new.is_symlink():
            continue
        rel = new.relative_to(work)
        old = target / rel
        if old.is_file() and old.read_bytes() != new.read_bytes():
            out.append(rel.as_posix())
    return out


def neutralize(text: str) -> str:
    """LLM text is untrusted: inside a fenced block GitHub renders no @mentions,
    no #issue links and no 'closes #N' keywords. Backticks are removed so it
    cannot close the fence."""
    clean = text.replace("`", "'").strip()[:MAX_SUMMARY_CHARS]
    return f"```text\n{clean}\n```"


def pr_body(state: MedicState, files: list[str]) -> str:
    kept = [a for a in state["attempts"] if a["outcome"] == "kept"]
    lines = [
        "Medic made the failing tests pass. **Review before merging: Medic never merges.**",
        "",
        f"- Fixes tried: {state['iteration']}/{state['max_iterations']}",
        f"- Files changed: {', '.join(f'`{f}`' for f in files)}",
        f"- Tests now: exit code {state['exit_code']} (all green)",
        "",
        "**What the model said it changed** (model text, shown as-is):",
        "",
    ]
    for a in kept:
        lines += [f"Attempt {a['iteration']}:", neutralize(a["summary"]), ""]
    lines += ["<sub>Opened by Medic, a self-healing bug-fix agent. Tests ran in an isolated sandbox.</sub>"]
    return "\n".join(lines)


# ------------------------------------------------------------------ the node
def open_pr(state: MedicState) -> dict:
    """Branch from base, upload the fixed files, open a PR. Refuses on any doubt."""
    repo, base = state["github_repo"], state["github_base"]
    if not _REPO.match(repo) or not _BRANCH.match(base) or not _safe_segments(repo, base):
        raise GitHubError(f"bad repo or base branch: {repo!r} {base!r}")
    token = os.getenv("MEDIC_GITHUB_TOKEN", "")
    if not token:
        raise GitHubError("MEDIC_GITHUB_TOKEN is not set")

    files = changed_files(state["target_dir"], state["workdir"])
    if not files:
        raise GitHubError("status is fixed but no source file changed")

    r = f"/repos/{repo}"
    base_sha = _request("GET", f"{r}/git/ref/heads/{urllib.parse.quote(base)}", token)["object"]["sha"]

    # Optimistic concurrency: the fix was made on our LOCAL copy. If GitHub's base
    # has a different version of a file, writing ours would silently undo someone's work.
    blobs = {}
    for rel in files:
        remote = _request("GET", f"{r}/contents/{urllib.parse.quote(rel)}?ref={urllib.parse.quote(base)}", token)
        local = (Path(state["target_dir"]).resolve() / rel).read_bytes()
        if base64.b64decode(remote["content"]) != local:
            raise GitHubError(f"{rel} on {base} differs from the local target: pull first, then rerun")
        blobs[rel] = remote["sha"]

    branch = f"{BRANCH_PREFIX}{state['run_id']}"
    _request("POST", f"{r}/git/refs", token, {"ref": f"refs/heads/{branch}", "sha": base_sha})
    for rel in files:
        content = (Path(state["workdir"]) / rel).read_bytes()
        _request("PUT", f"{r}/contents/{urllib.parse.quote(rel)}", token, {
            "message": f"medic: fix failing tests in {rel}",
            "content": base64.b64encode(content).decode(),
            "sha": blobs[rel], "branch": branch,
        })
    pr = _request("POST", f"{r}/pulls", token, {
        "title": f"Medic: fix failing tests ({', '.join(files)})",
        "head": branch, "base": base, "body": pr_body(state, files),
    })
    return {"pr_url": pr["html_url"]}
