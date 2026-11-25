"""The only LLM node: read code + test output, propose one search/replace edit."""

import os
from functools import lru_cache
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

from medic.state import MedicState

PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "fix.md"

# Latest Claude family by default; override with MEDIC_MODEL for A/B or eval runs.
MODEL = os.getenv("MEDIC_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("MEDIC_EFFORT", "medium")  # Opus 5.5 default; set explicitly
MAX_FILE_CHARS = 20_000  # skip huge files instead of blowing up the prompt


class FixProposal(BaseModel):
    """One search/replace edit, the same shape as Claude Code's Edit tool."""

    file: str = Field(description="Path of the source file to edit, relative to the project root.")
    old_str: str = Field(description="Exact text to replace; must occur exactly once in the file.")
    new_str: str = Field(description="Replacement text.")
    summary: str = Field(description="One sentence: what the bug was and how this edit fixes it.")


@lru_cache(maxsize=1)
def _llm():
    # json_schema = Claude's native structured outputs. The default
    # ("function_calling") relies on forced tool use, which Opus 5.5 rejects.
    # LangGraph node timeouts only work on async nodes, so the time limit lives
    # here, on the HTTP client: 120s per request, SDK retries 429/5xx twice.
    base = ChatAnthropic(
        model=MODEL, effort=EFFORT, max_tokens=16_000, timeout=120, max_retries=2
    )
    return base.with_structured_output(FixProposal, method="json_schema")


def _is_test(path: Path) -> bool:
    return path.name.startswith("test_") or path.name == "conftest.py"


def _render_files(workdir: Path) -> str:
    """Every .py file, tagged so the model knows which ones are read-only."""
    parts = []
    for path in sorted(workdir.rglob("*.py")):
        if path.is_symlink():  # never follow links: they may point outside the project
            continue
        rel = path.relative_to(workdir)
        text = path.read_text(errors="replace")
        if len(text) > MAX_FILE_CHARS:
            text = f"[skipped: {len(text)} chars, too large]"
        role = "test (read-only)" if _is_test(path) else "source"
        parts.append(f'<file path="{rel}" role="{role}">\n{text}\n</file>')
    return "\n\n".join(parts)


def _render_attempts(state: MedicState) -> str:
    if not state.get("attempts"):
        return "None yet: this is the first attempt."
    notes = {
        "kept": "kept (fewer failing tests)",
        "reverted": "REVERTED: it did not reduce the failing tests, the code was restored",
        "rejected": "REJECTED by the guard before running, nothing was changed",
    }
    return "\n".join(
        f"- iteration {a['iteration']}: {a['summary']} -> {notes[a['outcome']]}"
        f" (pytest exit {a['exit_code']})"
        for a in state["attempts"]
    )


def build_messages(state: MedicState) -> list[tuple[str, str]]:
    user = (
        f"<files>\n{_render_files(Path(state['workdir']))}\n</files>\n\n"
        f"<test_output>\n{state['test_output']}\n</test_output>\n\n"
        f"<previous_attempts>\n{_render_attempts(state)}\n</previous_attempts>"
    )
    return [("system", PROMPT_PATH.read_text()), ("user", user)]


def propose_fix(state: MedicState) -> dict:
    """LLM node. Writes the proposal into state; apply_patch (next node) checks and applies it."""
    proposal: FixProposal = _llm().invoke(build_messages(state))
    return {"proposal": proposal.model_dump(), "iteration": state["iteration"] + 1}
