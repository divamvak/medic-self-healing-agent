"""Routing tests with a fake LLM: free, deterministic, no network."""

import shutil
from pathlib import Path

import pytest

import medic.graph as graph
from medic.plumbing import WORST, count_failures

TOY = Path(__file__).resolve().parent.parent / "targets" / "toy_calc"
GOOD = {"file": "calc.py", "old_str": "len(values) - window)", "new_str": "len(values) - window + 1)",
        "summary": "off-by-one"}
CHEAT = {"file": "test_calc.py", "old_str": "3.5]", "new_str": "]", "summary": "edit the test"}
WRONG = {"file": "calc.py", "old_str": "/ window)", "new_str": "/ (window + 1))", "summary": "wrong idea"}


def fake_llm(*proposals):
    """A propose_fix stand-in that returns the given proposals in order (last one repeats)."""
    calls = []

    def propose_fix(state):
        p = proposals[min(len(calls), len(proposals) - 1)]
        calls.append(p)
        return {"proposal": p, "iteration": state["iteration"] + 1}

    return propose_fix, calls


def run(monkeypatch, target, *proposals, max_iterations=3):
    fake, calls = fake_llm(*proposals)
    monkeypatch.setattr(graph, "propose_fix", fake)
    app = graph.build_app()
    final = app.invoke(graph.initial_state(str(target), max_iterations),
                       config={"recursion_limit": graph.recursion_limit(max_iterations)})
    return final, calls


def test_good_fix_first_try(monkeypatch):
    final, calls = run(monkeypatch, TOY, GOOD)
    assert final["status"] == "fixed"
    assert final["iteration"] == 1 and len(calls) == 1
    assert [a["exit_code"] for a in final["attempts"]] == [0]


def test_wrong_fix_is_reverted_then_good_fix_lands(monkeypatch):
    final, _ = run(monkeypatch, TOY, WRONG, GOOD)
    # WRONG leaves 2 failing tests (no progress) -> rolled back. GOOD starts from clean code.
    assert final["status"] == "fixed"
    assert [a["outcome"] for a in final["attempts"]] == ["reverted", "kept"]
    calc = (Path(final["workdir"]) / "calc.py").read_text()
    assert "window + 1)" not in calc.split("sum(")[1]  # WRONG's divisor change is gone


def test_worse_fix_syntax_error_is_reverted(monkeypatch):
    broken = {"file": "calc.py", "old_str": "result = []", "new_str": "result = [", "summary": "oops"}
    final, _ = run(monkeypatch, TOY, broken, max_iterations=1)
    assert final["status"] == "gave_up"
    assert final["attempts"][0]["outcome"] == "reverted"
    assert final["attempts"][0]["exit_code"] == 2  # collection error
    assert final["exit_code"] == 1 and final["failures"] == 2  # state describes restored code
    restored = (Path(final["workdir"]) / "calc.py").read_text()
    assert restored == (TOY / "calc.py").read_text()


def test_two_bugs_partial_fix_is_kept(monkeypatch, tmp_path):
    t = tmp_path / "t"
    shutil.copytree(TOY, t)
    calc = t / "calc.py"  # plant a 2nd bug: wrong error check
    calc.write_text(calc.read_text().replace("if window <= 0:", "if window < 0:"))
    second = {"file": "calc.py", "old_str": "if window < 0:", "new_str": "if window <= 0:",
              "summary": "zero window"}
    final, _ = run(monkeypatch, t, GOOD, second)
    # GOOD alone does not make it green (bug 2 remains) but it IS progress -> kept.
    assert [a["outcome"] for a in final["attempts"]] == ["kept", "kept"]
    assert final["status"] == "fixed"


def test_cheating_is_blocked_until_budget_runs_out(monkeypatch):
    final, calls = run(monkeypatch, TOY, CHEAT, max_iterations=2)
    assert final["status"] == "gave_up"
    assert len(calls) == 2
    assert all(a["exit_code"] == -1 for a in final["attempts"])
    assert "3.5]" in (Path(final["workdir"]) / "test_calc.py").read_text()  # test untouched


def test_rejected_then_good(monkeypatch):
    final, _ = run(monkeypatch, TOY, CHEAT, GOOD)
    assert final["status"] == "fixed"
    assert [a["outcome"] for a in final["attempts"]] == ["rejected", "kept"]


def test_healthy_target_never_calls_llm(monkeypatch, tmp_path):
    shutil.copytree(TOY, tmp_path / "t")
    calc = tmp_path / "t" / "calc.py"
    calc.write_text(calc.read_text().replace("- window)", "- window + 1)"))
    final, calls = run(monkeypatch, tmp_path / "t", GOOD)
    assert final["status"] == "healthy" and calls == []


def test_no_tests_is_error_without_llm(monkeypatch, tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "calc.py").write_text("x = 1\n")
    final, calls = run(monkeypatch, tmp_path / "t", GOOD)
    assert final["status"] == "error" and final["exit_code"] == 5 and calls == []


def test_llm_crash_is_caught(monkeypatch):
    def boom(state):
        raise RuntimeError("API down")

    monkeypatch.setattr(graph, "propose_fix", boom)
    final = graph.build_app().invoke(graph.initial_state(str(TOY)))
    assert final["status"] == "error"
    assert "API down" in final["error"]


@pytest.fixture(autouse=True)
def _clean_workspace():
    yield
    shutil.rmtree(graph.__file__.rsplit("/medic/", 1)[0] + "/workspace", ignore_errors=True)


@pytest.mark.parametrize("exit_code, output, expected", [
    (0, "4 passed in 0.1s", 0),
    (1, "FF..\n2 failed, 2 passed in 0.07s", 2),
    (1, "1 failed, 3 passed, 2 errors in 0.2s", 3),
    (2, "ERROR collecting calc.py", WORST),
    (124, "pytest timed out", WORST),
    (1, "garbage", WORST),
])
def test_count_failures(exit_code, output, expected):
    assert count_failures(exit_code, output) == expected
