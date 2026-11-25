"""The guard between the LLM and the disk. No LLM calls, no network."""

import pytest

from medic.plumbing import PATCH_REJECTED, apply_patch

SOURCE = "def f(n):\n    return range(n - 1)\n"


@pytest.fixture
def workdir(tmp_path):
    (tmp_path / "calc.py").write_text(SOURCE)
    (tmp_path / "test_calc.py").write_text("def test_x():\n    assert True\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "helpers.py").write_text("X = 1\n")
    (tmp_path / "notes.txt").write_text("hello\n")
    return tmp_path


def run(workdir, **proposal):
    proposal = {"file": "calc.py", "old_str": "n - 1", "new_str": "n",
                "summary": "fix", **proposal}
    state = {"workdir": str(workdir), "iteration": 1, "proposal": proposal}
    return apply_patch(state)


def test_valid_patch_is_applied(workdir):
    out = run(workdir)
    assert out == {"patch_error": "", "patched_file": "calc.py"}
    assert (workdir / "calc.py").read_text() == "def f(n):\n    return range(n)\n"
    backup = workdir.parent / f"{workdir.name}.backup" / "calc.py"
    assert backup.read_text() == SOURCE  # original kept OUTSIDE workdir for rollback


@pytest.mark.parametrize("file, reason", [
    ("../outside.py", "escapes"),            # path traversal
    ("/etc/passwd", "escapes"),              # absolute path
    ("test_calc.py", "read-only"),           # reward hacking: edit the test
    ("tests/helpers.py", "read-only"),       # anything under tests/
    ("notes.txt", ".py"),                    # not a source file
    ("missing.py", "does not exist"),        # no creating new files
])
def test_forbidden_files_are_rejected(workdir, file, reason):
    out = run(workdir, file=file)
    assert reason in out["patch_error"]
    assert out["attempts"][0]["exit_code"] == PATCH_REJECTED
    assert (workdir / "calc.py").read_text() == SOURCE  # nothing was written


def test_symlink_pointing_outside_is_rejected(workdir, tmp_path_factory):
    secret = tmp_path_factory.mktemp("elsewhere") / "secret.py"
    secret.write_text("KEY = 'x'\n")
    (workdir / "link.py").symlink_to(secret)
    out = run(workdir, file="link.py", old_str="x", new_str="y")
    assert "escapes" in out["patch_error"]
    assert secret.read_text() == "KEY = 'x'\n"


@pytest.mark.parametrize("old, new, reason", [
    ("not in file", "x", "found 0 times"),
    ("n", "m", "found 4 times"),             # ambiguous: (n), retur-n, ra-n-ge, n - 1
    ("", "x", "empty"),
    ("n - 1", "n - 1", "no-op"),
])
def test_bad_search_replace_is_rejected(workdir, old, new, reason):
    out = run(workdir, old_str=old, new_str=new)
    assert reason in out["patch_error"]
    assert (workdir / "calc.py").read_text() == SOURCE


def test_rejection_reason_reaches_history(workdir):
    out = run(workdir, file="test_calc.py", summary="make the test pass")
    attempt = out["attempts"][0]
    assert attempt["outcome"] == "rejected"
    assert "test files are read-only" in attempt["summary"]
    assert "make the test pass" in attempt["summary"]
