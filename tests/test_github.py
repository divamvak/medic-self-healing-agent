"""PR step with a fake GitHub: no network, and every safety rule is checked."""

import base64
import io
import urllib.error
import uuid
from pathlib import Path

import pytest

import medic.github as gh
import medic.graph as graph
from tests.test_graph import GOOD, TOY, fake_llm

TOKEN = "github_pat_test_token_must_not_leak"


class FakeGitHub:
    """Records every call; serves the base file content GitHub would return."""

    def __init__(self, base_files: dict[str, bytes]):
        self.base_files, self.calls = base_files, []

    def __call__(self, method, path, token, body=None):
        assert token == TOKEN
        self.calls.append((method, path, body))
        if method == "GET" and "/git/ref/heads/" in path:
            return {"object": {"sha": "base-sha"}}
        if method == "GET" and "/contents/" in path:
            rel = path.split("/contents/")[1].split("?")[0]
            return {"content": base64.b64encode(self.base_files[rel]).decode(), "sha": f"blob-{rel}"}
        if method == "POST" and path.endswith("/pulls"):
            return {"html_url": "https://github.com/o/r/pull/1"}
        return {}

    def methods(self):
        return [(m, p.split("/repos/o/r")[1].split("?")[0]) for m, p, _ in self.calls]


def _fixed_run(monkeypatch, fake, repo="o/r", run_id=None):
    monkeypatch.setenv("MEDIC_GITHUB_TOKEN", TOKEN)
    monkeypatch.setattr(gh, "_request", fake)
    llm, _ = fake_llm(GOOD)
    monkeypatch.setattr(graph, "propose_fix", llm)
    state = graph.initial_state(str(TOY), 3, run_id=run_id or uuid.uuid4().hex[:8], github_repo=repo)
    return graph.build_app().invoke(state, config={"recursion_limit": graph.recursion_limit(3)})


def test_fixed_run_opens_a_pr_and_never_merges(monkeypatch):
    fake = FakeGitHub({"calc.py": (TOY / "calc.py").read_bytes()})
    run_id = uuid.uuid4().hex[:8]
    final = _fixed_run(monkeypatch, fake, run_id=run_id)
    assert final["status"] == "fixed" and final["pr_url"].endswith("/pull/1")
    assert fake.methods() == [
        ("GET", "/git/ref/heads/main"),
        ("GET", "/contents/calc.py"),
        ("POST", "/git/refs"),
        ("PUT", "/contents/calc.py"),
        ("POST", "/pulls"),
    ]
    assert not any("merge" in p for _, p, _ in fake.calls)
    ref = next(b for m, p, b in fake.calls if p.endswith("/git/refs"))
    assert ref == {"ref": f"refs/heads/medic/fix-{run_id}", "sha": "base-sha"}
    put = next(b for m, _, b in fake.calls if m == "PUT")
    assert b"len(values) - window + 1" in base64.b64decode(put["content"])
    assert put["branch"] == f"medic/fix-{run_id}" and put["sha"] == "blob-calc.py"


def test_stale_local_target_writes_nothing(monkeypatch):
    fake = FakeGitHub({"calc.py": b"someone else's newer version\n"})
    final = _fixed_run(monkeypatch, fake)
    assert final["status"] == "fixed" and not final["pr_url"]
    assert "differs from the local target" in final["pr_error"]
    assert [m for m, _, _ in fake.calls] == ["GET", "GET"]  # read only, no branch, no upload


def test_no_token_no_calls(monkeypatch):
    fake = FakeGitHub({})
    monkeypatch.setattr(gh, "_request", fake)
    monkeypatch.delenv("MEDIC_GITHUB_TOKEN", raising=False)
    llm, _ = fake_llm(GOOD)
    monkeypatch.setattr(graph, "propose_fix", llm)
    final = graph.build_app().invoke(graph.initial_state(str(TOY), 3, uuid.uuid4().hex[:8], "o/r"),
                                     config={"recursion_limit": graph.recursion_limit(3)})
    assert "MEDIC_GITHUB_TOKEN" in final["pr_error"] and fake.calls == []


@pytest.mark.parametrize("repo", ["o/r/../../x", "../..", "o/..", "./r", "o", "o/r?x=1", "https://github.com/o/r"])
def test_bad_repo_is_refused(monkeypatch, repo):
    fake = FakeGitHub({})
    final = _fixed_run(monkeypatch, fake, repo=repo)
    assert "bad repo" in final["pr_error"] and fake.calls == []


def test_no_pr_without_repo_or_without_fix(monkeypatch, tmp_path):
    fake = FakeGitHub({})
    monkeypatch.setattr(gh, "_request", fake)
    monkeypatch.setenv("MEDIC_GITHUB_TOKEN", TOKEN)
    llm, _ = fake_llm(GOOD)
    monkeypatch.setattr(graph, "propose_fix", llm)
    app = graph.build_app()
    cfg = {"recursion_limit": graph.recursion_limit(3)}
    assert app.invoke(graph.initial_state(str(TOY), 3, uuid.uuid4().hex[:8]), config=cfg)["status"] == "fixed"  # no repo
    healthy = tmp_path / "ok"
    healthy.mkdir()
    (healthy / "test_ok.py").write_text("def test_ok():\n    pass\n")
    assert app.invoke(graph.initial_state(str(healthy), 3, uuid.uuid4().hex[:8], "o/r"), config=cfg)["status"] == "healthy"
    assert fake.calls == []


def test_llm_text_cannot_ping_people_or_close_issues():
    out = gh.neutralize("fixed it @octocat, closes #12 ```\n# injected heading")
    assert out.startswith("```text\n") and out.endswith("\n```")
    assert out.count("```") == 2  # the model's backticks cannot end the fence early
    assert len(gh.neutralize("x" * 5000)) < gh.MAX_SUMMARY_CHARS + 20


def test_changed_files_lists_only_edited_sources(tmp_path):
    target, work = tmp_path / "t", tmp_path / "w"
    for d in (target, work):
        d.mkdir()
        (d / "same.py").write_text("a = 1\n")
        (d / "test_x.py").write_text("def test(): pass\n")
    (target / "calc.py").write_text("old\n")
    (work / "calc.py").write_text("new\n")
    (work / "extra.py").write_text("not in target\n")  # Medic cannot create files
    assert gh.changed_files(str(target), str(work)) == ["calc.py"]


def test_http_errors_never_contain_the_token(monkeypatch):
    def boom(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"message":"Bad credentials"}'))

    monkeypatch.setattr(gh.urllib.request, "urlopen", boom)
    with pytest.raises(gh.GitHubError) as e:
        gh._request("GET", "/repos/o/r", TOKEN)
    assert TOKEN not in str(e.value) and "401" in str(e.value)


@pytest.mark.parametrize("base", ["../../x", "main/..", "a//b", "."])
def test_bad_base_branch_is_refused(monkeypatch, base):
    fake = FakeGitHub({})
    monkeypatch.setenv("MEDIC_GITHUB_TOKEN", TOKEN)
    monkeypatch.setattr(gh, "_request", fake)
    llm, _ = fake_llm(GOOD)
    monkeypatch.setattr(graph, "propose_fix", llm)
    state = graph.initial_state(str(TOY), 3, run_id=uuid.uuid4().hex[:8], github_repo="o/r", github_base=base)
    final = graph.build_app().invoke(state, config={"recursion_limit": graph.recursion_limit(3)})
    assert "bad repo" in final["pr_error"] and fake.calls == []
