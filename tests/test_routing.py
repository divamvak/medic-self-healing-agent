"""Trust-based sandbox routing (Phase 2c): allow-listed targets -> Docker, all others -> E2B,
and NEVER a silent fallback to Docker when E2B is not available (fail closed). Offline."""

import os
import subprocess

import pytest

from medic import runners
from medic.graph import build_app, initial_state
from tests.test_graph import TOY


@pytest.fixture
def auto(monkeypatch):
    monkeypatch.setenv("MEDIC_RUNNER", "auto")
    monkeypatch.delenv("MEDIC_TRUSTED_TARGETS", raising=False)
    monkeypatch.delenv("E2B_API_KEY", raising=False)
    return monkeypatch


def test_unlisted_target_goes_to_e2b(auto, tmp_path):
    assert runners.choose_backend(str(tmp_path)) == "e2b"


def test_listed_target_goes_to_docker_even_via_another_spelling(auto, tmp_path):
    (tmp_path / "repo").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "repo")
    auto.setenv("MEDIC_TRUSTED_TARGETS", os.pathsep.join(["/somewhere/else", str(tmp_path / "repo")]))
    assert runners.choose_backend(str(tmp_path / "link")) == "docker"          # resolved path counts
    assert runners.choose_backend(str(tmp_path / "repo" / "..")) == "e2b"       # parent is not trusted


def test_explicit_mode_and_bad_mode(auto, tmp_path):
    auto.setenv("MEDIC_RUNNER", "local")
    assert runners.choose_backend(str(tmp_path)) == "local"
    auto.setenv("MEDIC_RUNNER", "podman")
    with pytest.raises(runners.SandboxError, match="MEDIC_RUNNER"):
        runners.choose_backend(str(tmp_path))


def test_untrusted_without_e2b_fails_closed_and_never_calls_docker(auto, tmp_path, monkeypatch):
    def no_docker(*a, **k):
        raise AssertionError("Docker must not be used for an untrusted target")
    monkeypatch.setattr(subprocess, "run", no_docker)
    with pytest.raises(runners.SandboxError, match="no Docker fallback"):
        runners.start("r1", str(tmp_path), str(tmp_path))


def test_graph_stops_with_error_when_the_sandbox_cannot_start(auto, monkeypatch, tmp_path):
    import medic.plumbing as plumbing
    monkeypatch.setattr(plumbing, "WORKSPACE", tmp_path / "ws")        # no leftovers in workspace/
    monkeypatch.setattr(runners, "_docker_pytest", lambda *a: (_ for _ in ()).throw(AssertionError("ran")))
    final = build_app().invoke(initial_state(str(TOY), max_iterations=1, run_id="t-closed"))
    assert final["status"] == "error"
    assert "E2B_API_KEY is not set" in final["error"]
    assert not final.get("attempts")                      # no test of the target ran anywhere


def test_upload_skips_symlinks_and_caches_and_caps_size(tmp_path, monkeypatch):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"\0")
    secret = tmp_path.parent / "secret.txt"
    secret.write_text("TOKEN")
    (tmp_path / "leak.txt").symlink_to(secret)
    entries = runners._upload_entries(str(tmp_path))
    assert [e["path"] for e in entries] == [f"{runners.E2B_WORKDIR}/pkg/a.py"]
    monkeypatch.setattr(runners, "MAX_UPLOAD_BYTES", 3)
    with pytest.raises(runners.SandboxError, match="larger than"):
        runners._upload_entries(str(tmp_path))
