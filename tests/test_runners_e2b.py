"""E2B sandbox: the same isolation properties as the Docker runner, tested on a real microVM.

Opt-in (network + a few cents of E2B time):  MEDIC_E2B_TESTS=1 .venv/bin/python -m pytest tests/test_runners_e2b.py
Needs E2B_API_KEY (read from .env) and the template built by sandbox/e2b_template.py.
"""

import os
import uuid
from pathlib import Path

import pytest
from dotenv import dotenv_values

from medic import runners

TOY = Path(__file__).resolve().parent.parent / "targets" / "toy_calc"
_KEY = os.getenv("E2B_API_KEY") or dotenv_values(Path(__file__).resolve().parent.parent / ".env").get("E2B_API_KEY")

pytestmark = pytest.mark.skipif(os.getenv("MEDIC_E2B_TESTS") != "1" or not _KEY,
                                reason="opt-in: MEDIC_E2B_TESTS=1 and E2B_API_KEY")


def _patient(tmp_path: Path, test_body: str) -> Path:
    d = tmp_path / "patient"
    d.mkdir()
    (d / "test_probe.py").write_text(test_body)
    return d


@pytest.fixture
def sandbox(monkeypatch):
    """Start a real E2B microVM for a workdir; always killed afterwards."""
    monkeypatch.setenv("MEDIC_RUNNER", "e2b")
    monkeypatch.setenv("E2B_API_KEY", _KEY)
    started = []

    def _start(workdir: Path, run_id: str | None = None) -> str:
        sid = runners.start(run_id or uuid.uuid4().hex[:8], str(workdir))
        started.append(sid)
        return sid

    yield _start
    for sid in started:
        runners.stop(sid)


def _running(sid: str) -> bool:
    from e2b import Sandbox, SandboxQuery
    ids = {s.sandbox_id for s in Sandbox.list(query=SandboxQuery()).next_items()}
    return sid.removeprefix("e2b:") in ids


def _gone(sid: str, wait_s: float = 15) -> bool:
    """E2B's sandbox list is eventually consistent: a killed VM may be listed for a few seconds."""
    import time
    end = time.monotonic() + wait_s
    while _running(sid):
        if time.monotonic() > end:
            return False
        time.sleep(1)
    return True


def test_same_result_as_local(sandbox, tmp_path):
    work = tmp_path / "toy"
    work.mkdir()
    for p in TOY.glob("*.py"):
        (work / p.name).write_text(p.read_text())
    code, out = runners.run_pytest(sandbox(work), str(work))
    assert code == 1 and "2 failed, 2 passed" in out


def test_no_network(sandbox, tmp_path):
    work = _patient(tmp_path, "import urllib.request\n"
                              "def test_net():\n"
                              "    urllib.request.urlopen('https://pypi.org', timeout=5)\n")
    code, out = runners.run_pytest(sandbox(work), str(work))
    assert code == 1 and "1 failed" in out


def test_no_secrets_in_the_environment(sandbox, tmp_path, monkeypatch):
    monkeypatch.setenv("MEDIC_FAKE_SECRET", "s3cr3t")
    work = _patient(tmp_path, "import os\n"
                              "def test_env():\n"
                              "    leaked = [k for k in os.environ if 'KEY' in k or 'TOKEN' in k or 'SECRET' in k]\n"
                              "    assert leaked == []\n")
    code, out = runners.run_pytest(sandbox(work), str(work))
    assert code == 0, out


def test_each_pass_sees_exactly_the_host_files(sandbox, tmp_path):
    work = _patient(tmp_path, "def test_a():\n    assert False\n")
    sid = sandbox(work)
    assert runners.run_pytest(sid, str(work))[0] == 1
    (work / "test_probe.py").write_text("def test_a():\n    assert True\n")        # like apply_patch
    (work / "test_gone.py").write_text("def test_b():\n    assert False\n")
    assert runners.run_pytest(sid, str(work))[0] == 1
    (work / "test_gone.py").unlink()                                             # like a rollback
    code, out = runners.run_pytest(sid, str(work))
    assert code == 0 and "1 passed" in out                                       # old copy did not survive


def test_tmp_is_wiped_between_runs(sandbox, tmp_path):
    work = _patient(tmp_path, "from pathlib import Path\n"
                              "def test_tmp():\n"
                              "    p = Path('/tmp/medic_probe')\n"
                              "    assert not p.exists()\n"
                              "    p.write_text('x')\n")
    sid = sandbox(work)
    assert runners.run_pytest(sid, str(work))[0] == 0
    assert runners.run_pytest(sid, str(work))[0] == 0


def test_timeout_kills_inside_the_vm(sandbox, tmp_path, monkeypatch):
    monkeypatch.setattr(runners, "TEST_TIMEOUT_S", 3)
    work = _patient(tmp_path, "def test_loop():\n    while True:\n        pass\n")
    code, out = runners.run_pytest(sandbox(work), str(work))
    assert code == runners.EXIT_TIMEOUT and "killed" in out


def test_stop_and_stop_run_kill_the_vm(sandbox, tmp_path):
    work = _patient(tmp_path, "def test_a():\n    pass\n")
    sid = sandbox(work)
    runners.stop(sid)
    runners.stop(sid)                                       # idempotent
    assert _gone(sid)
    run_id = uuid.uuid4().hex[:8]
    sid2 = sandbox(work, run_id)
    runners.stop_run(run_id)                                # Ctrl-C right after checkout: no list lookup needed
    assert _gone(sid2)

