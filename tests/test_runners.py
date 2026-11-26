"""Docker sandbox: the isolation properties are tested, not assumed.

Skipped when Docker or the image is missing, so the rest of the suite stays offline.
"""

import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

from medic import runners

TOY = Path(__file__).resolve().parent.parent / "targets" / "toy_calc"


def _image_ready() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "image", "inspect", runners.IMAGE],
                          capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(not _image_ready(), reason=f"needs Docker image {runners.IMAGE}")


def _patient(tmp_path: Path, test_body: str) -> Path:
    d = tmp_path / "patient"
    d.mkdir()
    (d / "test_probe.py").write_text(test_body)
    return d


@pytest.fixture
def sandbox(monkeypatch):
    """Start a real container for a workdir; always removed afterwards."""
    monkeypatch.setenv("MEDIC_RUNNER", "docker")
    started = []

    def _start(workdir: Path) -> str:
        sid = runners.start(uuid.uuid4().hex[:8], str(workdir))
        started.append(sid)
        return sid

    yield _start
    for sid in started:
        runners.stop(sid)


def _exists(sid: str) -> bool:
    name = sid.removeprefix("docker:")
    return subprocess.run(["docker", "inspect", name], capture_output=True).returncode == 0


def test_same_result_as_local(sandbox, tmp_path):
    work = tmp_path / "toy"
    shutil.copytree(TOY, work, ignore=shutil.ignore_patterns("__pycache__"))
    code, out = runners.run_pytest(sandbox(work), str(work))
    assert code == 1 and "2 failed, 2 passed" in out


def test_no_network(sandbox, tmp_path):
    body = ("import socket, pytest\n"
            "def test_net():\n"
            "    with pytest.raises(OSError):\n"
            "        socket.create_connection(('1.1.1.1', 80), timeout=3)\n")
    work = _patient(tmp_path, body)
    code, out = runners.run_pytest(sandbox(work), str(work))
    assert code == 0, out


def test_workdir_is_read_only_for_the_patient(sandbox, tmp_path):
    body = ("from pathlib import Path\n"
            "def test_write():\n"
            "    Path('test_probe.py').write_text('def test_x(): pass')\n")
    work = _patient(tmp_path, body)
    code, out = runners.run_pytest(sandbox(work), str(work))
    assert code == 1 and "Read-only file system" in out
    assert "test_write" in (work / "test_probe.py").read_text()  # host file untouched


def test_no_secrets_in_the_environment(sandbox, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-must-not-leak")
    body = ("import os\n"
            "def test_env():\n"
            "    assert 'ANTHROPIC_API_KEY' not in os.environ\n")
    work = _patient(tmp_path, body)
    code, out = runners.run_pytest(sandbox(work), str(work))
    assert code == 0, out


def test_host_edits_are_seen_without_upload(sandbox, tmp_path):
    work = _patient(tmp_path, "def test_a():\n    assert False\n")
    sid = sandbox(work)
    assert runners.run_pytest(sid, str(work))[0] == 1
    (work / "test_probe.py").write_text("def test_a():\n    assert True\n")  # like apply_patch
    assert runners.run_pytest(sid, str(work))[0] == 0


def test_tmp_is_wiped_between_runs(sandbox, tmp_path):
    body = ("import os\n"
            "def test_tmp():\n"
            "    assert not os.path.exists('/tmp/leftover')\n"
            "    open('/tmp/leftover', 'w').write('x')\n")
    work = _patient(tmp_path, body)
    sid = sandbox(work)
    assert runners.run_pytest(sid, str(work))[0] == 0
    assert runners.run_pytest(sid, str(work))[0] == 0  # leftover from run 1 is gone


def test_timeout_kills_inside_the_container(sandbox, tmp_path, monkeypatch):
    monkeypatch.setattr(runners, "TEST_TIMEOUT_S", 2)
    work = _patient(tmp_path, "def test_loop():\n    while True:\n        pass\n")
    code, out = runners.run_pytest(sandbox(work), str(work))
    assert code == runners.EXIT_TIMEOUT and "killed" in out


def test_stop_removes_the_container_and_is_idempotent(sandbox, tmp_path):
    sid = sandbox(_patient(tmp_path, "def test_a():\n    pass\n"))
    assert _exists(sid)
    runners.stop(sid)
    runners.stop(sid)  # second call must not raise
    assert not _exists(sid)


def test_missing_image_gives_a_build_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("MEDIC_RUNNER", "docker")
    monkeypatch.setattr(runners, "IMAGE", "medic-sandbox:does-not-exist")
    with pytest.raises(runners.SandboxError, match="docker build"):
        runners.start(uuid.uuid4().hex[:8], str(tmp_path))
