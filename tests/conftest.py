import pytest


@pytest.fixture(autouse=True)
def _local_runner(monkeypatch):
    """Unit tests run the patient locally; Docker has its own tests (test_runners.py)."""
    monkeypatch.setenv("MEDIC_RUNNER", "local")
