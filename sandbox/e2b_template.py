"""Build the E2B template `medic-sandbox`: the E2B twin of sandbox/Dockerfile.

Same base image (pinned by digest) and the same pytest pin, so a patient's tests behave
the same in the Docker runner (trusted targets) and the E2B runner (untrusted targets).
pytest is baked in at BUILD time, so a run never needs the network: every sandbox is
created with allow_internet_access=False and stays offline for its whole life.

Rebuild when a pin changes:
    .venv/bin/python sandbox/e2b_template.py
Needs E2B_API_KEY in .env. Commands in the sandbox run as E2B's non-root user `user`.
"""
from __future__ import annotations

from dotenv import load_dotenv
from e2b import Template

NAME = "medic-sandbox"
TAG = "py3.12-pytest9.1.1"
BASE = "python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b"


def template():
    return (
        Template()
        .from_image(BASE)
        .pip_install(["pytest==9.1.1"])           # same pin as Medic's dev group and the Dockerfile
        .set_envs({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"})
        .set_workdir("/home/user")
    )


def main() -> None:
    load_dotenv(".env")
    info = Template.build(
        template(), NAME, tags=[TAG], cpu_count=2, memory_mb=1024,
        on_build_logs=lambda e: print(str(e)[:200]),
    )
    print("built:", info)


if __name__ == "__main__":
    main()
