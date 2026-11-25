"""Symlinks in a target repo must not leak outside files into the workspace or the prompt."""

import shutil

from medic.fix import _render_files
from medic.plumbing import WORKSPACE, checkout


def test_symlink_content_never_reaches_workspace_or_prompt(tmp_path):
    secret = tmp_path / "outside" / "id_rsa"
    secret.parent.mkdir()
    secret.write_text("SECRET-KEY-MATERIAL")
    target = tmp_path / "target"
    target.mkdir()
    (target / "calc.py").write_text("x = 1\n")
    (target / "notes.py").symlink_to(secret)

    workdir = checkout({"target_dir": str(target)})["workdir"]
    try:
        copied = WORKSPACE / workdir.rsplit("/", 1)[1] / "notes.py"
        assert copied.is_symlink()  # still a link, not a copy of the secret
        prompt_files = _render_files(copied.parent)
        assert "calc.py" in prompt_files
        assert "SECRET-KEY-MATERIAL" not in prompt_files
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
