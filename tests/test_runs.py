import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux integration needs tmux")
@pytest.mark.parametrize("smoke_exit", [0, 17])
def test_background_baseline(tmp_path: Path, smoke_exit: int) -> None:
    repo = tmp_path / "checkout with spaces"
    (repo / "scripts").mkdir(parents=True)
    runner = repo / "scripts/run.sh"
    shutil.copyfile(ROOT / "scripts/run.sh", runner)
    (repo / "uv").write_text("#!/bin/sh\ntouch uv.lock\necho lock >> steps\n")
    (repo / "just").write_text(
        '#!/bin/sh\necho "$1" >> steps\n'
        'if [ "$1" = build ]; then\n'
        "  while [ ! -f release ]; do sleep 0.1; done\nfi\n"
        f'if [ "$1" = smoke ]; then exit {smoke_exit}; fi\n'
    )
    for name in ("just", "uv"):
        (repo / name).chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{repo}{os.pathsep}{os.environ['PATH']}",
        "ANYPREC_ARTIFACT_DIR": str(tmp_path / "stored runs"),
    }

    def control(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(runner), *args],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )

    def wait_for(path: Path, text: str) -> None:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if path.is_file() and text in path.read_text().splitlines():
                return
            time.sleep(0.05)
        pytest.fail(f"Timed out waiting for {text!r} in {path}")

    assert "Idle" in control("status").stdout
    control("start", "baseline").check_returncode()
    directory = Path((repo / ".anyprec-run/latest").read_text().strip())
    try:
        wait_for(repo / "steps", "build")
        assert "Status: running" in control("status").stdout
        assert control("start", "check").returncode != 0
    finally:
        (repo / "release").touch()
    wait_for(directory / "exit", str(smoke_exit))
    status = control("status")
    assert status.returncode == smoke_exit
    expected = ["lock", "build", "info", "smoke"]
    if smoke_exit == 0:
        expected.append("check")
    assert (repo / "steps").read_text().splitlines() == expected
    assert ("succeeded" if smoke_exit == 0 else "failed (exit 17)") in status.stdout
    assert control("attach").returncode == smoke_exit
