import shutil
import subprocess
from pathlib import Path

import pytest


def test_publish_finished_pilots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANYPREC_ARTIFACT_DIR", raising=False)
    repo = tmp_path / "vm checkout"
    remote = tmp_path / "origin.git"
    repo.mkdir()

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    script = Path(__file__).resolve().parents[1] / "scripts/push-results.sh"
    (repo / "scripts").mkdir()
    shutil.copyfile(script, repo / "scripts/push-results.sh")

    def publish() -> str:
        return subprocess.check_output(["bash", "scripts/push-results.sh"], cwd=repo, text=True)

    git("init", "--bare", str(remote))
    git("init")
    git("symbolic-ref", "HEAD", "refs/heads/main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    git("add", "scripts")
    git("commit", "-m", "Initial")
    git("remote", "add", "origin", str(remote))
    git("push", "origin", "main")
    base = git("rev-parse", "HEAD")
    assert "No finished" in publish()
    (repo / "draft").write_text("unrelated change")
    git("add", "draft")

    external = tmp_path / "external storage/runs"
    local = repo / "artifacts/runs"
    for root, name, task, code in (
        (local, "complete", "pilot", "0"),
        (external, "timeout", "pilot", "124"),
        (local, "active", "pilot", ""),
        (local, "baseline", "baseline", "0"),
    ):
        run = root / f"anyprec-{name}"
        run.mkdir(parents=True)
        (run / "task").write_text(task)
        (run / "projection.json").write_text("[]")
        (run / "output.log").write_text(name)
        (run / "summary.tmp").write_text("unfinished")
        if code:
            (run / "exit").write_text(code)
    (repo / ".anyprec-run").mkdir()
    (repo / ".anyprec-run/latest").write_text(str(external / "anyprec-timeout") + "\n")
    publish()
    tip = git("--git-dir", str(remote), "rev-parse", "main")
    paths = set(git("ls-tree", "-r", "--name-only", tip, "results").splitlines())
    assert paths == {
        f"results/pilots/anyprec-{name}/{file}"
        for name in ("complete", "timeout")
        for file in ("task", "projection.json", "output.log", "exit")
    }
    assert git("show", f"{tip}:results/pilots/anyprec-timeout/exit") == "124"
    assert git("rev-parse", "HEAD") == base
    assert git("diff", "--cached", "--name-only") == "draft"
    assert "already on origin/main" in publish()
    assert git("--git-dir", str(remote), "rev-parse", "main") == tip
