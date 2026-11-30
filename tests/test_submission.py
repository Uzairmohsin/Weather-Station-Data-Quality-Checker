"""Pre-submission checks and ignore rules."""
import shutil
import subprocess

import pytest

import check_submission
from test_checker import ROOT

PRIVATE = ["ridgeline_data_pack/a.csv", "ridgeline_data_pack (2)/notes.md",
           "other/x.nmea", "other/stations.csv", "review_candidates.csv",
           "review_decisions.json", "eda_output/LOCAL_REPORT.md",
           "validation_output/VALIDATION.md", "uzair-shaikh-backup/a.py",
           ".venv/x.py", "checks/__pycache__/a.pyc", "sub/flags.csv", "pack.zip"]
SUBMIT = ["flags.csv", "report.html", "ai_logs/01.md", "checker.py", "README.md"]


@pytest.mark.skipif(not shutil.which("git"), reason="git not installed")
def test_gitignore_blocks_private_files_and_allows_deliverables(tmp_path):
    shutil.copy(ROOT / ".gitignore", tmp_path)
    for name in PRIVATE + SUBMIT:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    listed = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"],
                            cwd=tmp_path, capture_output=True, text=True).stdout
    assert sorted(listed.splitlines()) == sorted(SUBMIT + [".gitignore"])


@pytest.mark.parametrize("name", [p for p in PRIVATE])
def test_private_pattern_matches(name):
    assert check_submission.PRIVATE.search(name)


@pytest.mark.parametrize("name", SUBMIT)
def test_private_pattern_allows_deliverables(name):
    assert not check_submission.PRIVATE.search(name)


def test_unfinished_project_is_reported(tmp_path):
    shutil.copy(ROOT / "README.md", tmp_path)
    shutil.copy(ROOT / "DECISIONS.template.md", tmp_path / "DECISIONS.md")
    text = " ".join(check_submission.problems(tmp_path))
    for expected in ("email", "video", "unfilled", "flags.csv", "report.html", "ai_logs"):
        assert expected in text
