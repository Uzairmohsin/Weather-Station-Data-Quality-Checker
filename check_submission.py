"""Check what can be checked automatically before you submit.

    python check_submission.py

Passing does NOT mean the findings are right or that sharing is permitted.
"""
import csv
import re
import subprocess
import sys
from pathlib import Path

COLUMNS = ["station_id", "channel", "start_utc", "end_utc", "issue", "action", "note"]
HEADINGS = ["The visit.", "Your least certain call.", "Where the AI was wrong.",
            "Next year.", "By hand."]
PRIVATE = re.compile(
    r"(^|/)(ridgeline_data_pack[^/]*|eda_output[^/]*|validation_output[^/]*|\.venv|venv|"
    r"__pycache__|\.pytest_cache|[^/]*backup[^/]*)/|\.(nmea|zip|pyc|png)$|"
    r"(^|/)(review_candidates[^/]*|review_decisions\.json|stations\.csv)$|"
    r"^(?!flags\.csv$).*\.csv$", re.I)


def read(path):
    return path.read_text(encoding="utf-8-sig", errors="replace") if path.exists() else ""


def problems(root):
    found = []
    lines = read(root / "README.md").splitlines()[:4] + [""] * 4
    if lines[0].strip() != "Uzair Shaikh":
        found.append("README line 1 must be your name")
    if "@" not in lines[1] or "[" in lines[1]:
        found.append("README line 2: add your email address")
    if not lines[2].startswith("Video: ") or "[" in lines[2]:
        found.append("README line 3: add your video link")
    if lines[3].strip() != "Run: python checker.py ridgeline_data_pack":
        found.append("README line 4: the run command has changed")

    decisions = read(root / "DECISIONS.md")
    if not decisions:
        found.append("DECISIONS.md is missing (copy DECISIONS.template.md)")
    else:
        found += [f"DECISIONS.md lacks heading: {h}" for h in HEADINGS
                  if h not in decisions]
        if "[WRITE" in decisions:
            found.append(f"DECISIONS.md has {decisions.count('[WRITE')} unfilled field(s)")

    flags = root / "flags.csv"
    if not flags.exists():
        found.append("flags.csv is missing (run run_all.py)")
    else:
        with flags.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.reader(handle))
        if not rows or rows[0] != COLUMNS:
            found.append("flags.csv columns are wrong")
        elif any(len(r) != 7 or r[5] not in ("exclude", "correct", "keep")
                 for r in rows[1:]):
            found.append("flags.csv has a malformed row or unknown action")

    report = read(root / "report.html")
    if not report:
        found.append("report.html is missing (run run_all.py)")
    elif 'class="draft"' in report:
        found.append("report.html is still a DRAFT: fill review_decisions.json, rerun")

    logs = [p for p in (root / "ai_logs").rglob("*")
            if p.is_file() and p.name != "README.md"]
    if not logs:
        found.append("ai_logs has no exported conversations")

    if (root / ".git").exists():
        done = subprocess.run(["git", "ls-files", "--cached", "--others",
                               "--exclude-standard"], cwd=root, capture_output=True,
                              text=True)
        if done.returncode:
            found.append("could not list git files; check git status yourself")
        found += [f"private file would be in Git: {name}"
                  for name in done.stdout.splitlines() if PRIVATE.search(name)]
    return found


def main():
    found = problems(Path.cwd())
    for item in found:
        print(f"- {item}")
    if found:
        sys.exit(f"{len(found)} item(s) to resolve.")
    print("Automatic checks passed. Still do the manual checklist in SUBMISSION.md.")


if __name__ == "__main__":
    main()
