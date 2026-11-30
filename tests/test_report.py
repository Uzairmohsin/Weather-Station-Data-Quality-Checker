"""Report and run_all tests on SYNTHETIC data."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import make_report
from checks.data_quality import PackError
from test_checker import ROOT, build


def faults(number, table, fixes):
    if number == 2:  # still stuck at the end of the data
        table.loc[2500:, "temp_c"] = 19.0
    if number == 4:  # an old, finished fault
        table.loc[300:340, "temp_c"] = 21.5
    return table, fixes


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    build(root / "pack", edit=faults)
    done = subprocess.run([sys.executable, str(ROOT / "run_all.py"), "pack"], cwd=root,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Data folder unchanged" in done.stdout
    return root


def report(project, review=None, flags="flags.csv"):
    path = project / "review_test.json"
    path.unlink(missing_ok=True)
    if review is not None:
        path.write_text(json.dumps(review))
    out = project / "test_report.html"
    make_report.make_report(project / "pack", project / flags,
                            project / "validation_output" / "flags_validated.csv",
                            path, out)
    return out.read_text(encoding="utf-8")


def test_report_recommends_open_fault_and_is_marked_draft(project):
    html = report(project)
    assert "DRAFT" in html and "Technician visit: Fictional 2" in html
    assert "<script" not in html and "http://" not in html and "https://" not in html
    assert "No other station has an unresolved problem" in html


def test_reviewer_choice_is_labelled_and_difference_disclosed(project):
    html = report(project, {"reviewed_by": "A Person", "visit_station": "ZZ-5",
                            "runner_up_station": "ZZ-3", "reason": "Test reason."})
    assert "DRAFT" not in html and "Reviewer's choice" in html
    assert "differs from the rule-based ranking" in html


def test_lower_ranked_choice_is_not_described_as_ranking_higher():
    low, high = {"key": (1, 1, 0.5)}, {"key": (2, 1, 0.4)}
    assert make_report.compare(high, low) == (1, "more", 0)
    assert make_report.compare(low, high) == (-1, "fewer", 0)
    assert make_report.compare(low, low) is None


def test_report_wording_when_reviewer_overrides_upwards(project):
    html = report(project, {"reviewed_by": "A", "visit_station": "ZZ-1",
                            "runner_up_station": "ZZ-3", "reason": "Test reason."})
    assert "rules alone rank" in html and "reviewer’s reason" in html
    assert "(0 compared with 1)" in html and "has more" not in html


def test_rejected_flag_leaves_the_ranking(project):
    table = pd.read_csv(project / "flags.csv", dtype=str)
    rows = table[(table.station_id == "ZZ-3") & (table.action != "keep")]
    rejected = [{"station_id": r.station_id, "channel": r.channel,
                 "start_utc": r.start_utc, "reason": "test"} for r in rows.itertuples()]
    html = report(project, {"rejected_flags": rejected})
    assert "No automatic recommendation" in html and "rejected" in html


def test_stale_validation_is_refused(project):
    table = pd.read_csv(project / "flags.csv", dtype=str)
    table.iloc[1:].to_csv(project / "stale.csv", index=False)
    with pytest.raises(PackError, match="do not match"):
        report(project, flags="stale.csv")


def test_unknown_station_in_review_is_refused(project):
    with pytest.raises(PackError, match="not a station_id"):
        report(project, {"visit_station": "nope"})


def test_clean_network_gives_no_recommendation(tmp_path):
    build(tmp_path / "pack")
    done = subprocess.run([sys.executable, str(ROOT / "run_all.py"), "pack"],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "No automatic recommendation" in html
