# Final submission

## Final folder structure
    uzair-shaikh/
    ├── checker.py            run_all.py        validate_flags.py
    ├── make_report.py        check_submission.py   explore_data.py
    ├── checks/               __init__, data_quality, sensor_checks, gps_checks,
    │                         solar_checks, clock, pipeline, decide, notes
    ├── tests/                conftest and test_*.py
    ├── ai_logs/              README.md + your exports
    ├── README.md  DECISIONS.md  DECISIONS.template.md  DEMO_OUTLINE.md  SUBMISSION.md
    ├── requirements.txt  .gitignore  review_decisions.example.json
    ├── flags.csv  report.html                     generated; submit if permitted
    ├── ridgeline_data_pack/                       private, ignored
    ├── review_decisions.json  review_candidates.csv   private, ignored
    └── validation_output/  eda_output/            private, ignored

## Who produces what
| Generated automatically | You must do |
|---|---|
| flags.csv, report.html (from your local run) | Verify flags and report against plots, raw data, notes |
| validation_output/ | Fill review_decisions.json; confirm the visit choice |
| Automated tests and submission checks | Email, video link, DECISIONS.md, hand calculation |
| | Record the video; export AI logs; confirm permissions |

## Order of work
1. `.\.venv\Scripts\python.exe run_all.py ridgeline_data_pack --test`
2. Open validation_output\VALIDATION.md. Check every exclude and correct flag, any
   NOT CONFIRMED or threshold-sensitive row, and review_candidates.csv for missed faults.
3. Copy the example review file, then edit it:
   `if (-not (Test-Path .\review_decisions.json)) { Copy-Item .\review_decisions.example.json .\review_decisions.json }`
   - `reviewed_by`: your name, only after you have really reviewed the results.
   - `visit_station`, `runner_up_station`: station IDs. `reason`: your own words.
   - `rejected_flags`: list of {"station_id","channel","start_utc","reason"} copied from
     flags.csv. They stay in flags.csv but no longer drive the report.
   If a flag is wrong in flags.csv itself, improve a general rule or threshold and rerun.
   Do not add station- or date-specific exceptions. Explain disagreements in
   DECISIONS.md.
4. Run run_all.py again. Open report.html, print preview on A4: at most 2 pages.
   Check every station, number and sentence.
5. Complete DECISIONS.md, README lines 2–3, ai_logs, and the video.
6. `.\.venv\Scripts\python.exe check_submission.py`

## GitHub
Ask first: may flags.csv, report.html and the AI logs leave your laptop? They contain
company station information. Use a PRIVATE repository unless told otherwise, and share
access only as instructed. If these files are not permitted on GitHub, do not add them:
add `/flags.csv`, `/report.html` or `ai_logs/*` at the END of .gitignore and ask how to
submit them.

Run in the uzair-shaikh folder:

    git init
    git branch -M main
    git add .
    git status
    git ls-files
    .\.venv\Scripts\python.exe check_submission.py

READ the `git ls-files` list. It must contain no data pack, .nmea, other CSV, plots,
validation or EDA output, review_decisions.json, .venv or backups. If it does, STOP:
`git rm -r --cached <path>`, fix .gitignore, check again. Then:

    git commit -m "Add weather station data quality checker"

With GitHub CLI (after `gh auth login`):

    gh repo create uzair-shaikh --private --source . --remote origin --push

Or create an empty private repository on github.com, then:

    git remote add origin https://github.com/<your-username>/uzair-shaikh.git
    git push -u origin main

If a repository already exists, skip `git init` and `git remote add`, and check its
HISTORY for private files before pushing (`git log --all --name-only`). Ignore rules do
not remove anything already committed. Do not invent or backdate commit history.

## Checklist
- [ ] I compared every requirement with the official PDF
- [ ] Time convention matches the PDF (rerun with `--time-basis utc` if it asks for UTC)
- [ ] I reviewed the flags, plots, missed-fault candidates and maintenance notes
- [ ] flags.csv and report.html come from the same final run
- [ ] Report prints on 1–2 A4 pages and I agree with each statement
- [ ] Visit choice and runner-up comparison are my own judgement
- [ ] DECISIONS.md is in my own words; hand calculation done without AI or code
- [ ] README line 2 and line 3 filled; video link opens for the intended reviewer
- [ ] AI logs are genuine and complete, checked for private content
- [ ] Permission confirmed for flags.csv, report.html, logs and anything shown on video
- [ ] `git ls-files` inspected; check_submission.py passes
- [ ] The submitted ZIP or repository contains no data pack