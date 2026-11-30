import sys, pathlib; r = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(r), str(r / "tests")]
