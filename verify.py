"""Run every claim that has a command and compare the last number it prints with the number in the README or log."""
import re
import subprocess
import sys

import pandas as pd

claims, failed = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "claims.csv", dtype=str).fillna(""), 0
for c in claims[claims.command != ""].itertuples():
    run = subprocess.run(c.command, shell=True, capture_output=True, text=True)
    numbers = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", run.stdout)
    ok = run.returncode == 0 and bool(numbers) and abs(float(numbers[-1]) - float(c.reported)) <= float(c.tolerance)
    failed += not ok
    found = "an error" if run.returncode else numbers[-1] if numbers else "no number"
    print("PASS" if ok else "FAIL", c.id, c.claim, "| reported", c.reported, "| found", found, flush=True)
words = claims[claims.command == ""]
open_ = words[~words.status.isin(["passed", "not confirmed"])]
print(f"{failed} failed. Still to be checked: {', '.join(open_.id) or 'none'}. "
      f"Not confirmed, label in the text: {', '.join(words.id[words.status == 'not confirmed']) or 'none'}")
sys.exit(bool(failed or len(open_)))
