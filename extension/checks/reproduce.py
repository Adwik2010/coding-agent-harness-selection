"""From extension/ after run.py. Recreate and compare all numerical follow-ups."""

import hashlib
import os
import sys
import subprocess
import time
from pathlib import Path

for key in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "ARROW_NUM_THREADS",
]:
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("X_DATA", str(Path("external_inputs").absolute()))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


t = time.perf_counter()
home = Path("checks")
before = {p: digest(p) for p in home.glob("*.csv")}
for s in [
    "code/explore",
    "checks/liu",
    "checks/liu_auditor",
    "checks/raw_replay",
    "checks/matched",
    "checks/robustness",
    "checks/influence",
    "checks/exclusion",
]:
    print(s, flush=True)
    subprocess.run([sys.executable, "-B", s + ".py"], check=True)
change = [str(p) for p in before if before[p] != digest(p)]
print(
    "Compared",
    len(before),
    "CSV files in",
    round(time.perf_counter() - t, 1),
    "seconds. Differences",
    change,
)
assert not change
