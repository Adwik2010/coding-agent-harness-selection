"""Perturb the full input to predict.job. Run from extension/ after run.py."""

import sys
import os
import time

for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"
sys.path.insert(0, "code")
from pathlib import Path
from sources import fetch, read, sha
import predict
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
assert sha(out / "PLAN.md") == read(out / "check.json")["plan"]
start = time.perf_counter()
d = pd.read_csv(fetch("hub.csv.gz"), keep_default_na=False, low_memory=False)
d = d[
    (d.benchmark == "deep-swe")
    & (d.effort != "low")
    & ~d.model.str.startswith("ricursiveAI/")
    & d.attempt.ne("")
].copy()
d["y"] = d.verdict.eq("pass").astype(float)


def table(file):
    return pd.read_csv("tables/" + file + ".csv").query("panel=='deep'")


s = table("matched_folds").sort_values("task")
u = table("actions").set_index(["model", "task"])
c = table("selections").set_index(["model", "fold"])
v = table("inner").set_index(["model", "outer", "candidate", "inner"])
t, g, f = (s[i].values for i in ("task", "group", "fold"))
M, H = sorted(d.model.unique()), sorted(d.harness.unique())
p = d[d.task.isin(t)].groupby(["task", "model", "harness"]).y
assert p.size().eq(3).all()
x = p.mean().reindex(pd.MultiIndex.from_product([t, M, H])).values.reshape(len(t), len(M), len(H))
assert x.shape == (107, 6, 29) and np.isfinite(x).all()
cols = "anonymous named equal global vote half ridge_a ridge_n".split()
records = []
for j, m in enumerate(M):
    for k in sorted(set(f)):
        z = x.copy()
        z[f == k, j] = 1 - z[f == k, j]
        assert np.all(z[f == k, j] != x[f == k, j])
        rows, inner, choices = predict.job(("deep", t, g, f, M, H, z, j))
        kept = [r for r in rows if r["fold"] == k]
        win = [r for r in choices if r["fold"] == k]
        assert len(win) == 1 and len(kept) == int((f == k).sum())
        assert all(r[h] == u.loc[(m, r["task"]), h] for r in kept for h in cols)
        assert all(win[0][h] == c.loc[(m, k), h] for h in cols)
        err = []
        for _, _, outer, method, b, val, n in inner:
            if outer != k:
                continue
            w = v.loc[(m, k, method, b)]
            assert w.tasks == n
            err.append(abs(val - w.sum_reward))
        assert len(err) == 125 and max(err) < 1e-10
        records.append(
            [m, k, len(kept) * len(H), len(kept) * len(cols), len(cols), len(err), max(err)]
        )
    print(m, round(time.perf_counter() - start, 1), flush=True)
df = pd.DataFrame(
    records, columns="model fold changed_cells actions choices inner_totals max_error".split()
)
df.to_csv(out / "exclusion.csv", index=False, lineterminator="\n")
print(df.iloc[:, 2:-1].sum(), df.max_error.max())
