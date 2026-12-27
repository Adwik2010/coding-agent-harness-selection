"""Remove board-informed Oppi before training and repeat the full nested menu comparison."""

import os
import sys
import time

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[k] = "1"
sys.path.insert(0, "code")
from pathlib import Path
from sources import fetch
import predict
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent


def write(x, name):
    x.to_csv(out / (name + ".csv"), index=False, float_format="%.14g", lineterminator="\n")


def panel(k, name):
    z = pd.read_csv("tables/matched_folds.csv").query("panel==@k").sort_values("task")
    t, g, f = [z[i].values for i in ("task", "group", "fold")]
    M = sorted(d.model.unique())
    H = sorted(set(d.harness) - {"oppi"})
    e = d[(d.benchmark == name) & d.task.isin(t) & (d.harness != "oppi")]
    u = e.groupby(["task", "model", "harness"]).y
    assert u.size().eq(3).all() and len(H) == 28
    a = u.mean().reindex(pd.MultiIndex.from_product([t, M, H])).values.reshape(len(t), 6, 28)
    assert np.isfinite(a).all()
    policy = []
    cv = []
    selected = []
    for i, m in enumerate(M):
        r, v, w = predict.job((k, t, g, f, M, H, a, i))
        policy += r
        cv += v
        selected += w
    pr = pd.DataFrame(policy).sort_values(["model", "task"]).reset_index(drop=True)
    write(pr, "without_oppi_" + k)
    write(
        pd.DataFrame(cv, columns="panel model outer candidate inner sum_reward tasks".split()),
        "cv_" + k,
    )
    write(pd.DataFrame(selected), "selected_" + k)
    for h in "named anonymous global equal half vote".split():
        pr[h] = [
            a[j, i, H.index(arm)]
            for i in range(6)
            for j, arm in enumerate(pr[h].to_numpy().reshape(6, -1)[i])
        ]
    assert all(pr.task.values == np.tile(t, 6))
    pr["primary"] = pr.named - pr.anonymous
    pr["vs_global"] = pr.named - pr["global"]
    pr["equal_vs_global"] = pr.equal - pr["global"]
    v = pr.groupby("task").mean(numeric_only=True).drop(columns=["fold"])
    B = pd.get_dummies(g).values.astype(float)
    q = B.shape[1]
    W = np.random.default_rng(82601).multinomial(q, [1 / q] * q, size=10000) @ B.T
    V = W @ v.values / W.sum(1, keepdims=True)
    for h, mean, lo, hi in zip(v.columns, v.mean(), *np.quantile(V, [0.025, 0.975], axis=0)):
        rows.append((k, h, mean, lo, hi))


start = time.perf_counter()
d = pd.read_csv(fetch("hub.csv.gz"), keep_default_na=False, low_memory=False)
d = d[(d.effort != "low") & ~d.model.str.startswith("ricursiveAI/") & d.attempt.ne("")].copy()
d["y"] = d.verdict.eq("pass").astype(float)
rows = []
for k, n in [("deep", "deep-swe"), ("hub_tb", "terminal-bench-2.1")]:
    panel(k, n)
    print(k, round(time.perf_counter() - start, 1), flush=True)
write(pd.DataFrame(rows, columns="panel metric value low high".split()), "no_oppi")
e = pd.read_csv("tables/explorer.csv")
e["targeting"] = e.rate - e.shuffled
e["deployment"] = e.rate - e.favorite
a = e.groupby(["panel", "first", "second"])[["targeting", "deployment"]].mean().reset_index()
a["reversal"] = (a.targeting > 1e-9) & (a.deployment < -1.0e-9)
write(a, "reversals")
b = e.groupby(["panel", "model"])[["targeting", "deployment"]].mean().reset_index()
write(b, "reversals_models")
print(a.groupby("panel").reversal.sum())
