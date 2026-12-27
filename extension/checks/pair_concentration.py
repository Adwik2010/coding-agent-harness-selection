"""Post hoc two-target influence check, run inside extension/ with the main source cache."""

import os

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"
import pandas as pd
import numpy as np
import itertools
import hashlib
import json
from pathlib import Path

p = Path(os.getenv("X_DATA", "external_inputs")) / "hub.csv.gz"
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == json.load(open("sources.json"))["hub.csv.gz"]["sha256"]
)
o = Path(__file__).resolve().parent
x = pd.read_csv(p, keep_default_na=False, low_memory=False)
z = pd.read_csv("tables/matched_folds.csv").query("panel=='hub_tb'").sort_values("task")
x = x[
    (x.effort != "low")
    & ~x.model.str.startswith("ricursiveAI/")
    & x.attempt.ne("")
    & x.benchmark.eq("terminal-bench-2.1")
    & x.task.isin(z.task)
]
T = z.task.to_list()
M = sorted(x.model.unique())
H = sorted(x.harness.unique())
x = x.assign(y=(x.verdict == "pass").astype(int)).groupby(["task", "model", "harness"]).y
assert len(T) == 86 and len(M) == 6 and len(H) == 29 and x.size().eq(3).all()
Y = x.sum().reindex(pd.MultiIndex.from_product([T, M, H])).to_numpy().reshape(86, 6, 29)
h, k = np.triu_indices(29, k=1)
f = z.fold.to_numpy()
W = pd.get_dummies(z.group).to_numpy(dtype=float)
D = np.random.default_rng(82601).multinomial(16, [1 / 16] * 16, size=10000) @ W.T
D /= D.sum(1)[:, None]
R = []


def compute(omit, both):
    mask = [j for j in range(6) if j not in omit]
    G = []
    P = []
    B = []
    for j in mask:
        i = [m for m in (mask if both else range(6)) if m != j]
        q = Y[:, i].sum(1)
        vote = (np.sign(q[:, h] - q[:, k]) + 1) / 2
        diff = Y[:, j][:, h] - Y[:, j][:, k]
        fav = np.zeros_like(vote)
        for a in set(f):
            fav[f == a] = (np.sign(diff[f != a].sum(0)) + 1) / 2
        G.append(((vote - fav) * diff / 3).mean(0))
        P.append(((vote - vote.mean(0)) * diff / 3).mean(0))
        B.append(((vote - fav) * diff / 3).mean(1))
    g = np.mean(G, axis=0)
    u = np.mean(P, axis=0)
    lo, hi = np.quantile(D @ np.mean(B, axis=0), [0.025, 0.975])
    b = [(u > t + 1e-10) & (g < -t - 1e-10) for t in [0, 0.01, 0.02]]
    R.append(
        [
            "+".join(M[j] for j in omit),
            both,
            len(mask),
            u.mean(),
            g.mean(),
            lo,
            hi,
            *[int(t.sum()) for t in b],
            g[b[0]].mean(),
        ]
    )


compute([], False)
for ij in itertools.combinations(range(6), 2):
    compute(ij, False)
    compute(ij, True)
a = pd.DataFrame(
    R,
    columns="excluded remove_donors targets targeting gain low high reversed above1 above2 subset_gain".split(),
)
assert a.iloc[0].reversed == 238 and abs(a.iloc[0].gain + 0.008508515675717107) < 1e-10
a.to_csv(o / "pair_concentration.csv", index=False, lineterminator="\n", float_format="%.14g")
print(
    a[
        (a.excluded.str.contains("flint") & a.excluded.str.contains("Inkling")) | (a.targets == 6)
    ].to_string(index=False)
)
print(a.groupby("remove_donors").gain.agg(["min", "max"]))
