"""Matched filter check for both rosters and an integer-safe pair tally."""

from sources import fetch
from panels import load
import pandas as pd
import numpy as np
from transport import covariance_draws, stats, pivot


def run(D, dest="tables"):
    u = pd.read_csv(fetch("hub.csv.gz"), keep_default_na=False, low_memory=False)
    u = u[(u.effort != "low") & (u.attempt != "")].copy()
    u["arm"] = u.harness
    u["y"] = u.verdict.eq("pass").astype(float)
    vec = pd.read_csv("tables/release_tasks.csv")
    out = []
    R = []
    sums = []
    for key, bench in [("deep", "deep-swe"), ("hub_tb", "terminal-bench-2.1")]:
        p = D[key]
        t = vec[(vec.panel == key) & (vec.anyflag == 0)].groupby("task").size()
        tasks = np.array(sorted(t[t == 2].index))
        ix = np.isin(p.t, tasks)
        assert np.all(p.t[ix] == tasks)
        g = p.g[ix]
        ripple = "ricursiveAI/Ripple-65B-Preview"
        other = u[(u.benchmark == bench) & u.task.isin(tasks)]
        arms = other[other.model == ripple].arm.unique()
        t0, Y, M, H = pivot(other[other.arm.isin(arms)])
        assert np.array_equal(t0, tasks)
        for label, y, m in [
            ("primary", p.y[ix], p.m),
            ("matched_arms", Y[:, M != ripple], M[M != ripple]),
            ("ripple", Y, M),
        ]:
            B = []
            A = []
            for j, model in enumerate(m):
                if label == "ripple" and model != ripple:
                    continue
                z, pi = stats(np.delete(y, j, axis=1).mean(1), y[:, j])
                A.append(z.pair_gain.mean())
                B.append(covariance_draws(pi, y[:, j], g, 80213 if key == "deep" else 80214))
            out.append(
                [
                    label,
                    key,
                    len(t0),
                    len(set(g)),
                    np.mean(A),
                    *np.quantile(np.mean(B, 0), [0.025, 0.975]),
                ]
            )
        x = pd.read_csv("tables/binary_arms.csv")
        z = x[x.panel == key].groupby(["first", "second"]).vote.mean()

        counts = np.rint(z * 6 * 3 * len(p.t) * 2).astype(int)
        assert np.allclose(z, counts / (6 * 3 * len(p.t) * 2))
        R.append([key, len(z), (counts > 0).sum(), (counts == 0).sum(), (counts < 0).sum()])
    a = pd.read_csv("tables/partition_targets.csv")
    n = 321
    for s, b in a.groupby("seed"):
        N = {k: int(np.rint(b[k] * n).sum()) for k in ["global", "equal", "anonymous", "named"]}
        assert max(abs(b[k] * n - np.rint(b[k] * n)).max() for k in N) < 1e-9
        sums.append(dict(seed=s, **N))
    for k, z in [
        (
            "common_flags",
            pd.DataFrame(out, columns="roster panel tasks groups mean low high".split()),
        ),
        ("direction_counts", pd.DataFrame(R, columns="panel pairs positive tie negative".split())),
        ("partition_counts", pd.DataFrame(sums)),
    ]:
        z.to_csv(dest + "/" + k + ".csv", index=False, lineterminator="\n", float_format="%.14g")


if __name__ == "__main__":
    run(load())
