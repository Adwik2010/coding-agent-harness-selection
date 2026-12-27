"""Averaged pair gains, stable heterogeneity and cross-model agreement.
The bootstrap centers arm differences again within each resampled panel."""

import pandas as pd
import numpy as np
from panels import load, emit
from sources import fetch


def center(y):
    return y - y.mean(axis=2, keepdims=True)


def dot_per_sample(x, y, W):

    n = x.shape[0]
    L = x.reshape(n, -1)
    R = y.reshape(n, -1)
    return (W @ (L * R).mean(1)) - ((W @ L) * (W @ R)).mean(1)


def estimates(y, A, B, W):
    x = center(y)
    donor = (x.sum(1, keepdims=True) - x) / (y.shape[1] - 1)
    H = dot_per_sample(center(A), center(B), W)
    G = dot_per_sample(x, donor, W)

    return np.stack([H, G, H - G, G * y.shape[2] / (y.shape[2] - 1)], 1)


def run(D):
    tr = pd.read_csv("tables/transport.csv").set_index("panel")
    rows = []
    position = []
    z = pd.read_csv(fetch("hub.csv.gz"), keep_default_na=False, low_memory=False)
    z = z[(z.effort != "low") & (~z.model.str.startswith("ricursiveAI/")) & (z.attempt != "")]
    for k in ["deep", "hub_tb", "terminal", "greedy", "recommended", "ht_swe", "ht_tb2"]:
        p = D[k]
        n = len(p.t)
        one = np.ones((1, n)) / n
        labels, ix = np.unique(p.g, return_inverse=True)
        w = np.random.default_rng(80213).multinomial(
            len(labels), np.ones(len(labels)) / len(labels), size=10000
        )[:, ix]
        W = w / w.sum(1, keepdims=True)
        A = p.halves[..., 0]
        B = p.halves[..., 1]
        est = estimates(p.y, A, B, one)[0]
        checks = [tr.loc[k, "stable"], tr.loc[k, "cross"], tr.loc[k, "soft"]]
        assert np.max(np.abs(est[[0, 1, 3]] - checks)) < 1e-11
        boot = estimates(p.y, A, B, W)
        for tag, x, r in zip(["stable", "cross", "specific", "linear_gain"], est, boot.T):
            rows.append([k, tag, x, *np.quantile(r, [0.025, 0.975])])
        if k in ["deep", "hub_tb"]:
            df = z[z.benchmark == ("deep-swe" if k == "deep" else "terminal-bench-2.1")]
            R = (
                df[df.task.isin(p.t)]
                .sort_values(["task", "model", "harness", "attempt"])
                .verdict.eq("pass")
                .to_numpy(float)
                .reshape(n, 6, 29, 3)
            )
            assert np.allclose(R.mean(-1), p.y)
            for j in range(3):
                Y = R[..., j]
                U = np.delete(R, j, axis=3).mean(3)
                cross = dot_per_sample(center(Y), center((U.sum(1, keepdims=True) - U) / 5), one)[0]
                h = dot_per_sample(center(Y), center(U), one)[0]
                position.append([k, j + 1, h, cross])
    emit(pd.DataFrame(rows, columns=["panel", "quantity", "mean", "low", "high"]), "alignment.csv")
    emit(pd.DataFrame(position, columns=["panel", "position", "stable", "cross"]), "position.csv")


if __name__ == "__main__":
    run(load())
