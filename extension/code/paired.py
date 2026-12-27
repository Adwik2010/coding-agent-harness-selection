"""Post-review linkage of the pair statistic to a deployable decision.
All unordered pairs and deterministic splits. No tuning, no subset selection.
"""

import numpy as np
import pandas as pd
from panels import load
from account import summary
from transport import stats, covariance_draws
from pathlib import Path


def score(x, v):
    return np.einsum("np,np->n", x, v) / x.shape[1]


def ridge(x, z, tr, te):
    a = x[tr].swapaxes(0, 1)
    b = x[te].swapaxes(0, 1)
    xx = a.mean(1, keepdims=True)
    std = a.std(1, keepdims=True)
    std[std < 1.0e-10] = 1
    u = (a - xx) / std
    v = (b - xx) / std
    y = z[tr].T
    mid = y.mean(1, keepdims=True)
    beta = np.linalg.solve(
        u.swapaxes(-2, -1) @ u + 10 * np.eye(x.shape[2]), u.swapaxes(-2, -1) @ (y - mid)[:, :, None]
    )
    return ((v @ beta)[:, :, 0] + mid).T


def bin_choice(z):
    return np.where(z.round(12) > 0, 1.0, np.where(z.round(12) < 0, 0.0, 0.5))


def compute(p):
    a, b = np.triu_indices(len(p.h), 1)
    v = []
    rows = []
    for j, m in enumerate(p.m):
        donors = np.delete(p.y, j, axis=1)

        d = (donors[:, :, a] - donors[:, :, b]).transpose(0, 2, 1)
        mean = d.mean(2)
        base = (donors[:, :, a] + donors[:, :, b]).transpose(0, 2, 1) / 2

        first = np.take_along_axis(d, np.argmax(np.abs(d) > 1.0e-12, axis=-1)[..., None], axis=-1)[
            :, :, 0
        ]
        s = np.where(np.abs(mean) > 1.0e-12, np.sign(mean), np.sign(first))
        x = np.concatenate([base, base**2, np.abs(d), s[:, :, None] * d], axis=2)
        w = np.concatenate([x, d], axis=2)
        y = p.y[:, j]
        gap = y[:, a] - y[:, b]
        C = {k: np.zeros_like(mean) for k in ["global", "half", "anonymous", "named"]}
        C["vote"] = bin_choice(mean)
        for f in np.unique(p.f):
            tr = p.f != f
            te = ~tr
            C["global"][te] = bin_choice(gap[tr].mean(0))
            C["half"][te] = bin_choice(gap[tr].mean(0) + 0.5 * (mean[te] - mean[tr].mean(0)))
            for key, features in [("anonymous", x), ("named", w)]:
                C[key][te] = bin_choice(ridge(features, gap, tr, te))
        v0 = C["global"]
        r = {"global_value": y[:, b].mean(1) + score(v0, gap)}
        for k, pr in C.items():
            r[k + "_total"] = score(pr - v0, gap)
            r[k + "_targeting"] = score(pr - pr.mean(0), gap)
            r[k + "_mix"] = r[k + "_total"] - r[k + "_targeting"]
            if "usd" in p.cost:
                usd = p.cost["usd"][:, j]
                r[k + "_usd"] = usd[:, b].mean(1) + score(pr, usd[:, a] - usd[:, b])
        r["labels"] = score(C["named"] - C["anonymous"], gap)
        v.append(pd.DataFrame(r).assign(task=p.t, group=p.g, model=m, panel=p.key))
        for z, (aa, bb) in enumerate(zip(a, b)):
            row = dict(panel=p.key, model=m, first=p.h[aa], second=p.h[bb])
            for k, pr in C.items():
                row[k] = ((pr[:, z] - v0[:, z]) * gap[:, z]).mean()
            row["labels"] = row["named"] - row["anonymous"]
            rows.append(row)
    data = pd.concat(v)
    fields = list(r)
    tb, _ = summary(data.group, data[fields], fields)
    return data, tb.assign(panel=p.key, pairs=len(a)), pd.DataFrame(rows)


def cross_archive(D):

    hub = D["hub_tb"]
    ht = D["ht_tb2"]
    t = np.intersect1d(hub.t, ht.t)
    assert len(t) == 30
    out = []
    matches = []
    for source, target in [(hub, ht), (ht, hub)]:

        def ix(p):
            arms = ["cc", "codex", "pi"] if p.key == "ht_tb2" else ["claude-code", "codex", "pi"]
            return np.searchsorted(p.t, t), np.array([list(p.h).index(a) for a in arms])

        sx, sa = ix(source)
        tx, ta = ix(target)
        g = target.g[tx]
        assert np.array_equal(g, source.g[sx])
        d0 = source.y[sx][:, :, sa]
        for condition in ["other_archive", "within_archive"]:
            values = []
            draws = []
            for j, m in enumerate(target.m):
                z = target.y[tx, j][:, ta]
                d = (
                    d0.mean(1)
                    if condition == "other_archive"
                    else np.delete(target.y[tx][:, :, ta], j, axis=1).mean(1)
                )
                score0, w = stats(d, z)
                values.append(score0.pair_gain.mean())
                draws.append(covariance_draws(w, z, g, 80213))
                matches.append([target.key, condition, m, score0.pair_gain.mean()])
            out.append(
                [
                    target.key,
                    condition,
                    len(t),
                    len(set(g)),
                    len(target.m),
                    np.mean(values),
                    *np.quantile(np.mean(draws, 0), [0.025, 0.975]),
                ]
            )
    return pd.DataFrame(
        out, columns="target source n groups models estimate low high".split()
    ), pd.DataFrame(matches, columns="target source model estimate".split())


def run(D, dest="tables"):
    A = []
    B = []
    C = []
    T = pd.read_csv("tables/transport.csv").set_index("panel")
    for key in (
        "deep",
        "hub_tb",
        "terminal",
        "greedy",
        "recommended",
        "live",
        "pair",
        "ht_swe",
        "ht_tb2",
        "ht_tb4",
        "ht_science",
    ):
        a, b, c = compute(D[key])
        assert abs(a.vote_targeting.mean() - T.loc[key, "pair"]) < 1e-12
        A.append(a)
        B.append(b)
        C.append(c)
    k, l = cross_archive(D)
    for name, obj in [
        ("units", pd.concat(A)),
        ("summary", pd.concat(B)),
        ("arms", pd.concat(C)),
        ("external", k),
        ("external_models", l),
    ]:
        obj.to_csv(
            Path(dest) / ("binary_" + name + ".csv"),
            index=False,
            float_format="%.14g",
            lineterminator="\n",
        )


if __name__ == "__main__":
    run(load())
