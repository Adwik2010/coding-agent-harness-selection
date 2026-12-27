"""Exploratory calibration budgets with common task draws and fixed rules.
No fitting of hyperparameters or threshold search. Unknown model has no test labels.
"""

import pandas as pd
import numpy as np
from panels import load
from account import summary
from pathlib import Path
from sources import fetch

SEED = 332095
S = 128


def cases(D):
    raw = pd.read_csv(fetch("hub.csv.gz"), keep_default_na=False, low_memory=False)
    raw = raw[
        (raw.effort != "low") & (~raw.model.str.startswith("ricursiveAI/")) & (raw.attempt == "1")
    ]
    for key, bench in [("deep", "deep-swe"), ("hub_tb", "terminal-bench-2.1")]:
        p = D[key]
        z = raw[(raw.benchmark == bench) & raw.task.isin(p.t)].sort_values(
            ["task", "model", "harness"]
        )
        sh = p.y.shape
        assert (
            np.array_equal(z.task.unique(), p.t)
            and np.array_equal(z.model.unique(), p.m)
            and np.array_equal(z.harness.unique(), p.h)
        )
        yield (
            p,
            z.verdict.eq("pass").to_numpy(float).reshape(sh),
            z.cost_usd.astype(float).to_numpy().reshape(sh),
        )
    t = pd.read_csv(fetch("tb.csv")).query("paper_design").sort_values(["started_at", "trial_name"])
    p = D["terminal"]
    a = (
        t[t.agent.isin(p.h) & t.model.isin(p.m)]
        .groupby(["task_name", "model", "agent"])
        .reward.first()
    )
    yield p, a.to_numpy().reshape(p.y.shape), None
    p = D["greedy"]
    x = pd.read_csv("../audit/attempts.csv.gz")
    x = x[(x.decoding_setting == "greedy") & (x.run_id == 0) & x.instance_id.isin(p.t)].sort_values(
        ["instance_id", "model", "scaffold"]
    )
    yield p, x.success.to_numpy().reshape(p.y.shape), None


def ties(X):
    x = X.round(11)
    a = x == x.max(-1, keepdims=True)
    return a / a.sum(-1, keepdims=True)


def test(p, calib, prices):
    rng = np.random.default_rng(SEED)
    logs = []
    out = []
    sales = []
    for fold in sorted(set(p.f)):
        tr = np.flatnonzero(p.f != fold)
        te = np.flatnonzero(p.f == fold)
        assert not set(p.g[te]) & set(p.g[tr])

        order = np.array([rng.permutation(tr) for _ in range(S)])
        for m, model in enumerate(p.m):
            X = np.delete(p.y, m, axis=1).mean(1)
            prior = X[tr].mean(0)
            assert len(tr) >= 32
            for n in [0, 1, 4, 16, 32, "all", "full"]:
                if n == "full":
                    count = len(tr)
                    idx = order[:1, :]
                    obs = p.y[idx, m].sum(1)
                    spent = np.nan if prices is None else p.cost["usd"][tr, m].sum() * 3
                    trials = count * len(p.h) * 3 if prices is not None else np.nan
                else:
                    count = len(tr) if n == "all" else n
                    idx = order[:, :count]
                    obs = calib[idx, m].sum(1)
                    spent = np.nan if prices is None else prices[idx, m].sum((1, 2)).mean()
                    trials = count * len(p.h)
                ref = obs / max(count, 1)
                borrow = (obs + 4 * prior) / (count + 4)
                prior_mix = ties(borrow)
                deploy = ties(borrow[:, None, :] + 0.5 * (X[te] - prior)[None, :, :]).mean(0)
                policies = dict(
                    target=ties(ref).mean(0),
                    pooled=prior_mix.mean(0),
                    local=deploy,
                    donor=ties(prior),
                    vote=ties(X[te]),
                )

                Y = p.y[te, m]
                cost = None if prices is None else p.cost["usd"][te, m]
                Z = {}
                for k, a in policies.items():
                    assert np.allclose(a.sum(-1), 1)
                    Z[k] = (a * Y).sum(1)
                    if cost is not None:
                        Z[k + "_usd"] = (a * cost).sum(1)
                Z.update(
                    borrow=Z["pooled"] - Z["target"],
                    increment=Z["local"] - Z["pooled"],
                    net=Z["local"] - Z["target"],
                )
                out.append(
                    pd.DataFrame(Z).assign(
                        panel=p.key,
                        task=p.t[te],
                        group=p.g[te],
                        model=model,
                        fold=fold,
                        budget=str(n),
                    )
                )
                logs.append([p.key, fold, model, n, count, trials, spent])
                if n not in ["all", "full"]:
                    matrix = ties(borrow[:, None, :] + 0.5 * (X[te] - prior)[None, :, :])
                    vv = (matrix * Y[None, :, :]).sum(2).sum(1)
                    s0 = prior_mix @ Y.sum(0)
                    s1 = ties(ref) @ Y.sum(0)
                    sales.append(
                        pd.DataFrame(
                            dict(
                                panel=p.key,
                                budget=n,
                                seed=np.arange(S),
                                local=vv,
                                pooled=s0,
                                target=s1,
                                rows=len(te),
                            )
                        )
                    )
    return pd.concat(out), logs, pd.concat(sales)


def run(D, dest="tables"):
    U = []
    C = []
    B = []
    T = []
    for p, c, prices in cases(D):
        u, cost, s = test(p, c, prices)
        U.append(u)
        C += cost
        B.append(s)
        for n, x in u.groupby("budget"):
            m = x.drop(columns="panel task group model fold budget".split())
            tab, _ = summary(x.group, m, m.columns)
            T.append(tab.assign(panel=p.key, budget=n))
    draws = pd.concat(B).groupby(["panel", "budget", "seed"]).sum().reset_index()
    for q in ["local", "pooled", "target"]:
        draws[q] /= draws.rows
    for name, obj in [
        ("units", pd.concat(U)),
        ("summary", pd.concat(T)),
        (
            "spending",
            pd.DataFrame(C, columns="panel fold model budget count trials dollars".split()),
        ),
        ("samples", draws),
    ]:
        obj.to_csv(
            Path(dest) / ("calibration_" + name + ".csv"),
            index=False,
            float_format="%.14g",
            lineterminator="\n",
        )


if __name__ == "__main__":
    run(load())
