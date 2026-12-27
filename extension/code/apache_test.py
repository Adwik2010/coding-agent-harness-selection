"""Cross-team check of the pair and fixed shortlist rules on the Apache Maka reports."""

import numpy as np
import pandas as pd
from pathlib import Path
from sources import fetch, sha, read, save, utc, REF
from panels import load
from transport import covariance_draws
from account import summary

ARM9 = {
    "codex": 73,
    "maka": 69,
    "pi": 66,
    "dsh": 65,
    "zcode": 63,
    "reasonix": 60,
    "opencode": 58,
    "kimi-code": 53,
    "claude-code": 49,
}
ARM4 = {"codex": 70, "maka": 65, "claude-code": 57, "reasonix": 55}


def get_raw(C):
    plan = read(C / "third.json")
    assert sha(C / "independent_target.md") == plan["protocol"]
    assert sha("tables/matched_folds.csv") == plan["folds"]
    assert sha(fetch("hub.csv.gz")) == plan["board"]
    out = {}
    for k, totals in [("nine", ARM9), ("four", ARM4)]:
        name = "maka_" + k + ".csv"
        src = read(C / "maka_sources.json")[name]
        REF[name] = (src["url"], src["license"])
        p = fetch(name)
        assert sha(p) == src["sha256"]
        q = pd.read_csv(p).rename(columns={"task_id": "task"}).set_index("task")
        assert q.index.is_unique and len(q) == 89
        v = q[list(totals)].map({"pass": 1.0, "passed": 1.0, "fail": 0.0, "failed": 0.0}.get)
        assert v.sum(axis=0).to_dict() == totals
        assert v.isna().sum().sum() == (3 if k == "four" else 0)
        if k == "four":
            assert q.reasonix.eq("unscored").sum() == 3
        out[k] = v.rename(columns={"dsh": "deepseek-harness"})
    return out


def make(test, task, groups, folds, arms, donors, train):

    x = donors.mean(1)
    plan = []
    a, b = np.triu_indices(len(arms), 1)
    for f in sorted(set(folds)):
        keep = folds != f
        mu = train(keep)
        assert mu.shape == (len(arms),)
        fav = np.argsort(-mu.round(12), kind="stable")
        shortlist = fav[:5]
        pair_ref = (1 + np.sign((mu[a] - mu[b]).round(12))) / 2
        for i in np.flatnonzero(~keep):
            pair_vote = (1 + np.sign((x[i, a] - x[i, b]).round(12))) / 2
            half = mu + 0.5 * (x[i] - x[keep].mean(0))
            selected = sorted(shortlist, key=lambda j: (-round(half[j], 12), arms[j]))[0]
            top = x[i].round(12) == x[i].round(12).max()
            pi = top / top.sum()
            for j, arm in enumerate(arms):
                P = (pair_vote[a == j].sum() + (1 - pair_vote[b == j]).sum()) / len(a)
                R = (pair_ref[a == j].sum() + (1 - pair_ref[b == j]).sum()) / len(a)
                plan.append(
                    [
                        test,
                        task[i],
                        groups[i],
                        f,
                        arm,
                        donors.shape[1],
                        P,
                        R,
                        int(j == fav[0]),
                        int(j == selected),
                        pi[j],
                        int(j in shortlist),
                    ]
                )
    return pd.DataFrame(
        plan,
        columns="test task group fold arm donors vote paired_favorite global_fixed top5 maximum shortlisted".split(),
    )


def run(D, C=Path("controls"), O=Path("tables")):
    board = D["hub_tb"]
    a = get_raw(C)
    mappings = {
        "primary": ("nine", None, False),
        "four": ("four", None, False),
        "without_DSH": ("nine", "remove", False),
        "all_donors": ("nine", None, True),
        "same_three": ("nine", "three", False),
    }
    mappings["four_zero"] = ("four", None, False)
    plans = []
    response = {}
    groups = {}
    for test, (file, mode, all6) in mappings.items():
        choices = set(a["four" if mode == "three" else file].columns) - {"maka"}
        if mode == "remove":
            choices.remove("deepseek-harness")
        arms = sorted(choices)
        assert set(arms).issubset(set(board.h))
        models = [j for j, v in enumerate(board.m) if all6 or "deepseek" not in v.lower()]
        X = board.y[:, models][:, :, np.searchsorted(board.h, arms)]
        full = a[file].loc[board.t, arms]
        if test == "four_zero":
            full = full.fillna(0.0)
        ok = full.notna().all(axis=1).to_numpy()
        T = full.loc[ok]

        def train(keep):
            return T.loc[keep].mean(axis=0).to_numpy()

        groups[test] = board.g[ok]
        R = make(test, board.t[ok], board.g[ok], board.f[ok], arms, X[ok], train)
        plans.append(R)
        response[test] = T
    P = pd.concat(plans)
    p = O / "apache_actions.csv"
    P.to_csv(p, index=False, lineterminator="\n", float_format="%.17g")
    save(O / "apache_predict.json", dict(utc=utc(), sha256=sha(p), plan=sha(C / "third.json")))
    assert sha(p) == read(O / "apache_predict.json")["sha256"]
    results = []
    dec = []
    for test, w in pd.read_csv(p).groupby("test"):
        T = response[test]

        def get(k):
            x = w.pivot(index="task", columns="arm", values=k).loc[T.index, T.columns].to_numpy()
            assert np.allclose(x.sum(1), 1)
            return x

        y = T.to_numpy()
        v = {
            k: (y * get(k)).sum(1)
            for k in ["vote", "paired_favorite", "global_fixed", "top5", "maximum"]
        }
        v["vs_pair"] = v["vote"] - v["paired_favorite"]
        v["vs_global"] = v["vote"] - v["global_fixed"]
        v["adopt"] = v["top5"] - v["global_fixed"]
        v["maximum_gain"] = v["maximum"] - v["global_fixed"]
        v["targeting"] = v["vote"] - y @ get("vote").mean(0)
        v["shuffle_vs_pair"] = v["vs_pair"] - v["targeting"]
        frame = pd.DataFrame(v)
        g = groups[test]
        q, all_draws = summary(g, frame, list(frame))
        draws = covariance_draws(get("vote"), y, g, 80213)
        selector = q.metric == "targeting"
        q.loc[selector, ["low", "high"]] = np.quantile(draws, [0.025, 0.975])
        q.loc[q.metric == "shuffle_vs_pair", ["low", "high"]] = np.quantile(
            all_draws.vs_pair.to_numpy() - draws, [0.025, 0.975]
        )

        pi = get("vote")

        def agg(w):
            w = w / w.sum()
            P = w @ v["vote"] - (w @ pi) @ (w @ y)
            return P, w @ v["vs_pair"] - P

        _, ix, n = np.unique(g, return_inverse=True, return_counts=True)
        equal = agg(1.0 / n[ix])
        deleted = np.array([agg((ix != j).astype(float)) for j in range(len(n))])
        for j, metric in enumerate(["targeting", "shuffle_vs_pair"]):
            q.loc[q.metric == metric, ["equal_group", "delete_min", "delete_max"]] = [
                equal[j],
                deleted[:, j].min(),
                deleted[:, j].max(),
            ]
        results.append(q.assign(test=test, tasks=len(y), arms=y.shape[1], groups=len(set(g))))
        dec.append(frame.assign(test=test, task=T.index, group=g))
    out = pd.concat(results)
    out.to_csv(O / "apache.csv", index=False, lineterminator="\n", float_format="%.14g")
    pd.concat(dec).to_csv(
        O / "apache_units.csv", index=False, lineterminator="\n", float_format="%.14g"
    )
    print(
        out.query("test=='primary'")[["metric", "mean", "low", "high"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(load())
