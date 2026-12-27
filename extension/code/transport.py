"""Fixed pairwise policies and unseen target check. No estimation of model parameters."""

from sources import fetch, save, sha, read
from panels import load, emit, O
from groups import mapping
from account import summary
import pandas as pd
import numpy as np
from itertools import combinations


def stats(x, y):
    n, k = x.shape
    above = np.sign((x[:, :, None] - x[:, None, :]).round(12)).sum(2)
    pair = 1 / k + above / (k * (k - 1))
    soft = 1 / k + (x - x.mean(1, keepdims=True)) / (k - 1)
    w = x.round(12) == x.round(12).max(1, keepdims=True)
    top = w / w.sum(1, keepdims=True)
    z = {"uniform": y.mean(1)}
    bands = np.minimum(4, np.floor(x.mean(1).round(12) * 5)).astype(int)
    for label, p in [("pair", pair), ("soft", soft), ("max", top)]:
        assert p.min() >= -1e-10 and np.allclose(p.sum(1), 1)
        q = p.mean(0)
        ref = np.zeros_like(p)
        for b in np.unique(bands):
            ref[bands == b] = p[bands == b].mean(0)
        z[label + "_value"] = (p * y).sum(1)
        z[label + "_random"] = y @ q
        z[label + "_gain"] = ((p - q) * y).sum(1)
        z[label + "_within"] = ((p - ref) * y).sum(1)
        z[label + "_center"] = ((p - q) * (y - y.mean(0))).sum(1)
    return pd.DataFrame(z), pair


def covariance_draws(x, y, g, seed):

    group, ix = np.unique(g, return_inverse=True)
    w = np.random.default_rng(seed).multinomial(
        len(group), np.ones(len(group)) / len(group), size=10000
    )
    mass = w[:, ix]
    mass = mass / mass.sum(1)[:, None]
    return mass @ (x * y).sum(1) - ((mass @ x) * (mass @ y)).sum(1)


def calc(key, t, g, y, m, h, special=None, halves=None, seed=80213):
    T = []
    draws = []
    log = []
    for j in range(len(m)):
        if special is not None and m[j] != special:
            continue
        Z = y[:, j]
        d = np.delete(y, j, axis=1).mean(1)
        z, pair = stats(d, Z)
        if halves is not None:
            A = halves[:, j, :, 0]
            B = halves[:, j, :, 1]

            def centered(x):
                return x - x.mean(1)[:, None] - x.mean(0) + x.mean()

            z["stable"] = np.mean(centered(A) * centered(B), axis=1)
            z["cross"] = np.mean(centered(d) * centered(Z), axis=1)
            assert np.allclose(z["soft_gain"].mean(), len(h) / (len(h) - 1) * z["cross"].mean())
        draws.append(covariance_draws(pair, Z, g, seed))
        T.append(z)
        log.append(
            [
                key,
                m[j],
                len(t),
                len(h),
                z.pair_gain.mean(),
                z.pair_within.mean(),
                z.soft_gain.mean(),
                z.max_gain.mean(),
                ";".join(h),
            ]
        )
    assert T and len(t) == len(set(t))
    return sum(T) / len(T), np.mean(draws, 0), log


def pivot(a):
    t = np.array(sorted(a.task.unique()))
    m = np.array(sorted(a.model.unique()))
    h = np.array(sorted(a.arm.unique()))
    b = a.groupby(["task", "model", "arm"]).y.mean().reindex(pd.MultiIndex.from_product([t, m, h]))
    Y = b.to_numpy().reshape(len(t), len(m), len(h))
    keep = np.isfinite(Y).all((1, 2))
    assert Y[keep].min() >= 0 and Y[keep].max() <= 1
    return t[keep], Y[keep], m, h


def board():
    u = pd.read_csv(
        fetch("hub.csv.gz"),
        keep_default_na=False,
        usecols=["model", "task", "harness", "attempt", "effort", "benchmark", "verdict"],
    )
    u = u[u.attempt != ""].rename(columns={"harness": "arm"}).copy()
    u["y"] = u.verdict.eq("pass").astype(float)
    deep, cats = mapping()
    ripple = "ricursiveAI/Ripple-65B-Preview"
    for k, tags in [("deep-swe", deep), ("terminal-bench-2.1", cats)]:
        b = u[u.benchmark == k]
        high = b[(b.model != ripple) & (b.effort != "low")]
        for target in [ripple] + sorted(b[b.effort == "low"].model.unique()):
            if target == ripple:
                data = b[b.model == ripple]
                other = high[high.arm.isin(data.arm)]
                short = "ripple"
            else:
                data = b[(b.model == target) & (b.effort == "low")]
                other = high[high.model != target]
                short = target.split("/")[0] + "_low"
            key = short + ("_deep" if k == "deep-swe" else "_tb")
            t, Y, m, h = pivot(pd.concat([data, other]))
            g = np.array([tags[q] for q in t])
            assert len(t) == (108 if k == "deep-swe" else 87)
            yield (
                key,
                t,
                g,
                calc(key, t, g, Y, m, h, target, seed=80213 if k == "deep-swe" else 80214),
            )


def extra():
    a = pd.read_csv(fetch("li.tsv"), sep="\t").rename(
        columns={"reward": "y", "task_id": "task", "harness": "arm"}
    )
    a = a[a.arm.isin(["DSH", "OpenHands", "openJiuwen", "PI"])]
    assert not a.duplicated(["task", "benchmark", "arm", "model"]).any()
    for bn, b in a.groupby("benchmark"):
        for yes, d in [("", b), ("_verified", b[b.reward_status == "verified"])]:
            k = "Li_" + bn + yes
            t, Y, m, h = pivot(d)
            assert len(m) == 5 and len(h) == 4

            yield k, t, t, calc(k, t, t, Y, m, h)
    a = pd.read_csv(fetch("hm.csv"), dtype={"query_id": str}).rename(
        columns={"acc": "y", "query_id": "task", "harness": "arm"}
    )
    assert not a.duplicated(["task", "benchmark", "arm", "model"]).any()
    for bn, b in a.groupby("benchmark"):
        key = "HM_" + bn
        evidence = []
        D = []
        notes = []
        for h1, h2 in combinations(sorted(b.arm.unique()), 2):
            match = set(b[b.arm == h1].model) & set(b[b.arm == h2].model)
            if len(match) < 3:
                continue
            t, Y, m, h = pivot(b[b.arm.isin([h1, h2]) & b.model.isin(match)])
            assert len(t) == b.task.nunique()
            z, w, n = calc(key, t, t, Y, m, h)
            evidence.append(z)
            D.append(w)
            notes += n
        if evidence:
            yield key, t, t, (sum(evidence) / len(evidence), np.mean(D, axis=0), notes)


def run(D):
    for f, h in read("controls/second.json")["sha256"].items():
        assert sha(f) == h, f
    log = []
    trials = []
    main = []
    allrows = []
    pairs = {}

    def add(key, t, g, result):
        z, w, n = result
        log.extend(n)
        trials.append(z.assign(panel=key, task=t, group=g))
        pairs[key] = w
        tb, _ = summary(g, z, z.columns)
        lo, hi = np.quantile(w, [0.025, 0.975])
        main.append(
            [
                key,
                len(t),
                len(set(g)),
                len(set(s[-1] for s in n)),
                len(n),
                z.pair_gain.mean(),
                lo,
                hi,
                z.pair_within.mean(),
                z.soft_gain.mean(),
                z.max_gain.mean(),
                z.get("stable", pd.Series([np.nan])).mean(),
                z.get("cross", pd.Series([np.nan])).mean(),
            ]
        )
        allrows.append(tb.assign(panel=key))

    for p in D.values():
        add(p.key, p.t, p.g, calc(p.key, p.t, p.g, p.y, p.m, p.h, halves=p.halves))
    for item in board():
        add(*item)
    for item in extra():
        add(*item)
    df = pd.DataFrame(
        main,
        columns="panel tasks groups menus target_menus pair lo hi within soft top stable cross".split(),
    )
    emit(df, "transport.csv")
    emit(
        pd.DataFrame(log, columns="panel model tasks arms pair within soft top harnesses".split()),
        "transport_targets.csv",
    )
    emit(pd.concat(trials), "transport_units.csv")
    emit(pd.concat(allrows), "transport_metrics.csv")
    emit(pd.DataFrame(pairs), "transport_draws.csv")
    x = pairs["ripple_tb"] - pairs["ripple_deep"]
    y = df.set_index("panel").pair
    save(
        O / "ripple.json",
        dict(
            effect=y["ripple_tb"] - y["ripple_deep"],
            interval=np.quantile(x, [0.025, 0.975]).tolist(),
        ),
    )
    print(df.round(4).to_string(index=False))
    print(read(O / "ripple.json"))


if __name__ == "__main__":
    run(load())
