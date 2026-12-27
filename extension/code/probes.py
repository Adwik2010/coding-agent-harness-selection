"""Post-lock stress tests. Never used to retune the locked comparison."""

import numpy as np
import pandas as pd
from itertools import combinations
from panels import load, emit
from sources import fetch
from account import summary
from transport import stats, pivot


def contrast(Y):

    n, M, K = Y.shape
    t = Y.transpose(1, 0, 2)
    d = (t.sum(0) - t) / (M - 1)
    a, b = np.triu_indices(K, 1)
    S = np.sign((d[:, :, a] - d[:, :, b]).round(10))
    Z = t[:, :, a] - t[:, :, b]
    return ((S - S.mean(1, keepdims=True)) * (Z - Z.mean(1, keepdims=True))).mean((0, 2)) * 0.5


def restricted(p, k):
    z = []
    for j, m in enumerate(p.m):
        donors = np.delete(p.y, j, axis=1).mean(1)
        for f in sorted(set(p.f)):
            te = p.f == f
            Y = p.y[te, j]
            means = p.y[~te, j].mean(0)
            idx = np.argsort(-means.round(12), kind="stable")[:k]
            x = donors[te][:, idx]
            z0, _ = stats(x, Y[:, idx])
            q = z0[["pair_gain", "max_gain", "pair_value", "max_value"]].copy()
            q["global"] = Y[:, idx[0]]

            shrink = means[idx] + 0.5 * (x - donors[~te][:, idx].mean(0))
            q["update"] = Y[np.arange(len(Y)), idx[shrink.round(12).argmax(1)]] - q["global"]
            q["pair_total"] = q.pair_value - q["global"]
            q["top_total"] = q.max_value - q["global"]
            z.append(q.assign(group=p.g[te]))
    d = pd.concat(z)
    v = d.drop(columns="group")
    table, _ = summary(d.group, v, list(v))
    return table.assign(panel=p.key, k=k)


def breadth(p):
    scores = []
    for m in range(len(p.m)):
        y = p.y[:, m]
        others = np.delete(p.y, m, axis=1)
        d = len(p.m) - 1
        for b in sorted(set([1, 2, d])):
            vals = []
            for which in combinations(range(d), b):
                avg = others[:, which, :].mean(1)
                _, a = stats(avg, y)
                vals.append(np.mean(((a - a.mean(0)) * (y - y.mean(0))).sum(1)))
            scores.append([p.key, p.m[m], b, len(vals), np.mean(vals)])
    return scores


def influence(p):
    rows = []
    Y = p.y
    w = contrast(Y)
    for typ, ids in [("task", p.t), ("group", p.g), ("arm", p.h), ("model", p.m)]:
        if typ == "arm" and len(ids) <= 2:
            continue
        for s in sorted(set(ids)):
            idx = ids != s
            sub = (
                Y[idx]
                if typ in ["task", "group"]
                else Y[:, idx]
                if typ == "model"
                else Y[:, :, idx]
            )
            rows.append([p.key, typ, s, contrast(sub).mean()])
    for n in [1, 3, 5, 10]:
        if len(p.t) > n:
            rows.append([p.key, "drop_top", str(n), contrast(Y[np.argsort(w)[:-n]]).mean()])
    return rows


def board_stress():
    u = pd.read_csv(fetch("hub.csv.gz"), keep_default_na=False, low_memory=False)
    u = u[(u.effort != "low") & (~u.model.str.startswith("ricursiveAI/"))].copy()
    u["arm"] = u.harness
    u["y"] = u.verdict.eq("pass").astype(float)
    records = []
    for name, k in [("deep-swe", "deep"), ("terminal-bench-2.1", "hub_tb")]:
        s = u[(u.benchmark == name) & (u.attempt != "")]
        same = s.groupby("arm").harness_version.nunique()
        a = same[same == 1].index
        reused = set(s[s.reused_from != ""].arm)
        tests = {
            "main": s,
            "one_version": s[s.arm.isin(a)],
            "no_reuse_arms": s[~s.arm.isin(reused)],
            "no_flagged_network": s[
                ~s.arm.isin(
                    [
                        "claude-code",
                        "hermes",
                        "kimi-code",
                        "mini-swe-agent",
                        "openclaw",
                        "pi",
                        "qwen-code",
                    ]
                )
            ],
        }
        for label, d in tests.items():
            t, y, m, h = pivot(d)
            exp = d.groupby("task").size()
            ok = exp.loc[t].to_numpy() == len(m) * len(h) * 3
            if len(h) > 1 and ok.sum() >= 5:
                records.append([k, label, ok.sum(), len(h), contrast(y[ok]).mean(), ";".join(h)])
        good = s.groupby("task").size().loc[lambda a: a == 6 * 29 * 3].index
        s = s[s.task.isin(good)]
        for pos in ["1", "2", "3"]:
            t, y, m, h = pivot(s[s.attempt == pos])
            records.append([k, "only_pos_" + pos, len(t), len(h), contrast(y).mean(), "all"])
            t, y, m, h = pivot(s[s.attempt != pos])
            records.append([k, "omit_pos_" + pos, len(t), len(h), contrast(y).mean(), "all"])

        A = [pivot(s[s.attempt == pos])[1] for pos in ["1", "2", "3"]]
        for a, b in combinations(range(3), 2):
            for c, e in [(a, b), (b, a)]:
                w = []
                for j in range(6):
                    mean = np.delete(A[c], j, axis=1).mean(1)
                    z, _ = stats(mean, A[e][:, j])
                    w.append(z.pair_gain.mean())
                records.append([k, f"donor{c + 1}_target{e + 1}", len(t), 29, np.mean(w), "all"])
    return pd.DataFrame(records, columns="panel sample tasks arms pair included".split())


def run(D):
    R = []
    B = []
    I = []
    tr = pd.read_csv("tables/transport.csv").set_index("panel")
    for k in [
        "deep",
        "hub_tb",
        "terminal",
        "greedy",
        "recommended",
        "live",
        "pair",
        "ht_tb2",
        "ht_swe",
    ]:
        p = D[k]
        assert abs(contrast(p.y).mean() - tr.loc[k, "pair"]) < 1.0e-11
        B += breadth(p)
        I += influence(p)
        for num in sorted(set([2, len(p.h), min(5, len(p.h)), min(10, len(p.h))])):
            R.append(restricted(p, num))
    emit(pd.concat(R), "shortlists.csv")
    emit(pd.DataFrame(B, columns="panel model donors subsets gain".split()), "donor_count.csv")
    emit(pd.DataFrame(I, columns="panel omitted_type omitted gain".split()), "influence.csv")
    emit(board_stress(), "board_stress.csv")
    out = []
    for k in ["deep", "hub_tb", "terminal", "greedy", "recommended", "ht_swe", "ht_tb2"]:
        p = D[k]
        d = p.halves
        Y0 = d[..., 0]
        Y1 = d[..., 1]

        def sided(a, b):
            ties = a == a.max(2, keepdims=True)
            return (ties * b).sum(2) / ties.sum(2)

        v = 0.5 * (sided(Y0, Y1) + sided(Y1, Y0))
        z = np.empty_like(v)
        for f in set(p.f):
            te = p.f == f
            ids = np.argmax(p.y[~te].mean(0).round(12), axis=1)
            z[te] = 0.5 * (Y0 + Y1)[te][:, np.arange(len(ids)), ids]
        r, _ = summary(p.g, (v - z).mean(1)[:, None], ["tie_neutral_split_gain"])
        out.append(r.assign(panel=k))
    emit(pd.concat(out), "ties.csv")

    u = pd.read_csv("tables/units.csv", low_memory=False)
    hist = pd.read_csv("tables/historical.csv")
    U = []
    for key in ["greedy", "recommended"]:
        a = u[u.panel == key].copy()
        b = hist[hist.panel == key].copy()
        q, _ = summary(b.group, b[["G", "M", "T"]], ["G", "M", "T"])
        U.append(q.assign(panel=key, subset="all"))
        for label, s in [
            ("stay", a[a.choose_baseline == a.choose_transfer]),
            ("switch", a[a.choose_baseline != a.choose_transfer]),
        ]:
            if not len(s):
                continue
            x = (1 - 2 * s.choose_baseline) * s.dA
            y = (1 - 2 * s.choose_baseline) * s.dB
            v = pd.DataFrame(
                dict(
                    pos=s.delta.mul(1 - 2 * s.choose_baseline).clip(lower=0),
                    mu=(x + y) / 2,
                    sq=x * y,
                    repeat_gain=0.5 * ((x > 0) * y + (y > 0) * x),
                )
            )
            q, _ = summary(s.group, v, list(v))
            U.append(q.assign(panel=key, subset=label))
    emit(pd.concat(U), "agreement_repeats.csv")


if __name__ == "__main__":
    run(load())
