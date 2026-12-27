"""Review checks. Explicit weights, optimizer ties, model-selection ties and voter arithmetic."""

from pathlib import Path
from panels import load
from account import summary, assign, by_action, targeting, quota
import numpy as np
import pandas as pd


def tie_aware(D, actions):
    out = []
    rng = np.random.default_rng(67291)
    for key, p in D.items():
        if p.halves is None:
            continue
        r = actions[actions.panel == key]
        vals = []
        for j, m in enumerate(p.m):
            b = r[r.model == m].set_index("task").loc[p.t]
            for f in np.unique(p.f):
                mask = p.f == f
                s = b.loc[mask]

                def ids(column):
                    return np.searchsorted(p.h, s[column].to_numpy())

                a = ids("vote")
                g = ids("global")
                A, B = p.halves[mask, j, :, 0], p.halves[mask, j, :, 1]

                def repeat(x, y):
                    ties = x == x.max(1, keepdims=True)
                    global_same = by_action(y, g)
                    best_lex = by_action(y, x.argmax(1))
                    best_avg = (ties * y).sum(1) / ties.sum(1)
                    if len(p.h) == 2:
                        rate = a.mean()
                        mass = quota(x[:, 1] - x[:, 0], rate) if rate > 0 else np.zeros(len(a))
                        value = (mass - rate) * (y[:, 1] - y[:, 0])
                    else:
                        value = np.zeros(len(a))
                        for _ in range(128):
                            perm = rng.permutation(len(a))
                            h = assign(x[perm], rng.permutation(a))
                            assert np.array_equal(np.bincount(h), np.bincount(a))
                            value[perm] += targeting(y[perm], h) / 128
                    return np.stack(
                        [global_same, best_lex - global_same, best_avg - global_same, value], 1
                    )

                R = 0.5 * (repeat(A, B) + repeat(B, A))
                vals.append(
                    pd.DataFrame(
                        R,
                        columns=[
                            "equal_block_global",
                            "paired_lex",
                            "paired_uniform",
                            "fixed_count_split",
                        ],
                    ).assign(group=p.g[mask])
                )
        v = pd.concat(vals)
        w = v.drop(columns="group")
        q, _ = summary(v.group, w, w.columns)
        out.append(q.assign(panel=key))
    return pd.concat(out)


def ties():
    inner = pd.read_csv("tables/inner.csv")
    sels = pd.read_csv("tables/selections.csv")
    data = pd.read_csv("tables/units.csv", low_memory=False)
    fold = []
    replay = []
    for key in ["deep", "hub_tb", "terminal"]:
        z = data[data.panel == key]
        cv = inner[inner.panel == key]
        out = []
        for e in sels[sels.panel == key].itertuples():
            w = cv[(cv.model == e.model) & (cv.outer == e.fold)]
            d = w.groupby("candidate", sort=False)[["sum_reward", "tasks"]].sum()
            q = (d.sum_reward / d.tasks).round(10)
            cc = q[q == q.max()].index.tolist()
            if e.named not in cc:
                raise ValueError(e)

            rev = e.named.startswith("a_") and e.equal.startswith("n_") and e.equal in cc
            p = z[(z.model == e.model) & (z.fold == e.fold)].copy()
            p["reverse_effect"] = p.equal_diff if rev else p.primary
            p["reverse_global"] = p.equal_gain if rev else p.named_gain
            p["versus_equal"] = p.equal_value - p.named_value
            p["family"] = (
                "global"
                if e.named == "global"
                else "anonymous"
                if e.named.startswith("a_")
                else "augmented"
                if e.named.startswith("n_")
                else "update"
            )
            fold.append(
                [
                    key,
                    e.model,
                    e.fold,
                    e.named,
                    e.equal,
                    len(cc),
                    rev,
                    len(p),
                    p.primary.sum(),
                    p.reverse_effect.sum(),
                    p.versus_equal.sum(),
                    p.family.iloc[0],
                ]
            )
            out.append(p)
        v = pd.concat(out)
        V = v[["reverse_effect", "reverse_global", "versus_equal"]]
        q, _ = summary(v.group, V, V.columns)
        replay.append(q.assign(panel=key))
    return pd.DataFrame(
        fold,
        columns="panel model fold named equal n_best reversed rows net reverse_net restricted_minus_named family".split(),
    ), pd.concat(replay)


def run(D, dest="tables"):
    a, b = ties()
    acts = pd.read_csv("tables/actions.csv")
    rep = tie_aware(D, acts)
    for name, df in [("menu_ties", a), ("tie_effect", b), ("tie_repeats", rep)]:
        df.to_csv(
            Path(dest) / (name + ".csv"), index=False, float_format="%.14g", lineterminator="\n"
        )


if __name__ == "__main__":
    run(load())
