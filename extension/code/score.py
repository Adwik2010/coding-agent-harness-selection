"""Value only after freezing actions. Units are probabilities unless explicitly marked."""

import numpy as np
import pandas as pd
from panels import load, emit, O
from sources import read, save, utc, sha
from account import by_action, decomp, split_value, summary, agreement, orig_all

METHODS = ["global", "anonymous", "named", "equal", "vote", "half", "ridge_a", "ridge_n"]


def panel(p, acts):
    B = []
    for j, m in enumerate(p.m):
        r = acts[acts.model == m].set_index("task").loc[p.t].reset_index()
        assert np.array_equal(r.fold, p.f) and np.array_equal(r.group, p.g)
        if p.key in ("greedy", "recommended"):
            r = orig_all(r, p.key)
        for f in np.unique(p.f):
            i = np.flatnonzero(p.f == f)
            sub = r.iloc[i].copy()
            Y = p.y[i, j]
            half = p.halves[i, j] if p.halves is not None else None
            a2id = {h: c for c, h in enumerate(p.h)}
            z = {"same_max": Y.max(1)}
            if half is not None:
                z["split_max"] = split_value(half[:, :, 0], half[:, :, 1])
            if len(p.h) == 2:
                z.update(
                    delta=Y[:, 1] - Y[:, 0],
                    dA=half[:, 1, 0] - half[:, 0, 0],
                    dB=half[:, 1, 1] - half[:, 0, 1],
                )
            for k in METHODS:
                a = sub[k].map(a2id).to_numpy()
                for v, res in decomp(Y, a, half).items():
                    z[k + "_" + v] = res
                for co, c in p.cost.items():
                    z[k + "_" + co] = by_action(c[i, j], a)
                z[k + "_switch"] = (sub[k] != sub["global"]).to_numpy(int)
                z[k + "_mix"] = z[k + "_random"] - z["global_value"]
                z[k + "_gain"] = z[k + "_value"] - z["global_value"]
            z["primary"] = z["named_value"] - z["anonymous_value"]
            z["changed"] = (sub.named != sub.anonymous).to_numpy(int)
            z["mix_diff"] = z["named_mix"] - z["anonymous_mix"]
            z["assignment_diff"] = z["named_targeting"] - z["anonymous_targeting"]
            z["equal_diff"] = z["equal_value"] - z["anonymous_value"]
            z["half_diff"] = z["half_value"] - z["anonymous_value"]
            z["ridge_diff"] = z["ridge_n_value"] - z["ridge_a_value"]
            z["vote_diff"] = z["vote_value"] - z["anonymous_value"]
            for co in p.cost:
                z["delta_" + co] = z["named_" + co] - z["anonymous_" + co]
            assert np.allclose(z["primary"], z["mix_diff"] + z["assignment_diff"])
            for method in METHODS:
                assert np.allclose(
                    z[method + "_gain"], z[method + "_mix"] + z[method + "_targeting"]
                )
            if half is not None:
                z["split_gain"] = z["split_max"] - z["global_value"]
            z["same_gain"] = z["same_max"] - z["global_value"]
            B.append(pd.concat([sub, pd.DataFrame(z, index=sub.index)], axis=1))
    out = pd.concat(B, ignore_index=True)
    return out, list(z)


def run(D):
    lock = read(O / "predict.json")
    for f, h in lock["sha256"].items():
        assert sha(f) == h, f
    actions = pd.read_csv(O / "actions.csv")
    allu = []
    intervals = []
    allmod = []
    allg = []
    boot = []
    orig = []
    alloc = []
    hist = []
    details = []
    for key, p in D.items():
        u, fields = panel(p, actions[actions.panel == key])
        allu.append(u)
        assert len(u) == len(p.t) * len(p.m)
        table, draws = summary(u.group, u[fields], fields)
        intervals.append(table.assign(panel=key))
        boot.append(
            draws[
                [
                    "primary",
                    "assignment_diff",
                    "mix_diff",
                    "named_gain",
                    "equal_diff",
                    "half_diff",
                    "vote_diff",
                    "vote_targeting",
                ]
            ].assign(panel=key, draw=np.arange(len(draws)))
        )
        for m, d in u.groupby("model"):
            items = [
                "primary",
                "named_gain",
                "equal_diff",
                "vote_targeting",
                "named_value",
                "anonymous_value",
                "global_value",
                "changed",
                "half_diff",
                "assignment_diff",
                "mix_diff",
            ]
            q, _ = summary(d.group, d[items], items)
            allmod.append(q.assign(panel=key, model=m))
        gr = u.groupby("group")[fields].mean()
        nn = u.groupby("group").size().to_numpy()
        diff = gr.primary.to_numpy()
        allg.append(
            gr.assign(
                rows=nn, delete_effect=(u.primary.sum() - diff * nn) / (len(u) - nn), panel=key
            ).reset_index()
        )
        details.append(
            dict(
                panel=key,
                n=len(u),
                changed=int(u.changed.sum()),
                better=int((u.primary > 1.0e-12).sum()),
                worse=int((u.primary < -1.0e-12).sum()),
                gross_gain=u.primary.clip(lower=0).sum(),
                gross_loss=-u.primary.clip(upper=0).sum(),
            )
        )
        if key in ["greedy", "recommended"]:
            a, b = agreement(u)
            orig.append(a)
            alloc.append(b)
            for rate, q in b.groupby("quota"):
                q = q.copy()
                q["increment"] = q.named - q.anonymous
                q["ridge_increment"] = q.ridge_n - q.ridge_a
                F = "increment ridge_increment named anonymous equal vote half random d latent_square".split()
                t, _ = summary(q.group, q[F], F)
                hist.append(t.assign(quota=rate, panel=key, n=len(q)))
    for name, X in [
        ("units", allu),
        ("intervals", intervals),
        ("models", allmod),
        ("groups", allg),
        ("draws", boot),
        ("historical", orig),
        ("quotas", alloc),
        ("quota_summary", hist),
    ]:
        emit(pd.concat(X, ignore_index=True), name + ".csv")
    emit(pd.DataFrame(details), "paired.csv")
    save(
        O / "scored.json",
        dict(
            scored=utc(),
            policy_hash=sha(O / "actions.csv"),
            scores_hash=sha(O / "units.csv"),
            precommit=sha(O / "predict.json"),
        ),
    )
    tab = pd.concat(intervals)
    print(
        (100 * tab.query('metric=="primary"').set_index("panel")[["mean", "low", "high"]])
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    run(load())
