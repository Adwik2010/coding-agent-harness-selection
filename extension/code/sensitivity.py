"""Post-exposure stress tests of release adjudications and archived selection."""

from sources import fetch
from groups import mapping
from transport import pivot, stats, covariance_draws
from itertools import combinations
import numpy as np
import pandas as pd


def meas(d, who=None, rawtarget=False, extra=""):
    t, Y, m, h = pivot(d)
    assert len(m) >= 3 and len(t) > 1
    G = mapping()[0 if d.benchmark.iloc[0] == "deep-swe" else 1]
    g = np.array([G[x] for x in t])
    values = []
    D = []
    if rawtarget:
        Q = pivot(d.assign(y=d.raw))[1]
    for j, v in enumerate(m):
        if who and v != who:
            continue
        z = Q[:, j] if rawtarget else Y[:, j]
        x = np.delete(Y, j, axis=1).mean(1)
        a, w = stats(x, z)
        values.append(a.pair_gain.mean())
        D.append(covariance_draws(w, z, g, 80213 if d.benchmark.iloc[0] == "deep-swe" else 80214))
    return len(t), len(set(g)), len(m), len(h), np.mean(values), np.mean(D, 0)


def stress(dest):
    root = pd.read_csv(fetch("hub.csv.gz"), keep_default_na=False, low_memory=False)
    root = root[root.effort != "low"].copy()
    root["arm"] = root.harness
    root["y"] = root.verdict.eq("pass").astype(float)
    root["raw"] = pd.to_numeric(root.reward, errors="coerce").fillna(root.y)
    ripple = "ricursiveAI/Ripple-65B-Preview"
    results = []
    profiles = []
    pairs = []
    diff = {}
    actions = []
    sel = pd.read_csv("tables/actions.csv")
    for name, key in [("deep-swe", "deep"), ("terminal-bench-2.1", "hub_tb")]:
        board = root[root.benchmark == name].copy()
        for side in ["main", "ripple"]:
            if side == "main":
                keep = board[board.model != ripple]
                T = sel[sel.panel == key].task.unique()
                keep = keep[keep.task.isin(T)]
                who = None
            else:
                arms = board[board.model == ripple].arm.unique()
                keep = board[board.arm.isin(arms)]
                who = ripple
            d = keep[keep.attempt != ""].copy()
            d["special"] = d.verdict_reason.ne("reward")
            d["reuse"] = d.reused_from.ne("")
            d["anyflag"] = d.special | d.reuse | d.reward.eq("")
            d["different"] = d.raw.ne(d.y)
            bad = d.groupby("task")[["special", "reuse", "anyflag", "different"]].sum()
            E = keep[keep.attempt == ""].groupby("task").size().reindex(bad.index, fill_value=0)
            bad["excluded"] = E
            profiles.append(bad.reset_index().assign(panel=key, roster=side))
            goodmodel = d.groupby(["model"]).provider.nunique()
            selections = [
                ("whole", d),
                ("raw_both", d.assign(y=d.raw)),
                ("raw_target", d),
                ("drop_adjudicated_tasks", d[d.task.isin(bad[bad.special == 0].index)]),
                ("drop_reused_tasks", d[d.task.isin(bad[bad.reuse == 0].index)]),
                ("below_median_exclusions", d[d.task.isin(E[E <= E.median()].index)]),
                ("above_median_exclusions", d[d.task.isin(E[E > E.median()].index)]),
                ("no_flags", d[d.task.isin(bad[bad.anyflag == 0].index)]),
                ("drop_reused_trials", d[~d.reuse]),
                ("drop_flagged_trials", d[~d.anyflag]),
                ("excluded_as_failure", keep.assign(y=keep.y)),
                ("excluded_as_pass", keep.assign(y=np.where(keep.attempt == "", 1.0, keep.y))),
            ]
            if side == "main":
                selections.append(
                    ("one_provider_per_model", d[d.model.isin(goodmodel[goodmodel == 1].index)])
                )
                selections.append(("hf_endpoint_only", d[d.provider == "hf-endpoint"]))
                if key == "hub_tb":
                    cats = mapping()[1]
                    selections.extend(
                        [
                            ("software_engineering", d[d.task.map(cats) == "software-engineering"]),
                            ("other_categories", d[d.task.map(cats) != "software-engineering"]),
                        ]
                    )
            for tag, s in selections:
                if s.task.nunique() < 4 or s.model.nunique() < 3:
                    continue
                try:
                    n, ng, nm, nh, q, W = meas(s, who, tag == "raw_target")
                except (ValueError, AssertionError):
                    if tag not in ["drop_flagged_trials", "hf_endpoint_only"]:
                        raise
                    print("No usable complete support", key, side, tag)
                    continue
                if nm != d.model.nunique() and tag not in [
                    "one_provider_per_model",
                    "hf_endpoint_only",
                ]:
                    raise ValueError("unexpected roster")
                limits = np.quantile(W, [0.025, 0.975]) if ng > 1 else (None, None)
                results.append([side, key, tag, n, ng, nm, nh, q, *limits])
                diff[side, key, tag] = (q, W)
                if side == "main" and tag in (
                    "whole",
                    "raw_both",
                    "excluded_as_failure",
                    "excluded_as_pass",
                    "drop_adjudicated_tasks",
                    "drop_reused_tasks",
                ):
                    r = s.groupby(["task", "model", "arm"]).y.mean()
                    b = sel[(sel.panel == key) & sel.task.isin(s.task)].copy()
                    for pol in ["named", "anonymous", "global"]:
                        b["val_" + pol] = r.loc[list(zip(b.task, b.model, b[pol]))].to_numpy()
                    actions.append(
                        [
                            key,
                            tag,
                            n,
                            b.val_named.mean(),
                            b.val_anonymous.mean(),
                            b.val_global.mean(),
                        ]
                    )

            t, Y, m, h = pivot(d)
            flags = (
                d.groupby(["task", "model", "arm"])
                .anyflag.max()
                .to_numpy()
                .reshape(len(t), len(m), len(h))
                .any(axis=1)
            )
            for a, b in combinations(range(len(h)), 2):
                ok = ~(flags[:, a] | flags[:, b])
                for j, v in enumerate(m):
                    if who and v != who:
                        continue
                    x = Y[ok, :, a] - Y[ok, :, b]
                    if len(x) < 2:
                        continue
                    choice = np.sign(np.delete(x, j, axis=1).mean(1).round(12))
                    score = 0.5 * np.mean((choice - choice.mean()) * x[:, j])
                    pairs.append([side, key, h[a], h[b], v, ok.sum(), score])
    for (side, key, tag), (q, W) in list(diff.items()):
        if key == "deep" and (side, "hub_tb", tag) in diff:
            y, S = diff[side, "hub_tb", tag]
            results.append(
                [
                    side,
                    "difference",
                    tag,
                    None,
                    None,
                    None,
                    None,
                    y - q,
                    *np.quantile(S - W, [0.025, 0.975]),
                ]
            )
    out = pd.DataFrame(
        results, columns="roster panel sample tasks clusters models harnesses gain low high".split()
    )
    for k, z in [
        ("stress", out),
        ("tasks", pd.concat(profiles)),
        ("pairs", pd.DataFrame(pairs, columns="roster panel a b target tasks gain".split())),
        (
            "actions",
            pd.DataFrame(actions, columns="panel tag tasks named anonymous global".split()),
        ),
    ]:
        z.to_csv(
            dest + "/release_" + k + ".csv", index=False, lineterminator="\n", float_format="%.14g"
        )


if __name__ == "__main__":
    stress("tables")
