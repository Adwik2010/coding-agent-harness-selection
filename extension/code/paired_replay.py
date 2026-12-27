"""Independent replay. Run from any directory in the workspace's Python environment."""

import os

for name in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "ARROW_NUM_THREADS",
]:
    os.environ[name] = "1"
import numpy as np
import pandas as pd
import json
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata
from functools import lru_cache

W = Path(__file__).resolve().parents[1]
X = Path(os.environ["X_DATA"])
P = W.parent
T = P / "extension" / "tables"


@lru_cache(None)
def table(key):
    return pd.read_csv(T / (key + ".csv"))


folds = pd.read_csv(P / "extension" / "controls" / "folds.csv")
actions = table("actions")
out = {"compared": {}, "extra": {}, "mismatches": {}}


def check(key, r, s, tol=1e-10):
    r = np.asarray(r, dtype=float)
    s = np.asarray(s, dtype=float)
    dif = float(np.max(np.abs(r - s)))
    out["compared"][key] = dict(error=dif, n=r.size, result=r.tolist() if r.size < 12 else None)
    if not np.allclose(r, s, atol=tol, rtol=0):
        out["mismatches"][key] = dict(error=dif, saved=s.tolist() if s.size < 12 else None)
        print("DIFF", key, dif, r if r.size < 12 else "", s if s.size < 12 else "")


def boot(groups, seed=80213):
    gr, i = np.unique(groups, return_inverse=True)
    n = len(gr)
    counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), 10000)
    w = counts[:, i].astype(float)
    return w / w.sum(axis=1, keepdims=True)


def ci(z):
    return np.quantile(z, [0.025, 0.975])


def report(p, src, d, w, **kw):
    a = table(src)
    a = a[a.panel == p]
    for k, v in kw.items():
        a = a[a[k] == v]
    a = a.set_index("metric")
    for k, v in d.items():
        av = v.reshape(len(v), -1).mean(axis=1)
        check(f"{p}.{src}.{kw}.{k}", [av.mean(), *ci(w @ av)], a.loc[k, ["mean", "low", "high"]])


def choose(y, a):
    return np.take_along_axis(y, a[..., None], axis=-1)[..., 0]


def maxdist(x):
    maxima = x.round(12) == x.round(12).max(axis=-1, keepdims=True)
    return maxima / maxima.sum(axis=-1, keepdims=True)


def donate(y):
    return (y.sum(axis=1, keepdims=True) - y) / (y.shape[1] - 1)


def mix(d):

    k = d.shape[-1]
    return (rankdata(d.round(12), axis=-1) - 1) * 2 / (k * (k - 1))


def value(y, pi):
    return (y * pi).sum(axis=-1)


def reassign(y, pi, w):

    C = pi.reshape(len(y), -1) @ y.reshape(len(y), -1).T / y.shape[1]
    return w @ np.diag(C) - np.sum((w @ C) * w, axis=1)


def gain(y, pi):
    return value(y, pi - pi.mean(axis=0)).mean()


def toarray(df, col, tasks, models, arms):
    idx = pd.MultiIndex.from_product([tasks, models, arms], names=["task", "model", "harness"])
    a = (
        df.groupby(idx.names)[col]
        .mean()
        .reindex(idx)
        .to_numpy(dtype=float)
        .reshape(len(tasks), len(models), len(arms))
    )
    assert np.isfinite(a).all()
    return a


def paircheck(p, y, d, groups, seed=80213):
    pi = mix(d)
    k = y.shape[-1]
    a = table("transport").set_index("panel").loc[p]
    w = boot(groups, seed)
    draws = reassign(y, pi, w)
    check(p + ".transport", [gain(y, pi), *ci(draws)], a[["pair", "lo", "hi"]])
    check(p + ".pair_draws", draws, table("transport_draws")[p])

    l, r = np.triu_indices(k, 1)
    z = y[:, :, l] - y[:, :, r]
    dl = d[:, :, l] - d[:, :, r]
    hard = 0.5 * np.mean(np.sign(dl.round(12)) * (z - z.mean(axis=0)), axis=(0, 2))
    linear = 0.5 * np.mean(dl * (z - z.mean(axis=0)))
    check(p + ".direct", [hard.mean(), linear], a[["pair", "soft"]])

    bands = np.clip(np.floor((5 * d.mean(axis=2)).round(12)), 0, 4)
    adj = pi.copy()
    for j in range(y.shape[1]):
        for b in np.unique(bands[:, j]):
            m = bands[:, j] == b
            adj[m, j] -= pi[m, j].mean(axis=0)
    check(p + ".bands", value(y, adj).mean(), a["within"])
    out["extra"][p + ".pair_targets"] = hard.tolist()
    return pi, draws


hub = pd.read_csv(
    X / "hub.csv.gz",
    usecols=[
        "harness",
        "model",
        "effort",
        "benchmark",
        "task",
        "attempt",
        "verdict",
        "verdict_reason",
        "reward",
        "cost_usd",
        "reused_from",
        "trial_id",
    ],
)
assert (hub.attempt.notna() == hub.verdict.isin(["pass", "fail"])).all()
hub = hub[hub.attempt.notna()].copy()
hub["score"] = (hub.verdict == "pass").astype(float)
ripple = next(m for m in hub.model.unique() if "Ripple" in m)
main = hub[(hub.effort != "low") & (hub.model != ripple)]
hub_data = {
    "deep": main[main.benchmark == "deep-swe"],
    "hub_tb": main[main.benchmark == "terminal-bench-2.1"],
}
for p, f in hub_data.items():
    full = f.groupby("task").size().loc[lambda v: v == 6 * 29 * 3].index
    assert set(full) == set(folds[folds.panel == p].task)
    assert not f.duplicated(["task", "harness", "model", "attempt"]).any()
    f = f[f.task.isin(full)]
    assert f.cost_usd.notna().all()
    out["extra"][p + ".coverage"] = [
        len(full),
        len(f),
        int(f.reused_from.notna().sum()),
        int((f.reward.notna() & (f.reward != f.score)).sum()),
    ]
tb = pd.read_csv(X / "tb.csv").rename(
    columns={"task_name": "task", "agent": "harness", "reward": "score"}
)
tb = tb[tb.paper_design & tb.harness.isin(["mini-swe-agent", "openhands", "terminus-2"])]
tb = tb[
    tb.model.isin(tb.groupby("model").harness.nunique().loc[lambda x: x == 3].index)
].sort_values(["started_at", "trial_name"])
ht = pd.read_parquet(
    X / "ht.parquet",
    columns=["study", "benchmark", "task", "model", "harness", "score", "replicate_or_slot"],
    use_threads=False,
)
ht = ht[ht.study == "end-to-end"].sort_values("replicate_or_slot")
orig = (
    pd.read_csv(P / "audit" / "attempts.csv.gz")
    .rename(columns={"instance_id": "task", "scaffold": "harness", "success": "score"})
    .sort_values("run_id")
)
panels = {
    **hub_data,
    "deep_all": hub_data["deep"],
    "deep_4": hub_data["deep"][
        ~hub_data["deep"].model.str.startswith(("deepseek-ai/", "zai-org/"))
    ],
    "deep_22": hub_data["deep"][
        ~hub_data["deep"].harness.isin(
            ["claude-code", "hermes", "kimi-code", "mini-swe-agent", "openclaw", "pi", "qwen-code"]
        )
    ],
    "terminal": tb,
    "greedy": orig[orig.decoding_setting == "greedy"],
    "recommended": orig[orig.decoding_setting == "recommended"],
    "pair": pd.read_csv(X / "pair.csv").rename(
        columns={"instance": "task", "agent": "harness", "solved": "score"}
    ),
}
for name in ht.benchmark.unique():
    panels["ht_" + name] = ht[ht.benchmark == name]
live = pd.read_csv(
    X / "live.csv", usecols=["task_id", "model_id", "harness_id", "result_outcome"]
).rename(
    columns={
        "task_id": "task",
        "model_id": "model",
        "harness_id": "harness",
        "analysis_score_candidate": "score",
    }
)
live["score"] = live.result_outcome.map(
    {"success": 1, "failure": 0, "empty_patch": 0, "grader_timeout": 0}
)
for key in ["live", "live_pres", "live_orig"]:
    panels[key] = live[
        live.model.isin(["gpt-oss-20b", "nemotron-nano-3-30b", "qwen3-coder-30b-a3b"])
        & live.harness.isin(["codex-cli", "mini-swe-agent", "opencode-cli", "swe-agent"])
    ]


def blocks(f, tasks, models, arms):
    grp = f.groupby(["task", "model", "harness"])
    first = grp.cumcount() < grp.score.transform("size") // 2
    return [toarray(b, "score", tasks, models, arms) for b in (f[first], f[~first])]


def centered(y):
    c = y - y.mean(axis=2, keepdims=True)
    return c - c.mean(axis=0, keepdims=True)


def score_panel(p, f):
    a = actions[actions.panel == p].sort_values(["task", "model"])
    tasks = sorted(a.task.unique())
    models = sorted(a.model.unique())
    arms = sorted(f.harness.unique())
    f = f[f.task.isin(tasks)]
    if p.startswith("deep") or p == "hub_tb":
        f = f.sort_values("attempt")
    assert set(models) == set(f.model.unique())
    assert not a.duplicated(["task", "model"]).any()
    assert len(tasks) * len(models) == len(a)
    af = a.drop_duplicates("task").set_index("task")
    key = {
        "deep_22": "deep",
        "deep_4": "deep",
        "deep_all": "deep",
        "live_orig": "live",
        "live_pres": "live",
    }.get(p, p)
    fixed = folds[(folds.panel == key) & folds.task.isin(tasks)].set_index("task")
    assert (fixed[["fold", "group"]] == af.loc[fixed.index, ["fold", "group"]]).all().all()
    assert a.groupby("group").fold.nunique().max() == 1
    assert a.groupby("task").group.nunique().max() == 1
    check(
        p + ".support",
        [len(f), len(tasks), af.group.nunique(), len(models), len(arms)],
        table("support")
        .set_index("panel")
        .loc[p, ["rows_matched", "tasks", "groups", "models", "arms"]],
    )
    y = toarray(f, "score", tasks, models, arms)
    n, m, k = y.shape
    D = donate(y)
    groups = af.group.to_numpy()
    fold = af.fold.to_numpy()
    w = boot(groups)
    ix = {
        s: pd.Index(arms).get_indexer(a[s]).reshape(n, m)
        for s in ["anonymous", "named", "equal", "global", "vote", "half"]
    }
    assert all(v.min() >= 0 for v in ix.values())
    nominal = {s: choose(y, v) for s, v in ix.items()}
    Ytrain = np.zeros_like(y)
    Dtrain = np.zeros_like(y)
    B = {s: np.zeros((n, m)) for s in ix}
    for j in np.unique(fold):
        mask = fold == j
        Ytrain[mask] = y[~mask].mean(axis=0)
        Dtrain[mask] = D[~mask].mean(axis=0)
        for s, v in ix.items():
            for h in range(m):
                B[s][mask, h] = y[mask, h] @ (np.bincount(v[mask, h], minlength=k) / mask.sum())
    half = Ytrain + (D - Dtrain) / 2
    for s, v in [("global", Ytrain), ("vote", D), ("half", half)]:
        check(p + ".pred." + s, ix[s], v.round(12).argmax(axis=-1))
    g = nominal["global"]
    delta = nominal["named"] - nominal["anonymous"]
    mixdiff = B["named"] - B["anonymous"]
    stats = dict(
        primary=delta,
        assignment_diff=delta - mixdiff,
        mix_diff=mixdiff,
        equal_diff=nominal["equal"] - nominal["anonymous"],
        same_gain=y.max(axis=2) - g,
    )
    for s, v in nominal.items():
        stats[s + "_value"] = v
        stats[s + "_targeting"] = v - B[s]
        if s != "global":
            stats[s + "_gain"] = v - g
            stats[s + "_mix"] = B[s] - g
    if key in ["deep", "hub_tb"]:
        cost = toarray(f, "cost_usd", tasks, models, arms)
        for s, v in ix.items():
            stats[s + "_usd"] = choose(cost, v)
    report(p, "intervals", stats, w)
    check(
        p + ".counts",
        [
            delta.size,
            (ix["named"] != ix["anonymous"]).sum(),
            (delta > 0).sum(),
            (delta < 0).sum(),
            np.maximum(delta, 0).sum(),
            -np.minimum(delta, 0).sum(),
        ],
        table("paired")
        .set_index("panel")
        .loc[p, ["n", "changed", "better", "worse", "gross_gain", "gross_loss"]],
    )
    if p == "deep":
        check("deep.draws", w @ delta.mean(axis=1), table("draws").query("panel=='deep'").primary)
        out["extra"]["deep.deletion"] = [
            float(fn([delta[groups != u].mean() for u in np.unique(groups)])) for fn in [min, max]
        ]
        out["extra"]["deep.pass_count"] = {s: round(v.sum() * 3) for s, v in nominal.items()}
        out["extra"]["deep.calibration"] = [
            int((n - (fold == i).sum()) * k * 3) for i in np.unique(fold)
        ]
    pi, pdraw = paircheck(p, y, D, groups)
    if p in ["deep", "hub_tb", "terminal"]:
        ridgecheck(p, y, fold, w)
        pf = mix(Ytrain)
        pv = value(y, pi)
        bf = value(y, pf)
        bu = dict(
            global_value=bf,
            vote_total=pv - bf,
            vote_mix=value(y, pi.mean(axis=0)) - bf,
            half_total=value(y, mix(half)) - bf,
        )
        if p != "terminal":
            bu["vote_usd"] = value(cost, pi)
        report(p, "binary_summary", bu, w)
        report(
            p,
            "shortlists",
            dict(pair_value=pv, pair_total=pv - g, top_total=value(y, maxdist(D)) - g),
            w,
            k=k,
        )
    if p in ["deep", "hub_tb", "terminal", "greedy", "recommended", "ht_tb2", "ht_swe"]:
        A, Z = blocks(f, tasks, models, arms)
        paired_repeats(p, A, Z, y, D, ix, fold, w)
    if p in ["hub_tb", "ht_tb2", "greedy", "deep"]:
        stash[p] = (y, tasks, models, arms, groups)


stash = {}


def paired_repeats(p, A, Z, y, D, ix, fold, w):
    def cov(X, Y):
        X = X - X.mean(axis=2, keepdims=True)
        Y = Y - Y.mean(axis=2, keepdims=True)
        v = reassign(X, Y / X.shape[2], w)
        return np.mean(centered(X) * centered(Y)), v

    h, hd = cov(A, Z)
    c, cd = cov(y, D)
    k = y.shape[2]
    saved = table("alignment").query("panel==@p").set_index("quantity")
    for name, b, bd in [
        ("stable", h, hd),
        ("cross", c, cd),
        ("linear_gain", c * k / (k - 1), cd * k / (k - 1)),
    ]:
        check(p + ".alignment." + name, [b, *ci(bd)], saved.loc[name, ["mean", "low", "high"]])
    if p not in ["deep", "hub_tb", "terminal", "greedy"]:
        return
    base = choose((A + Z) / 2, ix["global"])
    lex = (choose(Z, A.argmax(2)) + choose(A, Z.argmax(2))) / 2
    uni = (value(Z, maxdist(A)) + value(A, maxdist(Z))) / 2
    report(
        p,
        "tie_repeats",
        dict(equal_block_global=base, paired_lex=lex - base, paired_uniform=uni - base),
        w,
    )
    exact = np.zeros_like(base)
    scores = {
        name: np.zeros_like(base)
        for name in ["vote_same_opt", "vote_split_T", "vote_H", "vote_lower", "vote_upper2"]
    }
    for j in np.unique(fold):
        mask = fold == j
        for h in range(y.shape[1]):
            slots = ix["vote"][mask, h]
            q = np.bincount(slots, minlength=k) / len(slots)
            active = (q > 0).sum()

            def opt(U, V):
                u, v = U[mask, h], V[mask, h]
                r, c = linear_sum_assignment(-u[:, slots])
                return v[r, slots[c]] - v @ q

            scores["vote_same_opt"][mask, h] = opt(y, y)
            scores["vote_split_T"][mask, h] = (opt(A, Z) + opt(Z, A)) / 2
            if k == 2:

                def tied(U, V):
                    z = U[mask, h, 1] - U[mask, h, 0]
                    z = z.round(12)
                    before = rankdata(-z, method="min") - 1
                    size = rankdata(-z, method="max") - before
                    pr = np.clip((slots.sum() - before) / size, 0, 1)
                    return (pr - q[1]) * (V[mask, h, 1] - V[mask, h, 0])

                exact[mask, h] = (tied(A, Z) + tied(Z, A)) / 2
            if active > 1:

                def res(U):
                    u = U[mask, h]
                    v = u - u.mean(0)
                    return v - (v @ q)[:, None]

                H = res(A) * res(Z) @ q
                scores["vote_H"][mask, h] = H
                scores["vote_upper2"][mask, h] = H * (active - 1)
                scores["vote_lower"][mask, h] = H / (
                    2 * (1 - 1 / len(slots)) * (1 - q[q > 0].min())
                )
    report(p, "intervals", scores, w)
    if k == 2:
        report(p, "tie_repeats", dict(fixed_count_split=exact), w)


def external():
    a, b = stash["ht_tb2"], stash["hub_tb"]
    tasks = a[1]
    mapped = ["claude-code" if arm == "cc" else arm for arm in a[3]]
    ii = [b[1].index(t) for t in tasks]
    assert (a[4] == b[4][ii]).all()
    A = a[0]
    B = b[0][ii][:, :, [b[3].index(u) for u in mapped]]
    w = boot(a[4])
    for p, Y, Z in [("ht_tb2", A, B), ("hub_tb", B, A)]:
        for method, d in [
            ("other_archive", Z.mean(axis=1, keepdims=True)),
            ("within_archive", donate(Y)),
        ]:
            pi = mix(np.broadcast_to(d, Y.shape))
            saved = table("binary_external").set_index(["target", "source"]).loc[(p, method)]
            check(
                p + "." + method,
                [gain(Y, pi), *ci(reassign(Y, pi, w))],
                saved[["estimate", "low", "high"]],
            )


def reserved():
    runs = {}
    for p, s in [("deep", "deep"), ("hub_tb", "tb")]:
        b = hub_data[p]
        R = hub[(hub.model == ripple) & (hub.benchmark == b.benchmark.iloc[0])]
        arms = sorted(R.harness.unique())
        assert len(arms) == 21
        df = pd.concat([b[b.harness.isin(arms)], R])
        models = sorted(b.model.unique()) + [ripple]
        name = "ripple_" + s
        groups = table("transport_units").query("panel==@name").set_index("task").group
        tasks = sorted(df.task.unique())
        assert len(tasks) == len(groups)
        y = toarray(df, "score", tasks, models, arms)
        pi, runs[p] = paircheck(
            name,
            y[:, 6:],
            y[:, :6].mean(axis=1, keepdims=True),
            groups.loc[tasks].values,
            80213 + int(s == "tb"),
        )
        for roster, src, rosterarms, rostermodels in [
            ("ripple", df, arms, models),
            ("main", b[b.task.isin(stash[p][1])], stash[p][3], models[:-1]),
        ]:
            flags = src.reused_from.notna() | src.reward.isna() | (src.verdict_reason != "reward")
            for sample, data in [
                ("raw_both", src.assign(score=src.reward.fillna(src.score))),
                ("drop_reused_trials", src[src.reused_from.isna()]),
                ("no_flags", src[~src.task.isin(src[flags].task)]),
            ]:
                u = sorted(data.task.unique())
                v = toarray(data, "score", u, rostermodels, rosterarms)
                yy, dd = (
                    (v, donate(v))
                    if roster == "main"
                    else (v[:, 6:], v[:, :6].mean(axis=1, keepdims=True))
                )
                if roster == "ripple":
                    runs[p, sample] = reassign(
                        yy, mix(dd), boot(groups.loc[u].values, 80213 + int(s == "tb"))
                    )
                ref = (
                    table("release_stress")
                    .set_index(["roster", "panel", "sample"])
                    .loc[(roster, p, sample)]
                )
                check(
                    p + "." + roster + "." + sample,
                    [len(u), gain(yy, mix(dd))],
                    ref[["tasks", "gain"]],
                )
    for sample in ["drop_reused_trials", "no_flags", "raw_both"]:
        ref = (
            table("release_stress")
            .set_index(["roster", "panel", "sample"])
            .loc[("ripple", "difference", sample)]
        )
        check(
            "ripple.difference." + sample,
            ci(runs["hub_tb", sample] - runs["deep", sample]),
            ref[["low", "high"]],
        )
    r = json.loads((T / "ripple.json").read_text())
    check(
        "ripple.contrast",
        [
            out["extra"]["ripple_tb.pair_targets"][0] - out["extra"]["ripple_deep.pair_targets"][0],
            *ci(runs["hub_tb"] - runs["deep"]),
        ],
        [r["effect"], *r["interval"]],
    )


def history():
    p = "greedy"
    y, tasks, models, arms, groups = stash[p]
    f = orig[(orig.decoding_setting == p) & orig.task.isin(tasks)]
    A, Z = blocks(f, tasks, models, arms)
    old = pd.read_csv(P / "scores" / "units_greedy_complete.csv").sort_values(
        ["instance_id", "target"]
    )
    a = actions[actions.panel == p].sort_values(["task", "model"])
    assert np.array_equal(old.instance_id, a.task) and np.array_equal(old.target, a.model)
    base = old.choose_baseline.to_numpy().astype(int)
    switch = base != old.choose_transfer.to_numpy()
    gap = lambda M: (M[:, :, 1] - M[:, :, 0]).ravel() * (1 - 2 * base)
    g = gap(y)
    d = a[["model", "group", "task"]].copy().reset_index(drop=True)
    d["base"] = base
    d["switch"] = switch
    d["g"] = g
    strata = ["model", "group", "base"]
    freq = d.groupby(strata).switch.transform("mean").values
    G = switch * g
    M = freq * g
    report(p, "agreement_repeats", dict(G=G, M=M, T=G - M), boot(d.group), subset="all")
    out["extra"]["old_ci_7132026"] = ci(boot(d.group, 7132026) @ G).tolist()
    stay = ~switch
    out["extra"]["old_counts"] = [
        int(stay.sum()),
        round(10 * choose(y, base.reshape(y.shape[:2])).sum()),
        round(10 * G.sum()),
        round(10 * np.maximum(G, 0).sum()),
        round(10 * np.maximum(g[stay], 0).sum()),
    ]
    ga, gz = gap(A), gap(Z)
    repeat = (ga * (gz > 0) + gz * (ga > 0)) / 2
    st = d.loc[stay].copy()
    w = boot(st.group)
    ref = table("agreement_repeats").query("panel=='greedy' and subset=='stay'").set_index("metric")
    for key, q in [("repeat_gain", repeat[stay]), ("pos", np.maximum(g[stay], 0))]:
        check(p + ".history." + key, [q.mean(), *ci(w @ q)], ref.loc[key, ["mean", "low", "high"]])
    for quota in [0.05, 0.1, 0.2]:
        v = {}
        for name in ["anonymous", "named", "ridge_a", "ridge_n"]:
            st["rank_score"] = ((1 - 2 * base) * a["delta_" + name].values)[stay].round(12)
            r = st.groupby(strata).rank_score
            before = r.rank(method="min", ascending=False) - 1
            mass = r.rank(method="max", ascending=False) - before
            take = ((r.transform("size") * quota - before) / mass).clip(0, 1)
            v[name] = take.values * g[stay]
        report(
            p,
            "quota_summary",
            dict(
                named=v["named"],
                anonymous=v["anonymous"],
                increment=v["named"] - v["anonymous"],
                ridge_increment=v["ridge_n"] - v["ridge_a"],
            ),
            w,
            quota=quota,
        )


def ridgecheck(p, y, fold, w):
    L, R = np.triu_indices(y.shape[2], 1)
    results = np.zeros((*y.shape[:2], 2))
    for model in range(y.shape[1]):
        others = np.delete(y, model, axis=1)
        donor = (others[:, :, L] - others[:, :, R]).transpose(2, 0, 1)
        avg = ((others[:, :, L] + others[:, :, R]) / 2).transpose(2, 0, 1)
        target = (y[:, model, L] - y[:, model, R]).T
        orient = np.sign(donor.mean(axis=2).round(12))
        for j in range(donor.shape[2]):
            orient = np.where(orient == 0, np.sign(donor[:, :, j]), orient)
        xa = np.concatenate([avg, avg**2, np.abs(donor), donor * orient[:, :, None]], axis=2)
        for b, x in enumerate([xa, np.concatenate([xa, donor], axis=2)]):
            for i in np.unique(fold):
                tr = fold != i
                mu = x[:, tr].mean(1, keepdims=True)
                sd = x[:, tr].std(1, keepdims=True)
                z = (x - mu) / np.where(sd < 1e-10, 1, sd)
                X = z[:, tr]
                c = target[:, tr].mean(1, keepdims=True)
                beta = np.linalg.solve(
                    X.transpose(0, 2, 1) @ X + 10 * np.eye(x.shape[-1]),
                    X.transpose(0, 2, 1) @ (target[:, tr] - c)[:, :, None],
                )
                pred = (z[:, ~tr] @ beta)[:, :, 0] + c
                results[~tr, model, b] = (0.5 * np.sign(pred.round(12)) * target[:, ~tr]).mean(0)
    report(p, "binary_summary", dict(labels=results[:, :, 1] - results[:, :, 0]), w)


def validation():
    s = table("selections").query("panel=='deep'").set_index(["model", "fold"])
    a = table("inner").query("panel=='deep'")
    assert (a.outer != a.inner).all()
    ties = swaps = 0
    for (m, i), r in s.iterrows():
        z = (
            a[(a.model == m) & (a.outer == i)]
            .groupby("candidate", sort=False)
            .sum_reward.sum()
            .round(10)
        )
        assert len(z) == 25
        assert (
            r.named == z.idxmax()
            and r.anonymous == z.iloc[:10].idxmax()
            and r.equal == z.iloc[[0, *range(10, 19)]].idxmax()
        )
        ties += int((z == z.max()).sum() > 1)
        swaps += int(z.iloc[[0, *range(10, 19), *range(1, 10), *range(19, 25)]].idxmax() != r.named)
    out["extra"]["deep.validation_ties_and_reversed"] = [ties, swaps]


for p, f in panels.items():
    print("replaying", p)
    score_panel(p, f)
validation()
history()
external()
reserved()
print("checks", len(out["compared"]), "differences", len(out["mismatches"]))
(W / "evidence/paired_replay.json").write_text(
    json.dumps(out, indent=2, default=lambda x: x.item()), encoding="utf8"
)

assert not out["mismatches"]
