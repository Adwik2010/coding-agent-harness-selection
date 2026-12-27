"""Independent replication. Run from extension with X_DATA set to the pinned source cache."""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import hashlib
import json
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd

t = Path("tables")
c = t.parent / "controls"
raw = Path(os.environ["X_DATA"])
out = Path("evidence/external_audit.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


control = json.loads((c / "third.json").read_text())
pred = json.loads((t / "apache_predict.json").read_text())
sourced = json.loads((c / "maka_sources.json").read_text())
assert control["protocol"] == sha(c / "independent_target.md")
assert control["folds"] == sha(t / "matched_folds.csv")
assert control["board"] == sha(raw / "hub.csv.gz")
assert pred["sha256"] == sha(t / "apache_actions.csv")
assert pred["plan"] == sha(c / "third.json")
result = {
    "checked_hashes": {
        str(path): sha(path)
        for path in [
            t / "apache_actions.csv",
            t / "apache_units.csv",
            t / "apache.csv",
            t / "apache_predict.json",
            t / "matched_folds.csv",
            c / "independent_target.md",
            c / "third.json",
            t / "calibration_summary.csv",
        ]
    },
    "source_totals": {},
    "tests": {},
    "zero": {},
}
maka = {}
for k in ("nine", "four"):
    key = "maka_" + k + ".csv"
    assert sha(raw / key) == sourced[key]["sha256"]
    assert (raw / key).stat().st_size == sourced[key]["bytes"]
    df = pd.read_csv(raw / key, index_col=0).rename(columns={"dsh": "deepseek-harness"})
    df = df.iloc[:, : 9 if k == "nine" else 4]
    result["source_totals"][k] = (
        df.apply(lambda col: col.value_counts()).fillna(0).astype(int).to_dict()
    )
    assert df.index.is_unique and len(df) == 89
    maka[k] = df.replace(
        {"pass": "1", "fail": "0", "passed": "1", "failed": "0", "unscored": np.nan}
    ).astype(float)
f = pd.read_csv(t / "matched_folds.csv")
hub = pd.read_csv(
    raw / "hub.csv.gz",
    usecols=["task", "benchmark", "model", "harness", "effort", "attempt", "verdict", "cost_usd"],
    low_memory=False,
)
hub = hub[
    (hub.effort != "low") & (~hub.model.str.contains("Ripple")) & hub.attempt.isin([1, 2, 3])
].copy()
assert set(hub.verdict) == {"pass", "fail"}
hub["s"] = hub.verdict.eq("pass").astype(int)


def board(panel):
    ff = f[f.panel == panel].set_index("task").sort_index()
    assert ff.index.is_unique and ff.groupby("group").fold.nunique().max() == 1
    b = hub[hub.benchmark == {"hub_tb": "terminal-bench-2.1", "deep": "deep-swe"}[panel]]
    assert not b.duplicated(["model", "task", "harness", "attempt"]).any()
    complete = b.groupby("task").size()
    assert len(b.model.unique()) == 6 and len(b.harness.unique()) == 29
    assert set(complete.index[complete == 6 * 29 * 3]) == set(ff.index)
    a = (
        b[b.task.isin(ff.index)]
        .groupby(["model", "task", "harness"])
        .agg(s=("s", "sum"), cost=("cost_usd", "mean"))
    )
    return ff, a


ff, data = board("hub_tb")
actions = pd.read_csv(t / "apache_actions.csv").set_index(["test", "task", "arm"]).sort_index()
units = pd.read_csv(t / "apache_units.csv").set_index(["test", "task"]).sort_index()
summary = pd.read_csv(t / "apache.csv").set_index(["test", "metric"]).sort_index()


def pair_probs(scores):
    masses = np.zeros_like(scores, dtype=float)
    for i, j in combinations(range(scores.shape[1]), 2):
        win = (1 + np.sign(scores[:, i] - scores[:, j])) / 2
        masses[:, i] += win
        masses[:, j] += 1 - win
    return masses / masses.sum(axis=1, keepdims=True)


def apache(test):
    old = test.startswith("four")
    src = maka["four" if old else "nine"].drop(columns=["maka"])
    if test == "same_three":
        src = src[maka["four"].columns.drop("maka")]
    if test == "without_DSH":
        src = src.drop(columns=["deepseek-harness"])
    y = src.loc[ff.index].sort_index(axis=1)
    y = y.fillna(0) if test == "four_zero" else y.dropna()
    arms = list(y.columns)
    idx = y.index
    folds = ff.loc[idx]
    N, A = y.shape
    Y = y.to_numpy().astype(int)
    d = data.s
    if test != "all_donors":
        d = d[~d.index.get_level_values("model").str.contains("DeepSeek")]
    M = d.index.get_level_values("model").nunique()
    D = d.groupby(["task", "harness"]).sum().unstack().loc[idx, arms].values
    training = np.not_equal.outer(folds.fold.values, folds.fold.values).astype(int)
    Ty = training @ Y
    shortlist = np.argsort(-Ty, axis=1, kind="stable")[:, :5]
    in_top = np.zeros_like(Y)
    np.put_along_axis(in_top, shortlist, 1, axis=1)

    score = 6 * M * Ty + training.sum(axis=1, keepdims=True) * D - training @ D
    score[in_top == 0] = -(10**8)
    best = score.argmax(axis=1)
    global_best = Ty.argmax(axis=1)
    maxD = (D == D.max(axis=1, keepdims=True)).astype(float)
    policy = {
        "vote": pair_probs(D),
        "paired_favorite": pair_probs(Ty),
        "global_fixed": np.eye(A)[global_best],
        "top5": np.eye(A)[best],
        "maximum": maxD / maxD.sum(axis=1, keepdims=True),
    }
    table = actions.loc[test]
    assert list(table.index) == list(pd.MultiIndex.from_product([idx, arms]))
    assert (table.donors == M).all()
    assert np.array_equal(table.group.values, np.repeat(folds.group.values, A))
    assert np.array_equal(table.fold.values, np.repeat(folds.fold.values, A))
    errors = {
        k: int(np.sum(np.abs(table[k].values - v.ravel()) > 1e-10))
        for k, v in dict(policy, shortlisted=in_top).items()
    }
    unit = pd.DataFrame({k: (v * Y).sum(axis=1) for k, v in policy.items()}, index=idx)
    unit["vs_pair"] = unit.vote - unit.paired_favorite
    unit["vs_global"] = unit.vote - unit.global_fixed
    unit["adopt"] = unit.top5 - unit.global_fixed
    unit["maximum_gain"] = unit.maximum - unit.global_fixed
    unit["targeting"] = unit.vote - Y @ policy["vote"].mean(axis=0)
    unit["shuffle_vs_pair"] = unit.vs_pair - unit.targeting
    assert units.loc[test].index.equals(idx)
    assert units.loc[test].group.equals(folds.group)
    error_units = (units.loc[test, unit.columns] - unit).abs().max()
    groups, ind = np.unique(folds.group, return_inverse=True)
    G = len(groups)
    mult = np.random.default_rng(80213).multinomial(G, [1 / G] * G, size=10000)
    weights = mult[:, ind].astype(float)
    weights /= weights.sum(axis=1, keepdims=True)

    def recalc(w):
        w = w / w.sum(axis=1, keepdims=True)
        u = pd.DataFrame(w @ unit.values, columns=unit.columns)
        shuffle = ((w @ Y) * (w @ policy["vote"])).sum(axis=1)
        u["targeting"] = u.vote - shuffle
        u["shuffle_vs_pair"] = shuffle - u.paired_favorite
        return u

    r = recalc(weights)
    eq = recalc((1 / np.bincount(ind)[ind])[None, :]).iloc[0]
    delete = recalc((ind[None, :] != np.arange(G)[:, None]).astype(float))
    rows = pd.DataFrame(
        dict(
            mean=unit.mean(),
            low=r.quantile(0.025),
            high=r.quantile(0.975),
            equal_group=eq,
            delete_min=delete.min(),
            delete_max=delete.max(),
        )
    )
    reported = summary.loc[test]
    assert reported.tasks.eq(N).all() and reported.arms.eq(A).all() and reported.groups.eq(G).all()
    delta = (rows - reported[rows.columns]).abs()
    switched = best != global_best
    switches = {
        idx[i]: [arms[global_best[i]], arms[best[i]], int(unit.adopt.iloc[i])]
        for i in np.flatnonzero(switched)
    }
    print(
        test,
        "changes",
        len(switches),
        "wins",
        int((unit.adopt > 0).sum()),
        "losses",
        int((unit.adopt < 0).sum()),
        "ties on update",
        int(((score == score.max(axis=1)[:, None]).sum(axis=1) > 1).sum()),
    )
    print("actions", errors, "units", error_units.max(), "summary", delta.max().to_dict())
    if (delta.values > 1e-10).any():
        print(delta.loc[(delta > 1e-10).any(axis=1)].to_string())
    assert not any(errors.values()) and error_units.max() < 1e-10 and delta.values.max() < 1e-10
    result["tests"][test] = {
        "n": N,
        "arms": arms,
        "same_usage": float((Y @ policy["vote"].mean(axis=0)).mean()),
        "matched_passes": y.sum().astype(int).to_dict(),
        "switches": switches,
        "action_errors": errors,
        "max_unit_diff": float(error_units.max()),
        "max_summary_diff": delta.max().to_dict(),
        "summary": rows.to_dict("index"),
    }


for name in ("primary", "without_DSH", "all_donors", "same_three", "four", "four_zero"):
    apache(name)
cal = pd.read_csv(t / "calibration_summary.csv")


def zero(panel):
    local_ff, raw_board = board(panel)
    models = sorted(set(raw_board.index.get_level_values("model")))

    def tensor(field):
        return np.stack(
            [
                raw_board.loc[m, field].unstack().loc[local_ff.index].sort_index(axis=1).values
                for m in models
            ]
        )

    passes = tensor("s")
    price = tensor("cost")
    train = np.not_equal.outer(local_ff.fold.values, local_ff.fold.values).astype(int)
    total_other = passes.sum(axis=0, keepdims=True) - passes
    pooled_score = train @ total_other
    local_score = pooled_score + total_other * train.sum(axis=1, keepdims=True)

    def uniform_max(S):
        w = (S == S.max(axis=2, keepdims=True)).astype(float)
        return w / w.sum(axis=2, keepdims=True)

    def score(S):
        return (uniform_max(S) * passes).sum(axis=2).mean(axis=0) / 3

    def cost(S):
        return (uniform_max(S) * price).sum(axis=2).mean(axis=0)

    values = pd.DataFrame(
        {
            "donor": score(pooled_score),
            "local": score(local_score),
            "donor_usd": cost(pooled_score),
            "local_usd": cost(local_score),
            "vote": score(total_other),
        },
        index=local_ff.index,
    )
    values["increment"] = values.local - values.donor
    reported = (
        cal[(cal.panel == panel) & (cal.budget.astype(str) == "0")]
        .set_index("metric")
        .loc[values.columns]
    )
    groups, ind = np.unique(local_ff.group, return_inverse=True)
    eq = values.groupby(local_ff.group).mean().mean()
    delete = pd.DataFrame([values[local_ff.group != g].mean() for g in groups])
    rows = pd.DataFrame(
        dict(mean=values.mean(), equal_group=eq, delete_min=delete.min(), delete_max=delete.max())
    )
    deltas = rows - reported[rows.columns]

    G = len(groups)
    rng = np.random.default_rng(36219)
    block_sum = values.increment.groupby(local_ff.group).sum().values
    block_count = np.bincount(ind)
    draws = []
    for _ in range(20):
        mult = rng.multinomial(G, [1 / G] * G, size=5000)
        draws.append((mult @ block_sum) / (mult @ block_count))
    ci = np.quantile(np.concatenate(draws), [0.025, 0.975]).tolist()
    print(panel, rows.to_string(), deltas.to_string(), ci, sep="\n")
    assert deltas.abs().values.max() < 1e-10
    result["zero"][panel] = {
        "rows": rows.to_dict("index"),
        "errors": deltas.abs().max().to_dict(),
        "independent_ci_increment": ci,
    }


for panel in ("deep", "hub_tb"):
    zero(panel)
out.write_text(json.dumps(result, indent=2))
