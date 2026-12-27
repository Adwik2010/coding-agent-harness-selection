"""Independent raw-trial arithmetic check using saved outer folds and §V actions."""

from pathlib import Path
import hashlib
import json
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parents[1]
cache = Path(os.getenv("X_DATA", root / "external_inputs"))


def manifest(file):
    return json.loads((root / file).read_text(encoding="utf8"))


def check(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path


for fn, source in [("hub.csv.gz", "sources.json"), ("maka_nine.csv", "controls/maka_sources.json")]:
    check(cache / fn, manifest(source)[fn]["sha256"])
for fn, source in [
    ("controls/folds.csv", "controls/lock.json"),
    ("tables/actions.csv", "tables/predict.json"),
]:
    check(root / fn, manifest(source)["sha256"][fn])
check(root / "tables/matched_folds.csv", manifest("controls/third.json")["folds"])
check(root / "tables/apache_actions.csv", manifest("tables/apache_predict.json")["sha256"])
errors = []


def match(actual, expected):
    x, y = np.array(actual).ravel(), np.array(expected).ravel()
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
    errors.append(np.abs(x - y))


raw = pd.read_csv(
    cache / "hub.csv.gz",
    usecols=["harness", "model", "effort", "benchmark", "task", "attempt", "verdict", "cost_usd"],
)
raw = raw[
    (raw.effort != "low") & ~raw.model.str.contains("Ripple") & raw.verdict.isin(["pass", "fail"])
].copy()
raw["y"] = (raw.verdict == "pass").astype(int)
folds = pd.read_csv(root / "controls/folds.csv")
saved = pd.read_csv(root / "tables/actions.csv")


def weights(group):
    _, id = np.unique(group, return_inverse=True)
    k = id.max() + 1
    draw = np.random.default_rng(80213).multinomial(k, [1 / k] * k, size=10000)[:, id]
    return draw / draw.sum(axis=1, keepdims=True)


def interval(x):
    return np.percentile(100 * x, [2.5, 97.5])


def score(label, v, W):
    print(label, 100 * v.mean(), interval(W @ v.mean(axis=0)))


def pairs(hits, repeat, donor, fold, W, price=None):

    y = hits / repeat
    m, n, k = y.shape
    a, b = np.triu_indices(k, 1)
    favor = np.zeros_like(donor)
    for f in range(6):
        favor[:, fold == f] = hits[:, fold != f].sum(axis=1, keepdims=True)

    def coin(totals):
        return (1 + np.sign(totals[:, :, a] - totals[:, :, b])) / 2

    p, q = coin(donor), coin(favor)
    gap = y[:, :, a] - y[:, :, b]
    vote = (y[:, :, b] + p * gap).mean(axis=2)
    fav = (y[:, :, b] + q * gap).mean(axis=2)
    fixed = np.take_along_axis(y, favor.argmax(axis=2, keepdims=True), axis=2)[:, :, 0]
    print("pair, favorite, global (%)", 100 * vote.mean(), 100 * fav.mean(), 100 * fixed.mean())
    score("pair - favorite", vote - fav, W)
    score("pair - global", vote - fixed, W)
    net = ((p - q) * gap).sum(axis=(0, 1)).round(10)
    print("win tie lose", sum(net > 0), sum(net == 0), sum(net < 0))
    if price is not None:
        print(
            "USD pair / global",
            (price[:, :, b] + p * (price[:, :, a] - price[:, :, b])).mean(),
            np.take_along_axis(price, favor.argmax(axis=2, keepdims=True), axis=2).mean(),
        )

    shuffle = np.einsum("mip,mjp->ij", p, gap, optimize=True) / (m * len(a)) + y[:, :, b].mean(
        axis=(0, 2)
    )
    boot = W @ vote.mean(axis=0) - ((W @ shuffle) * W).sum(axis=1)
    print("pair - same usage", 100 * (vote.mean() - shuffle.mean()), interval(boot))
    return vote, fav, fixed, ((p - q) * gap).mean(axis=1), shuffle.mean(axis=0)


for panel, benchmark, n, ng in [
    ("deep", "deep-swe", 107, 86),
    ("hub_tb", "terminal-bench-2.1", 86, 16),
]:
    r = raw[raw.benchmark == benchmark]
    models, arms = [sorted(r[c].unique()) for c in ("model", "harness")]
    assert (len(models), len(arms)) == (6, 29)
    assert not r.duplicated(["model", "task", "harness", "attempt"]).any()
    assert set(r.attempt) == {1, 2, 3}
    sizes = r.groupby("task").size()
    tasks = sizes.index[sizes == 522].tolist()
    assert len(tasks) == n and len(sizes) == n + 1
    print(panel, n, "tasks, dropped", sizes[sizes != 522].to_dict())
    f = folds[folds.panel == panel].set_index("task")
    assert (
        sorted(f.index) == tasks
        and f.groupby("group").fold.nunique().max() == 1
        and f.group.nunique() == ng
    )
    f = f.loc[tasks]
    names_file = "deep_groups.csv" if panel == "deep" else "replication_categories.csv"
    groups = pd.read_csv(root / "evidence" / names_file, index_col=0)
    assert (groups.loc[tasks].iloc[:, 0] == f.group).all()
    matched = pd.read_csv(root / "tables/matched_folds.csv")
    assert f.equals(matched[matched.panel == panel].set_index("task").loc[tasks])
    fold, W = f.fold.to_numpy(), weights(f.group)
    key = pd.MultiIndex.from_product([models, tasks, arms], names=["model", "task", "harness"])
    s = r.groupby(key.names).agg({"y": "sum", "cost_usd": "mean"}).loc[key]
    hits = s.y.to_numpy().reshape(6, n, 29)
    cost = s.cost_usd.to_numpy().reshape(hits.shape)
    donors = hits.sum(axis=0) - hits
    index = pd.MultiIndex.from_product([models, tasks])

    def ordered(table):
        return table[table.panel == panel].set_index(["model", "task"]).loc[index]

    picks = ordered(saved)
    assert (picks.fold.to_numpy().reshape(6, n) == fold).all()

    def chosen(name):
        return np.array([arms.index(h) for h in picks[name]]).reshape(6, n)

    x, t = np.indices((6, n))
    if panel == "deep":
        units = ordered(
            pd.read_csv(
                root / "tables/units.csv",
                usecols=[
                    "panel",
                    "model",
                    "task",
                    "primary",
                    "named_value",
                    "anonymous_value",
                    "global_value",
                    "equal_value",
                ],
            )
        )
        A, B = chosen("named"), chosen("anonymous")
        d = hits[x, t, A] - hits[x, t, B]
        print(
            "diff, positive, negative, ties, passes +/-",
            (A != B).sum(),
            (d > 0).sum(),
            (d < 0).sum(),
            ((d == 0) & (A != B)).sum(),
            d[d > 0].sum(),
            d[d < 0].sum(),
        )
        for name in ["named", "anonymous", "global", "equal"]:
            ix = chosen(name)
            match(hits[x, t, ix] / 3, units[name + "_value"])
            print(
                name, hits[x, t, ix].sum(), 100 * hits[x, t, ix].mean() / 3, cost[x, t, ix].mean()
            )
        match(d / 3, units.primary)
        score("primary", d / 3, W)
        score("named - global", (hits[x, t, A] - hits[x, t, chosen("global")]) / 3, W)
    vote, fav, g, by_pair, shuffle = pairs(hits, 3, donors, fold, W, cost)
    match(g * 3, hits[x, t, chosen("global")])
    base = ordered(pd.read_csv(root / "tables/binary_units.csv"))
    match(fav, base.global_value)
    match(vote - fav, base.vote_total)
    by = pd.read_csv(root / "tables/binary_arms.csv")
    pa = [(m, arms[a], arms[b]) for m in models for a, b in zip(*np.triu_indices(29, 1))]
    match(by_pair, by[by.panel == panel].set_index(["model", "first", "second"]).loc[pa].vote)
    by = pd.read_csv(root / "tables/transport_units.csv")
    tr = by[by.panel == panel].set_index("task").loc[tasks]
    match(vote.mean(axis=0), tr.pair_value)
    match(shuffle, tr.pair_random)
    pooled = np.zeros_like(hits)
    local = np.zeros_like(hits)
    for i in range(6):
        test = fold == i
        train = donors[:, ~test].sum(axis=1, keepdims=True)
        pooled[:, test] = train
        local[:, test] = train + donors[:, test] * (~test).sum()

    def tied(z):
        top = z == z.max(axis=2, keepdims=True)
        return top / top.sum(axis=2, keepdims=True)

    inc = tied(local) - tied(pooled)
    score("zero calibration", (inc * hits).sum(axis=2) / 3, W)
    base = ordered(pd.read_csv(root / "tables/calibration_units.csv").query('budget=="0"'))
    match((inc * hits).sum(axis=2) / 3, base.increment)
    for z in [pooled, local]:
        print(
            "accuracy USD",
            100 * (tied(z) * hits).sum(axis=2).mean() / 3,
            (tied(z) * cost).sum(axis=2).mean(),
        )

apache = (
    pd.read_csv(cache / "maka_nine.csv")
    .set_index("task")
    .rename(columns={"dsh": "deepseek-harness"})
    .drop(columns="maka")
)
assert apache.index.is_unique and len(apache.columns) == 8
names = sorted(apache.columns)
apache = apache.loc[tasks, names]
assert set(apache.to_numpy().flatten()) == {"pass", "fail"}
y = (apache == "pass").to_numpy(dtype=int)
don = hits[["deepseek" not in m.lower() for m in models]].sum(axis=0)[
    :, [arms.index(h) for h in names]
]
print("Maka")
v, b, g, _, shuff = pairs(y[None], 1, don[None], fold, W)
ref = (
    pd.read_csv(root / "tables/apache_units.csv")
    .query("test=='primary'")
    .set_index("task")
    .loc[tasks]
)
for label, values in [
    ("vote", v),
    ("paired_favorite", b),
    ("global_fixed", g),
    ("targeting", v - shuff),
]:
    match(ref[label], values)

top5 = np.zeros(n, dtype=int)
for f in range(6):
    test = fold == f
    tr = y[~test].sum(axis=0)
    shortlist = np.argsort(-tr, kind="stable")[:5]
    assert names[shortlist[0]] == "codex"
    z = 30 * tr + don[test] * (~test).sum() - don[~test].sum(axis=0)
    z[:, np.setdiff1d(np.arange(8), shortlist)] = -100000
    top5[test] = z.argmax(axis=1)
win = y[np.arange(n), top5]
match(win, ref.top5)
print(
    "top 5 changed, helped, hurt, solved",
    sum(top5 != names.index("codex")),
    sum(win > g[0]),
    sum(win < g[0]),
    sum(win),
)
score("top 5 - global", win - g, W)
print("Compared values and maximum absolute error", sum(map(len, errors)), max(map(max, errors)))
