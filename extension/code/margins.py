"""Exploratory conditional reference distribution for pairwise targeting.

Run from the extension directory after transport.py using the cached board.
"""

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

from pathlib import Path
import numpy as np
import pandas as pd
from sources import BASE, read, sha

CHAINS, DRAWS, BURN, GAP, SEED = 4, 256, 96, 12, 314159
OUT = Path("tables")


def write(data, name):
    pd.DataFrame(data).to_csv(
        OUT / ("null_" + name + ".csv"), index=False, lineterminator="\n", float_format="%.15g"
    )


def panels():
    lock = read("controls/lock.json")["sha256"]
    for file in ["sources.json", "controls/folds.csv"]:
        assert sha(file) == lock[file]
    path = BASE / "hub.csv.gz"
    assert sha(path) == read("sources.json")[path.name]["sha256"]
    cols = "task model harness attempt benchmark verdict effort".split()
    data = pd.read_csv(path, usecols=cols, keep_default_na=False)
    data = data[
        (data.attempt != "") & (data.effort != "low") & ~data.model.str.startswith("ricursiveAI/")
    ].copy()
    data["attempt"] = data.attempt.astype(int)
    assert set(data.verdict) == {"pass", "fail"}
    assert set(data.attempt) == {1, 2, 3}
    folds = pd.read_csv("controls/folds.csv")
    for panel, benchmark, n in [("deep", "deep-swe", 107), ("hub_tb", "terminal-bench-2.1", 86)]:
        frame = data[data.benchmark == benchmark]
        index = ["model", "task", "harness", "attempt"]
        assert not frame.duplicated(index).any()
        group = folds[folds.panel == panel].set_index("task").group.sort_index()
        assert group.index.is_unique and group.notna().all()
        counts = frame.groupby("task").size()
        assert set(group.index) == set(counts[counts == 6 * 29 * 3].index)
        assert (len(group), frame.model.nunique(), frame.harness.nunique()) == (n, 6, 29)
        frame = frame[frame.task.isin(group.index)].sort_values(index)
        models = frame.model.unique()
        obs = frame.verdict.eq("pass").to_numpy(dtype=bool).reshape(6, n, 87)
        yield panel, models, group.to_numpy(), obs


def pair(a, direct=False):
    """Six held-out target estimates as fractions. Use integer counts through centering."""
    models, n, cols = a.shape
    k = cols // 3
    y = a.reshape(models, n, k, 3).sum(3, dtype=np.int16)
    d = y.sum(0, dtype=np.int16) - y
    if direct:
        i, j = np.triu_indices(k, 1)
        s = np.sign(d[:, :, i] - d[:, :, j])
        v = (y[:, :, i] - y[:, :, j]) / 3
        return ((s * v).mean(1) - s.mean(1) * v.mean(1)).mean(1) / 2

    w = np.sign(d[:, :, :, None] - d[:, :, None, :]).sum(3, dtype=np.int16)
    z = n * (w * y).sum((1, 2)) - (w.sum(1) * y.sum(1)).sum(1)
    return z / (3 * n * n * k * (k - 1))


class Trades:
    """Sweep over independent random matchings within each model and stratum."""

    def __init__(self, a, groups):
        m, n, c = a.shape
        assert a.dtype == np.bool_ and len(groups) == n
        self.rows = a.sum(2)
        self.blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        self.cols = [a[:, block].sum(1) for block in self.blocks]
        self.row_pool = [np.broadcast_to(b, (m, len(b))) for b in self.blocks if len(b) > 1]
        h = sum(len(b) // 2 for b in self.blocks)
        self.model = np.arange(m)[:, None]
        self.order = np.broadcast_to(np.arange(c), (m, h, c))

    def verify(self, a):
        assert a.dtype == np.bool_ and np.array_equal(a.sum(2), self.rows)
        for b, cols in zip(self.blocks, self.cols):
            assert np.array_equal(a[:, b].sum(1), cols)

    def sweep(self, a, rng):

        pairs = np.concatenate(
            [rng.permuted(pool, axis=1)[:, : 2 * (pool.shape[1] // 2)] for pool in self.row_pool],
            axis=1,
        )
        l, r = pairs[:, ::2], pairs[:, 1::2]
        left = a[self.model, l]
        right = a[self.model, r]
        only = left ^ right
        both = left & right
        take = (left & only).sum(2, keepdims=True)

        perm = rng.permuted(self.order, axis=2)
        ranks = np.take_along_axis(only, perm, axis=2).cumsum(2, dtype=np.int16)
        give_left = np.empty_like(only)
        np.put_along_axis(give_left, perm, ranks <= take, axis=2)
        a[self.model, l] = both | (only & give_left)
        a[self.model, r] = both | (only & ~give_left)


def tests():
    rng = np.random.default_rng(5731)

    x = np.tile(np.array([[1, 0, 0, 0, 1, 0], [0, 1, 1, 1, 1, 0]], bool), (16384, 1, 1))
    t = Trades(x, np.zeros(2))
    t.sweep(x, rng)
    t.verify(x)
    assert x[:, :, 4].all() and not x[:, :, 5].any()
    freq = x[:, 0, :4].mean(0)
    assert np.max(np.abs(freq - 0.25)) < 0.02
    print("Toy frequencies", freq, flush=True)

    a = rng.random((4, 8, 15)) < 0.45
    a[:, 3] = True
    a[:, 1] = False
    a[:, 5, 3:6] = a[:, 5, :3]
    t = Trades(a, np.array([0, 0, 0, 1, 1, 1, 1, 2]))
    for _ in range(32):
        np.testing.assert_allclose(pair(a), pair(a, True), atol=1e-15)
        t.sweep(a, rng)
        t.verify(a)


def lag1(z):
    return np.corrcoef(z[:-1], z[1:])[0, 1]


def summarize(name, obs, chains):
    split = chains.reshape(2 * CHAINS, DRAWS // 2)
    w = split.var(1, ddof=1).mean()
    rhat = np.sqrt(1 - 1 / split.shape[1] + split.mean(1).var(ddof=1) / w)
    batches = chains.reshape(-1, 16).mean(1)
    lo, median, hi = np.quantile(chains, [0.025, 0.5, 0.975])
    return dict(
        panel=name,
        observed=obs,
        draws=chains.size,
        null_mean=chains.mean(),
        null_sd=chains.std(ddof=1),
        null_q025=lo,
        null_median=median,
        null_q975=hi,
        excess=obs - chains.mean(),
        at_least_observed=(chains >= obs).sum(),
        split_rhat=rhat,
        mean_lag1=np.mean([lag1(z) for z in chains]),
        batch_mcse_mean=batches.std(ddof=1) / np.sqrt(batches.size),
    )


def main():
    tests()
    refs = pd.read_csv(OUT / "transport.csv").set_index("panel")
    target = pd.read_csv(OUT / "transport_targets.csv")
    trace, diagnostics, summary = [], [], []
    values, observed = {}, {}
    for panel, models, group, obs in panels():
        scores = pair(obs)
        obs_one = target[target.panel == panel].set_index("model").pair.loc[models]
        np.testing.assert_allclose(scores, pair(obs, True), rtol=0, atol=1e-14)
        np.testing.assert_allclose(scores, obs_one, rtol=0, atol=1e-14)
        assert abs(scores.mean() - refs.loc[panel, "pair"]) < 1e-14
        settings = [(panel, np.zeros(len(group), int))]
        if panel == "hub_tb":
            settings.append(("hub_tb_category", group))
        for name, strata in settings:
            t = Trades(obs, strata)
            chains = np.empty((CHAINS, DRAWS))
            for c in range(CHAINS):
                seed = SEED + len(values) * 1000 + c
                rng = np.random.default_rng(seed)
                a = obs.copy()
                for _ in range(BURN):
                    t.sweep(a, rng)
                t.verify(a)
                distances, moves = [], []
                for i in range(DRAWS):
                    previous = a.copy()
                    for _ in range(GAP):
                        t.sweep(a, rng)
                    t.verify(a)
                    if i == 0:
                        np.testing.assert_allclose(pair(a), pair(a, True), rtol=0, atol=1e-14)
                    s = chains[c, i] = pair(a).mean()
                    distances.append((obs != a).mean())
                    moves.append((previous != a).mean())
                    trace.append(
                        dict(
                            panel=name,
                            chain=c + 1,
                            draw=i + 1,
                            pair=s,
                            changed_from_obs=distances[-1],
                            changed_from_last=moves[-1],
                        )
                    )
                z = chains[c]
                diagnostics.append(
                    dict(
                        panel=name,
                        chain=c + 1,
                        seed=seed,
                        burn=BURN,
                        gap=GAP,
                        draws=DRAWS,
                        strata=len(t.blocks),
                        margin_checks=DRAWS + 1,
                        pair_mean=z.mean(),
                        pair_sd=z.std(ddof=1),
                        lag1=lag1(z),
                        first_half=z[: DRAWS // 2].mean(),
                        last_half=z[DRAWS // 2 :].mean(),
                        changed_from_obs=np.mean(distances),
                        changed_from_last=np.mean(moves),
                    )
                )
                print(name, c + 1, z.mean(), lag1(z), flush=True)
            values[name] = chains
            observed[name] = scores.mean()
            summary.append(summarize(name, scores.mean(), chains))
            write(summary, "summary")
            write(diagnostics, "chains")
            write(trace, "draws")

    summary.append(
        summarize(
            "hub_tb_minus_deep",
            observed["hub_tb"] - observed["deep"],
            values["hub_tb"] - values["deep"],
        )
    )
    write(summary, "summary")


if __name__ == "__main__":
    main()
