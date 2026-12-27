"""Independent numerical audit. Run from extension directory with the local Python venv."""

import os

for t in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[t] = "1"
import csv
import hashlib
import itertools
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

root = Path(os.getenv("X_DATA", "external_inputs"))
A = ["claude-code", "mini-swe-agent", "opencode"]
bad = set(
    """NetworkConnectionError AgentSetupTimeoutError RuntimeError CancelledError
OpenCodeStartupHang OpenCodeStartupError AgentVerifierOverlap VerifierTimeoutError
verifier_incomplete VerifierUvMissing RewardFileNotFoundError ApiQuotaOrAuthError
AgentIncomplete cc_api_error""".split()
)


def read(f):
    with f.open(encoding="utf8", newline="") as src:
        yield from csv.DictReader(src)


def usable(r):
    return r["scored"] == "1" and r["exception_type"] not in bad


def audit(s):

    first = defaultdict(list)
    packed = set()
    for r in read(root / "liu1.csv"):
        m, a = r["model"], r["harness"]
        if r["subset"] != s or r["exclude"] == "1" or a not in A or m == "opus5":
            continue
        if r["arm"] != ("control-nw-rg" if a == A[-1] else "control-nw"):
            continue
        if int(r["attempt"]) > 1:
            packed.add(r["job"])
        first[m, a, r["task"], int(r["repeat"])].append(r)
    chosen = {}
    for (m, a, t, k), rs in first.items():
        base = {int(r["attempt"]): r for r in rs if r["job"] in packed}
        fallback = [r for r in rs if r["job"] not in packed]
        best = max(fallback, key=lambda r: (usable(r), r["finished_at"]), default=None)
        for n in base.keys() if base else [k]:
            b = base.get(n)
            row = b if b and usable(b) else best if best and usable(best) else b or best
            chosen[m, a, t, n] = (
                row["trial_id"],
                int(float(row["reward"]) >= 1) if usable(row) else None,
            )
    for r in read(root / "liu2.csv"):
        if r["subset"] != s or not r["experiment"].startswith("swe_"):
            continue
        key = (r["model"], r["harness"], r["task"], int(r["run"]))
        assert key not in chosen
        chosen[key] = (r["trial"], int(r["passed"]) if r["usable"] == "1" else None)
    ids, coverage = defaultdict(dict), defaultdict(lambda: [0, 0])
    for (m, a, t, n), (i, v) in chosen.items():
        c = coverage[m, a, n]
        c[1] += 1
        if v is not None:
            c[0] += 1
            ids[m, a, t][i] = v
    observed = {(m, a): {t for mm, aa, t in ids if m == mm and a == aa} for m, a, _ in ids}
    M = sorted(
        m
        for m in {m for m, a in observed}
        if min(len(observed.get((m, a), [])) for a in A) >= (300 if s == "pool447" else 1)
    )
    T = sorted(set.intersection(*(observed[m, a] for m in M for a in A)))
    Z = np.array([t.rsplit("-", 1)[0] for t in T])
    G = sorted(set(Z))
    D = [ids[m, a, t] for t in T for m in M for a in A]
    n = Counter(map(len, D))
    assert sum(map(len, D)) == len(set().union(*D))
    assert all(6 % k == 0 for k in n)
    print(s, M, len(T), len(G), sum(map(len, D)), n, Counter(Z))

    X = np.array([sum(d.values()) * (6 // len(d)) for d in D]).reshape(len(T), len(M), 3)
    R = len(M) - 1
    W = np.random.default_rng(82601).multinomial(len(G), [1 / len(G)] * len(G), size=10000)
    W = np.vstack([np.ones(len(G)), W])
    J = np.array([Z == g for g in G], int)
    scale = W @ J.sum(1)

    def avg(z):
        return (W @ (J @ z)) / scale

    vals = []
    for idx, m in enumerate(M):
        x = X[:, idx, :]
        d = X.sum(1) - x
        fav = np.empty(len(T), int)
        half = np.empty_like(fav)
        tr = np.empty_like(x)
        for g in G:
            test = Z == g
            tr[test] = x[~test].sum(0)
            fav[test] = np.argmax(tr[test], axis=1)
            half[test] = np.argmax(
                2 * R * tr[test] + d[test] * (~test).sum() - d[~test].sum(0), axis=1
            )
        gval = avg(x[np.arange(len(T)), fav]) / 6
        hval = avg(x[np.arange(len(T)), half]) / 6
        vote = np.zeros_like(gval)
        target = np.zeros_like(gval)
        for a, b in itertools.combinations(range(3), 2):
            margin = (x[:, a] - x[:, b]) / 6
            select = (1 + np.sign(d[:, a] - d[:, b])) / 2
            prior = (1 + np.sign(tr[:, a] - tr[:, b])) / 2
            vote += avg(margin * (select - prior)) / 3
            target += (avg(margin * select) - avg(margin) * avg(select)) / 3
        vals.append(np.array([gval, hval, hval - gval, target, vote]))
    vals.append(np.mean(vals, axis=0))
    pred = {}
    for m, results in zip(M + ["all"], vals):
        for k, v in zip(["global", "half", "gain", "targeting", "vote_gain"], results):
            pred[m, k] = np.array([v[0], *np.quantile(v[1:], [0.025, 0.975])])
            if m == "all":
                print(s, k, pred[m, k] * 100)

    folder = Path(__file__).resolve().parent
    reported = {
        (r["model"], r["metric"]): np.array([float(r[k]) for k in ["value", "low", "high"]])
        for r in read(folder / "liu_estimates.csv")
        if r["subset"] == s
    }
    assert set(pred) == set(reported)
    counts = {
        (r["model"], r["arm"], int(r["run"])): [int(r["sum"]), int(r["size"])]
        for r in read(folder / "liu_coverage.csv")
        if r["subset"] == s
    }
    assert coverage == counts
    support = next(r for r in read(folder / "liu_support.csv") if r["subset"] == s)
    assert [int(support[k]) for k in ("issues", "projects", "targets", "trials", "min", "max")] == [
        len(T),
        len(G),
        len(M),
        sum(map(len, D)),
        min(n),
        max(n),
    ]
    diff = np.array([abs(pred[k] - reported[k]) for k in pred])
    print("max abs error by column", diff.max(0))
    for k in pred:
        if np.max(abs(pred[k] - reported[k])) > 1e-10:
            print("mismatch", k, pred[k], reported[k])
    return diff.max() < 1e-10


if __name__ == "__main__":
    for k, h in enumerate(
        [
            "c1835f90e7c9b4d09ed1bad86ac0d9533f3f553ce768747345ae12795bedb929",
            "67f594907d504646ec5a40e870cd3297d248cd41ae7d2dc943322684bd6666af",
        ],
        1,
    ):
        assert hashlib.sha256((root / f"liu{k}.csv").read_bytes()).hexdigest() == h
    assert all([audit(s) for s in ("pool447", "hard45")])
