"""Fixed destination quotas. Synthetic matrices only. Run python -B code/theory.py."""

import csv
import os
from itertools import permutations, product
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np
from scipy.optimize import linear_sum_assignment


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def assign(matrix, slots):
    rows, cols = linear_sum_assignment(matrix[:, slots], maximize=True)
    return slots[cols]


def certify(p, counts, den=1, brute=False):
    """p is integer, probabilities are p/den. Only tiny integers in these tests."""
    n, k = p.shape
    m = np.array(counts, dtype=np.int64)
    require(m.sum() == n and len(m) == k and min(m) > 0, "quotas")
    require(p.min() >= 0 and p.max() <= den, "score range")
    slots = np.repeat(np.arange(k), m)
    idx = np.arange(n)
    best = assign(p, slots)
    require(np.array_equal(np.bincount(best), m), "integer allocation")
    optimum = int(p[idx, best].sum())
    if brute:
        require(
            optimum == max(int(p[idx, a].sum()) for a in set(permutations(slots))),
            "brute-force optimum",
        )

    v = n * p - p.sum(axis=0)
    R = n * v - (v @ m)[:, None]
    require(not R.sum(axis=0).any() and not (R @ m).any(), "centering")
    H = int(((R * R) @ m).sum())
    T = n * optimum - int(p.sum(axis=0) @ m)
    differences = v[:, :, None] - v[:, None, :]
    pairs = ((differences**2).sum(axis=0) * m[:, None] * m).sum()
    require(int(pairs) * n == 2 * H, "pairwise identity")
    require(T >= 0 and (T == 0) == (H == 0), "zero equivalence")
    require(T <= den * (n * n - int(m @ m)), "capacity bound")
    require(T * T * n * n <= (k - 1) * H, "upper")
    require(H <= 2 * T * den * n**4, "universal lower")
    C = 2 * (n - 1) * (n - int(min(m))) if k > 1 else n * n
    require(H <= T * den * n * n * C, "finite lower")

    B = den * C + R[:, slots]
    scale = n * den * C
    require(
        B.min() >= 0 and np.all(B.sum(axis=0) == scale) and np.all(B.sum(axis=1) == scale),
        "slot margins",
    )

    require(int((R[:, slots] * p[:, slots]).sum()) * n * n == H, "lower value")
    original = B.copy()
    mass = parts = 0
    while mass < scale:
        rr, cc = linear_sum_assignment((B == 0).astype(int))
        step = int(B[rr, cc].min())
        require(step > 0 and len(rr) == n, "Birkhoff matching")
        B[rr, cc] -= step
        mass += step
        parts += 1
    require(mass == scale and not B.any(), "Birkhoff remainder")
    return dict(
        H=H / (den**2 * n**6),
        optimum=T / (den * n * n),
        lower=H / (den**2 * n**4 * C),
        upper=((k - 1) * H) ** 0.5 / (den * n**3),
        cap=1 - int(m @ m) / n**2,
        max_parts=parts,
        min_slot=int(original.min()) / scale,
    )


def exact_cases():
    for n, k, quotas in [(4, 2, [(1, 3), (2, 2), (3, 1)]), (3, 3, [(1, 1, 1)])]:
        checks = [
            certify(np.array(bits, dtype=np.int64).reshape(n, k), m, brute=True)
            for bits in product([0, 1], repeat=n * k)
            for m in quotas
        ]
        yield dict(
            test="enumerate",
            n=n,
            k=k,
            cases=len(checks),
            max_parts=max(t["max_parts"] for t in checks),
            min_slot=min(t["min_slot"] for t in checks),
        )
    rng = np.random.default_rng(2661)
    for k in (2, 3, 29):
        n = 2 * k
        p = (np.arange(n)[:, None] % k == np.arange(k)).astype(np.int64)
        t = certify(p, [2] * k)
        require(
            abs(t["optimum"] - t["upper"]) < 1e-13 and abs(t["optimum"] - t["cap"]) < 1e-13,
            "upper extremizer",
        )
        yield dict(test="upper_equal", n=n, k=k, cases=1, **t)
        p = np.arange(n)[:, None] + np.arange(k)
        t = certify(p, [2] * k, n + k)
        require(t["optimum"] == 0, "additive outcome")
        yield dict(test="additive", n=n, k=k, cases=1, **t)
        checks = [
            certify(rng.integers(0, 11, (n, k)), 1 + rng.multinomial(k, [1 / k] * k), 10)
            for _ in range(8)
        ]
        yield dict(
            test="random_quotas",
            n=n,
            k=k,
            cases=len(checks),
            max_parts=max(t["max_parts"] for t in checks),
            min_slot=min(t["min_slot"] for t in checks),
        )
    for n, minority in [(4, 2), (20, 3), (100, 1)]:
        p = np.array([[1, 0]] + [[0, 1]] * (n - 1))
        t = certify(p, [n - minority, minority])
        require(abs(t["optimum"] - t["lower"]) < 1e-13, "lower extremizer")
        yield dict(test="lower_equal", n=n, k=2, cases=1, **t)
    for n in (1, 11):
        yield dict(
            test="one_active", n=n, k=1, cases=1, **certify((np.arange(n) % 2)[:, None], [n])
        )


def center(x, q):
    v = x - x.mean(axis=-2, keepdims=True)
    return v - (v @ q)[..., None]


def energy(r, s, q):
    return ((r * s) @ q).mean(axis=-1)


def simulations(k, scenario, depth, cases=400):
    """Fixed n, counts and probabilities. Replicate the execution noise only."""
    n = max(24, 2 * k)
    slots = np.repeat(np.arange(k), n // k)
    q = np.full(k, 1 / k)
    idx = np.arange(n)
    preferred = idx[:, None] % k == np.arange(k)
    p = np.full((n, k), 0.5)
    if scenario == "specialist":
        p = 0.3 + 0.4 * preferred
    h = energy(center(p, q), center(p, q), q)
    optimum = 0.4 * (1 - 1 / k) if scenario == "specialist" else 0.0
    achieved = p[idx, assign(p, slots)].mean() - (p @ q).mean()
    require(abs(optimum - achieved) < 1e-13, "population optimum")
    rng = np.random.default_rng([10471, k, depth, int(scenario == "specialist")])
    half = depth // 2
    cached = scenario == "duplicate"
    runs = rng.random((cases, 1 if cached else depth, n, k)) < p
    if cached:
        runs = np.repeat(runs, depth, axis=1)
    if scenario == "drift" and depth > 1:
        rng = np.random.default_rng([6719, k, depth])
        delta = 0.2 * (2 * preferred.astype(float) - 1)
        probs = np.array([p + delta] * half + [p - delta * half / (depth - half)] * (depth - half))
        require(np.allclose(probs.mean(axis=0), p), "pooled drift mean")
        runs = rng.random((cases, depth, n, k)) < probs
    y = runs.mean(axis=1)
    cy = center(y, q)
    plugin = energy(cy, cy, q)
    noise = (1 - 1 / n) * (p * (1 - p) @ (q * (1 - q))).mean()
    expected = h + noise / (1 if cached else depth)
    if scenario == "drift":
        expected = (1 - 1 / n) * ((probs * (1 - probs)) @ (q * (1 - q))).mean() / depth
    out = dict(
        test=scenario,
        n=n,
        k=k,
        cases=cases,
        repeats=depth,
        H=h,
        optimum=optimum,
        plugin=plugin.mean(),
        plugin_expected=expected,
    )
    require(
        abs(plugin.mean() - expected) <= 6 * plugin.std() / np.sqrt(cases) + 1e-10,
        "plugin expectation",
    )

    def gain(selection, valuation):
        dest = np.array([assign(row, slots) for row in selection])
        chosen = valuation[np.arange(cases)[:, None], idx, dest]
        return (chosen - valuation @ q).mean(axis=1)

    apparent = gain(y, y)
    out["apparent"] = apparent.mean()
    out["apparent_mcse"] = apparent.std(ddof=1) / np.sqrt(cases)
    if depth > 1:
        left = runs[:, :half].mean(axis=1)
        right = runs[:, half:].mean(axis=1)
        cross = energy(center(left, q), center(right, q), q)

        diag = np.zeros(cases)
        for j in range(depth):
            r = center(runs[:, j], q)
            diag += energy(r, r, q)
        pairs = (depth**2 * plugin - diag) / (depth * (depth - 1))
        if scenario == "drift":
            diff = center(delta, q)
            target = -half / (depth - half) * energy(diff, diff, q)
            pairs_target = target / (depth - 1)
        else:
            target = expected if cached else h
            pairs_target = target
        require(
            abs(pairs.mean() - pairs_target) <= 6 * pairs.std() / np.sqrt(cases) + 1e-10,
            "all pair expectation",
        )
        require(
            abs(cross.mean() - target) <= 6 * cross.std() / np.sqrt(cases) + 1e-10,
            "cross moment expectation",
        )
        split = 0.5 * (gain(left, right) + gain(right, left))
        if scenario in ("null", "specialist"):
            require(
                split.mean() <= optimum + 6 * split.std() / np.sqrt(cases) + 1e-10,
                "split vs optimum",
            )
        out.update(
            cross=cross.mean(),
            cross_expected=target,
            cross_mcse=cross.std(ddof=1) / np.sqrt(cases),
            negative_share=(cross < -1e-12).mean(),
            clipped_cross=np.maximum(0, cross).mean(),
            split=split.mean(),
            split_mcse=split.std(ddof=1) / np.sqrt(cases),
            all_pairs=pairs.mean(),
            pairs_expected=pairs_target,
            pairs_mcse=pairs.std(ddof=1) / np.sqrt(cases),
        )
    return out


def main():
    rows = list(exact_cases())
    certs = sum(r["cases"] for r in rows)
    for k in (2, 3, 29):
        for scenario in ("null", "specialist", "duplicate", "drift"):
            for depth in (1, 3, 5, 10):
                if scenario == "drift" and depth == 1:
                    continue
                rows.append(simulations(k, scenario, depth))
    dest = Path(__file__).resolve().parents[1] / "evidence" / "theory.csv"
    dest.parent.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(v, ".11g") if isinstance(v, float) else v for k, v in row.items()}
            )
    print(f"Passed {certs} integer certificates, {len(rows)} rows written")


if __name__ == "__main__":
    main()
