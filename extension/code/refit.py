"""Stability of the locked procedure to actual project deletions. Exploratory."""

from panels import load, emit
from learn import outer, choose, representations
import numpy as np
import pandas as pd
import time
from multiprocessing import get_context


def fit(args):
    key, omitted, folds, rates, groups = args
    mask = groups != omitted
    folds = folds[mask]
    rates = rates[mask]
    gain = []
    changed = []
    for target in range(rates.shape[1]):
        features = representations(np.delete(rates, target, axis=1))
        for fold in np.unique(folds):
            test_rows, _, predict, _ = outer(features, folds, fold, rates[folds != fold, target])
            named = choose(predict["named"])
            anonymous = choose(predict["anonymous"])
            gain.extend(rates[test_rows, target, named] - rates[test_rows, target, anonymous])
            changed.extend(named != anonymous)
    return key, omitted, len(gain), np.mean(gain), np.mean(changed)


def run(workers=2):
    t = time.perf_counter()
    p = load()["deep"]
    todo = [("deep", g, p.f, p.y, p.g) for g in ["none"] + sorted(set(p.g))]
    result = []
    with get_context("spawn").Pool(workers) as pool:
        for i, row in enumerate(pool.imap(fit, todo)):
            result.append(row)
            if i == 0:
                assert np.isclose(
                    row[3],
                    pd.read_csv("tables/intervals.csv")
                    .query('panel=="deep" and metric=="primary"')["mean"]
                    .iloc[0],
                )
            if i % 5 == 0:
                print(
                    "completed",
                    i + 1,
                    "of",
                    len(todo),
                    "at",
                    round(time.perf_counter() - t, 1),
                    "s",
                    flush=True,
                )
    frame = pd.DataFrame(result, columns=["panel", "omitted", "n", "effect", "change"])
    emit(frame, "refits.csv")
    print(
        "refit range",
        frame.effect.min(),
        frame.effect.max(),
        "time",
        round(time.perf_counter() - t, 1),
    )


if __name__ == "__main__":
    run()
