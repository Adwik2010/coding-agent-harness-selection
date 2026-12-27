import numpy as np
import pandas as pd
from panels import emit, load, O
from learn import outer, representations, choose
from sources import save, sha, utc
import time
from multiprocessing import get_context


def job(args):
    key, tasks, groups, folds, models, arms, rates, target = args
    features = representations(np.delete(rates, target, axis=1))
    out = []
    inner = []
    choices = []
    for test in np.unique(folds):
        test_rows, selected, pred, validation = outer(
            features, folds, test, rates[folds != test, target]
        )
        for (candidate, inner_fold), (reward_sum, count) in validation.items():
            inner.append([key, models[target], test, candidate, inner_fold, reward_sum, count])
        choices.append(dict(panel=key, model=models[target], fold=test, **selected))
        actions = {name: choose(a) for name, a in pred.items()}
        for offset, task_index in enumerate(test_rows):
            row = dict(
                panel=key,
                task=tasks[task_index],
                group=groups[task_index],
                model=models[target],
                fold=test,
            )
            for name, selected_arms in actions.items():
                row[name] = arms[selected_arms[offset]]
                if len(arms) == 2:
                    row["delta_" + name] = pred[name][offset, 1] - pred[name][offset, 0]
            out.append(row)
    return out, inner, choices


def run(D, workers=3):
    started = time.perf_counter()
    todo = [(k, p.t, p.g, p.f, p.m, p.h, p.y, m) for k, p in D.items() for m in range(len(p.m))]
    results = []
    cv = []
    choice = []
    with get_context("spawn").Pool(workers) as pool:
        for j, (v, w, a) in enumerate(pool.imap(job, todo)):
            results += v
            cv += w
            choice += a
            if j == 0 or todo[j][0] != todo[j - 1][0]:
                print(
                    "Predict",
                    todo[j][0],
                    round(time.perf_counter() - started, 2),
                    "seconds",
                    flush=True,
                )
    pred = pd.DataFrame(results)
    assert not pred.duplicated(["panel", "task", "model"]).any()
    maps = emit(pred, "actions.csv")
    cvpath = emit(
        pd.DataFrame(cv, columns="panel model outer candidate inner sum_reward tasks".split()),
        "inner.csv",
    )
    ch = emit(pd.DataFrame(choice), "selections.csv")
    save(
        O / "predict.json",
        dict(
            timestamp=utc(),
            sha256={
                str(s).replace(chr(92), "/"): sha(s)
                for s in (
                    maps,
                    cvpath,
                    ch,
                    "code/predict.py",
                    "code/learn.py",
                    "code/panels.py",
                    "code/live.py",
                    "controls/lock.json",
                )
            },
            elapsed=time.perf_counter() - started,
        ),
    )


if __name__ == "__main__":
    run(load(True))
