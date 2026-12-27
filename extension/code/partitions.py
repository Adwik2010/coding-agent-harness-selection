"""Alternate balanced six-fold project assignments, with full selection repeated."""

import numpy as np
import pandas as pd
from multiprocessing import get_context
from panels import load, emit
from groups import folds
from predict import job


def run(workers=2, N=12):
    p = load()["deep"]
    frozen = pd.read_csv("tables/actions.csv").query("panel=='deep'").set_index(["model", "task"])
    history = []
    mappings = []
    with get_context("spawn").Pool(workers) as pool:
        for s in range(1, N + 1):
            f = folds([str(s) + "/" + x for x in p.g])
            assert all(len(set(f[p.g == g])) == 1 for g in p.g)
            mappings += list(zip([s] * len(f), p.t, p.g, f))
            todo = [(p.key, p.t, p.g, f, p.m, p.h, p.y, m) for m in range(len(p.m))]
            for m, (v, _, _) in enumerate(pool.imap(job, todo)):
                d = pd.DataFrame(v).set_index("task").loc[p.t]
                z = dict(seed=s, model=p.m[m])
                for k in ["named", "anonymous", "equal", "global"]:
                    a = np.searchsorted(p.h, d[k])
                    z[k] = p.y[np.arange(len(a)), m, a].mean()
                    z[k + "_change"] = (
                        d[k].to_numpy() != frozen.loc[p.m[m]].loc[p.t, k].to_numpy()
                    ).mean()
                history.append(z)
            print("Alternate partition", s, flush=True)
    d = pd.DataFrame(history)
    emit(d, "partition_targets.csv")
    emit(pd.DataFrame(mappings, columns=["seed", "task", "group", "fold"]), "partition_map.csv")
    a = d.drop(columns="model").groupby("seed").mean().reset_index()
    a["primary"] = a.named - a.anonymous
    a["matched"] = a.equal - a.anonymous
    a["named_global"] = a.named - a["global"]
    a["matched_global"] = a.equal - a["global"]
    emit(a, "partitions.csv")


if __name__ == "__main__":
    run()
