"""Assignment, repeat, and cluster calculations. No learning here."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def assign(Y, actions):

    i, j = linear_sum_assignment(Y[:, actions], maximize=True)
    assert np.array_equal(i, np.arange(len(i)))
    return actions[j]


def by_action(Y, a):
    return Y[np.arange(len(a)), a]


def targeting(Y, a):
    q = np.bincount(a, minlength=Y.shape[1]) / len(a)
    return by_action(Y, a) - Y @ q


def split_value(A, B):
    return 0.5 * (by_action(B, A.argmax(1)) + by_action(A, B.argmax(1)))


def residual(A, q):
    w = A - A.mean(0)
    return w - (w @ q)[:, None]


def decomp(Y, a, half=None):
    q = np.bincount(a, minlength=Y.shape[1]) / len(a)
    Z = {
        "value": by_action(Y, a),
        "random": Y @ q,
        "targeting": targeting(Y, a),
        "same_opt": targeting(Y, assign(Y, a)),
    }
    if half is not None:
        A, B = half[..., 0], half[..., 1]
        k = (q > 0).sum()
        H = (residual(A, q) * residual(B, q)) @ q
        c = 2 * (1 - 1 / len(a)) * (1 - q[q > 0].min())
        S = 0.5 * (targeting(B, assign(A, a)) + targeting(A, assign(B, a)))
        Z.update(
            H=H,
            lower=H / c if c else H * 0,
            upper2=(k - 1) * H,
            split_T=S,
            active=np.full(len(a), k),
        )
    return Z


def quota(scores, rate):
    n = len(scores)
    cap = rate * n
    v = np.round(np.asarray(scores), 11)
    cutoff = np.sort(v)[::-1][int(np.ceil(cap)) - 1]
    above = v > cutoff
    ties = v == cutoff
    q = above.astype(float) + ties * (cap - above.sum()) / ties.sum()
    assert np.isclose(q.sum(), cap)
    return q


def summary(g, matrix, names, seed=80213):
    vals = np.asarray(matrix, dtype=float)
    groups, index = np.unique(np.asarray(g), return_inverse=True)
    n = np.bincount(index)
    S = np.zeros((len(n), vals.shape[1]))
    np.add.at(S, index, vals)
    w = np.random.default_rng(seed).multinomial(len(n), np.ones(len(n)) / len(n), size=10000)
    draws = (w @ S) / (w @ n)[:, None]
    loo = (S.sum(0) - S) / (n.sum() - n)[:, None]
    ci = np.quantile(draws, [0.025, 0.975], axis=0)
    table = pd.DataFrame(
        dict(
            metric=names,
            mean=vals.mean(0),
            low=ci[0],
            high=ci[1],
            equal_group=(S / n[:, None]).mean(0),
            delete_min=loo.min(0),
            delete_max=loo.max(0),
        )
    )
    return table, pd.DataFrame(draws, columns=names)


def orig_all(choices, key):

    old = pd.read_csv(
        "../scores/units_" + key + "_complete.csv",
        usecols=["instance_id", "target", "choose_baseline", "choose_transfer"],
    )
    return choices.merge(
        old,
        left_on=["task", "model"],
        right_on=["instance_id", "target"],
        how="left",
        validate="one_to_one",
    )


def agreement(data):
    out = []
    free = []
    for (key, model, g, b), r in data.groupby(["panel", "model", "group", "choose_baseline"]):
        keep = r.choose_transfer == b
        flip = (~keep).to_numpy(int)
        z = r.delta.to_numpy() * (1 - 2 * b)
        q = flip.mean()
        for j in range(len(z)):
            free.append(
                [
                    key,
                    model,
                    g,
                    r.task.iloc[j],
                    int(b),
                    flip[j],
                    z[j],
                    q,
                    z[j] * flip[j],
                    z[j] * q,
                    z[j] * (flip[j] - q),
                    max(z[j], 0),
                    max(z[j], 0) * q,
                ]
            )
        x = r[keep]
        if not len(x):
            continue
        z = x.delta.to_numpy() * (1 - 2 * b)
        za = x.dA.to_numpy() * (1 - 2 * b)
        zb = x.dB.to_numpy() * (1 - 2 * b)
        for rate in [0.05, 0.10, 0.20]:
            Q = {
                m: quota((1 - 2 * b) * x["delta_" + m], rate)
                for m in ["anonymous", "named", "equal", "ridge_a", "ridge_n", "vote", "half"]
            }
            for j in range(len(z)):
                out.append(
                    dict(
                        panel=key,
                        model=model,
                        group=g,
                        task=x.task.iloc[j],
                        baseline=b,
                        quota=rate,
                        random=rate * z[j],
                        d=z[j],
                        latent_square=za[j] * zb[j],
                        **{m: qs[j] * z[j] for m, qs in Q.items()},
                    )
                )
    return pd.DataFrame(
        free,
        columns="panel model group task baseline switch gap freq G M T positive random_positive".split(),
    ), pd.DataFrame(out)
