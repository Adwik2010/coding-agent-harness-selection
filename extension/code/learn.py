"""Fold-pure multi-output learners. No target test rewards enter this module."""

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.linalg import solve
from sklearn.ensemble import ExtraTreesRegressor

GRID = (0.1, 1, 10, 100)
LAM = (0.1, 0.25, 0.5, 1, 2)
SEED = 80213


def center(a):
    return a - a.mean(axis=-1, keepdims=True)


def choose(pred):
    return np.asarray(pred).round(12).argmax(axis=-1)


def representations(d):

    tasks, donors, arms = d.shape
    order = np.lexsort(
        tuple(d[:, j, :] for j in range(donors - 1, -1, -1)) + (d.mean(1).round(12),), axis=1
    )
    sorted_rates = np.take_along_axis(d, order[:, None, :], axis=2)
    anonymous = np.c_[
        sorted_rates.reshape(tasks, donors * arms), sorted_rates.mean(2), sorted_rates.std(2)
    ]
    return anonymous, np.c_[anonymous, center(d).reshape(tasks, donors * arms)], center(d.mean(1))


def extrapolate(X, tr, te, y, name, out, trees=True):
    train = X[tr]
    scale = train.std(0)
    scale[scale < 1e-10] = 1
    train_scaled = (train - train.mean(0)) / scale
    test_scaled = (X[te] - train.mean(0)) / scale
    mean_outcome = y.mean(0)

    centered = y - mean_outcome
    primal = train_scaled.shape[1] <= len(train_scaled)
    gram = train_scaled.T @ train_scaled if primal else train_scaled @ train_scaled.T
    projection = test_scaled if primal else test_scaled @ train_scaled.T
    rhs = train_scaled.T @ centered if primal else centered
    distances = pdist(train_scaled, "sqeuclidean")
    bandwidth = np.median(distances[distances > 1.0e-12]) if (distances > 1.0e-12).any() else 1.0
    kernel = np.exp(-cdist(train_scaled, train_scaled, "sqeuclidean") / (2 * bandwidth))
    test_kernel = np.exp(-cdist(test_scaled, train_scaled, "sqeuclidean") / (2 * bandwidth))
    for tag, system, projector, response in [
        ("lin", gram, projection, rhs),
        ("rbf", kernel, test_kernel, centered),
    ]:
        for penalty in GRID:
            out[name + tag + str(penalty)] = mean_outcome + projector @ solve(
                system + penalty * np.eye(len(system)), response, assume_a="pos", check_finite=False
            )
    if trees:
        forest = ExtraTreesRegressor(
            n_estimators=32, min_samples_leaf=4, max_depth=5, random_state=SEED, n_jobs=1
        )
        out[name + "trees"] = forest.fit(train_scaled, y).predict(test_scaled)


def predict(fx, tr, te, y_train, trees=True):
    anonymous, named, vote = fx
    target = center(y_train)
    out = {"global": np.broadcast_to(target.mean(0), (len(te), target.shape[1]))}
    extrapolate(anonymous, tr, te, target, "a_", out, trees)
    extrapolate(named, tr, te, target, "n_", out, trees)
    out["vote"] = vote[te]
    for weight in LAM:
        out["shrink" + str(weight)] = target.mean(0) + weight * (vote[te] - vote[tr].mean(0))
    return out


def outer(fx, fold, test, y_train, trees=True):
    """y_train is an array for the training rows only, in increasing index order."""
    train_rows = np.flatnonzero(fold != test)
    test_rows = np.flatnonzero(fold == test)
    assert len(y_train) == len(train_rows) and not np.intersect1d(train_rows, test_rows).size
    inner = {}
    reward_sums = {}
    for inner_fold in np.unique(fold[train_rows]):
        keep = fold[train_rows] != inner_fold
        validation = train_rows[~keep]
        pred = predict(fx, train_rows[keep], validation, y_train[keep], trees)
        for method, p in pred.items():
            rewards = y_train[~keep][np.arange(len(validation)), choose(p)]
            inner[method, int(inner_fold)] = (rewards.sum(), len(rewards))
            reward_sums[method] = reward_sums.get(method, 0.0) + rewards.sum()
    assert sum(v[1] for (k, inner_fold), v in inner.items() if k == "global") == len(train_rows)

    def best(keys):
        return max(keys, key=lambda k: round(reward_sums[k] / len(train_rows), 12))

    anonymous = best(k for k in reward_sums if k == "global" or k.startswith("a_"))
    equal = best(k for k in reward_sums if k == "global" or k.startswith("n_"))
    selected = {
        "anonymous": anonymous,
        "named": best(reward_sums),
        "equal": equal,
        "global": "global",
        "vote": "vote",
        "half": "shrink0.5",
        "ridge_a": "a_lin10",
        "ridge_n": "n_lin10",
    }
    pred = predict(fx, train_rows, test_rows, y_train, trees)
    return test_rows, selected, {k: pred[m] for k, m in selected.items()}, inner
