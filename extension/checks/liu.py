"""Held-out projects on Liu and Han's public table. Standalone implementation, no upstream code."""

import os
import hashlib
import json
import io
import collections
import itertools
import csv
import requests
from pathlib import Path

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(n):
    return json.loads((out / n).read_text(encoding="utf8"))


assert digest(out / "liu_plan.md") == read("liu_plan.json")["plan"]


def put(d, n):
    p = out / ("liu_" + n + ".csv")
    d.to_csv(p, index=False, lineterminator="\n", float_format="%.14g")
    return digest(p)


def source(name):
    f = Path(os.getenv("X_DATA", "external_inputs")) / name
    r = read("liu_receipts.json")[name]
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        u = requests.get(r["url"], timeout=60)
        u.raise_for_status()
        assert hashlib.sha256(u.content).hexdigest() == r["sha256"]
        f.write_bytes(u.content)
        f.chmod(0o444)
    assert digest(f) == r["sha256"]
    return list(csv.DictReader(io.StringIO(f.read_text(encoding="utf8"))))


a, b = source("liu1.csv"), source("liu2.csv")
assert len(a) == 8032 and len(b) == 8462
excluded = set(
    "NetworkConnectionError AgentSetupTimeoutError RuntimeError CancelledError OpenCodeStartupHang OpenCodeStartupError AgentVerifierOverlap VerifierTimeoutError verifier_incomplete VerifierUvMissing RewardFileNotFoundError ApiQuotaOrAuthError AgentIncomplete cc_api_error".split()
)


def valid(r):
    return int(r["scored"] == "1" and r["exception_type"] not in excluded)


def stamp(r):
    return r["finished_at"]


def positive(s):
    return int(float(s or 1))


arms = ["claude-code", "mini-swe-agent", "opencode"]
allowed = "qwen3.6-35b-a3b qwen3.8-27b ds-v4-flash glm-5.3-flash hy4-preview".split()
buckets = collections.defaultdict(list)
packed = set()
for r in a:
    if (
        r["exclude"] == "1"
        or r["arm"] not in ["control-nw", "control-nw-rg"]
        or r["harness"] not in arms
        or r["model"] not in allowed
        or r["subset"] not in ["pool447", "hard45"]
    ):
        continue
    if r["arm"].endswith("-rg") and r["harness"] != "opencode":
        continue
    key = (r["subset"], r["model"], r["harness"], r["arm"], positive(r["repeat"]))
    buckets[key, r["task"]].append(r)
    if positive(r["attempt"]) >= 2:
        packed.add((key, r["job"]))
obs = {}
for (key, t), rows in buckets.items():
    s, m, h, u, i = key
    trials = {positive(r["attempt"]): r for r in rows if (key, r["job"]) in packed}
    if not trials:
        trials[i] = max(rows, key=lambda r: (valid(r), stamp(r)))
    else:
        repair = max(
            (r for r in rows if (key, r["job"]) not in packed and valid(r)), key=stamp, default=None
        )
        if repair:
            trials.setdefault(1, repair)
            trials = {j: r if valid(r) else repair for j, r in trials.items()}
    for j, r in trials.items():
        obs[s, m, h, u, j, t] = (
            valid(r),
            int(float(r["reward"] or 0) >= 1),
            r["job"],
            r["trial_id"],
        )
present = {(s, m, h, u) for (s, m, h, u, j, t), r in obs.items() if j == 1 and r[0]}
data = []
for (s, m, h, u, j, t), r in obs.items():
    best = "control-nw-rg" if (s, m, h, "control-nw-rg") in present else "control-nw"
    if u == best and (s, m, h, u) in present:
        data.append((s, m, h, j, t, *r, 1))
for r in b:
    if not r["experiment"].startswith("swe_"):
        continue
    data.append(
        (
            r["subset"],
            r["model"],
            r["harness"],
            int(r["run"]),
            r["task"],
            int(r["usable"]),
            int(r["passed"] == "1"),
            r["job"],
            r["trial"],
            2,
        )
    )
c = pd.DataFrame(data, columns="subset model arm run task ok y job trial source".split())
assert not c.duplicated(["subset", "model", "arm", "run", "task"]).any()
e = c[c.ok == 1].drop_duplicates(["source", "task", "model", "arm", "job", "trial"])
put(c.groupby(["subset", "model", "arm", "run"]).ok.agg(["sum", "size"]).reset_index(), "coverage")
print("duplicate usable repairs removed", int(c.ok.sum() - len(e)))
units = []
summary = []
totals = []
for s in ["pool447", "hard45"]:
    z = e[e.subset == s]
    cov = z.groupby(["model", "arm"]).task.nunique().unstack().reindex(columns=arms).fillna(0)
    M = sorted(cov.index[cov.min(axis=1) >= (300 if s == "pool447" else 1)])
    assert len(M) >= (3 if s == "pool447" else 7)
    cells = z[z.model.isin(M)].groupby(["task", "model", "arm"]).y.agg(["size", "mean"])
    T = sorted(i for i, n in cells.groupby(level=0).size().items() if n == len(arms) * len(M))
    repo = np.array([t.rsplit("-", 1)[0].replace("__", "/") for t in T])
    assert all(t.rsplit("-", 1)[1].isdigit() and "__" in t for t in T)
    assert s != "pool447" or (len(T) >= 100 and len(set(repo)) >= 6)
    dat = cells.reindex(pd.MultiIndex.from_product([T, M, arms]))
    y = dat["mean"].to_numpy().reshape(len(T), len(M), 3)
    assert np.isfinite(y).all()
    totals.append(
        [
            s,
            len(T),
            len(set(repo)),
            len(M),
            int(dat["size"].sum()),
            dat["size"].min(),
            dat["size"].max(),
        ]
    )
    for j, m in enumerate(M):
        donors = np.delete(y, j, axis=1).mean(1)
        for g in sorted(set(repo)):
            test = repo == g
            base = y[~test, j].mean(0)
            new = base + 0.5 * (donors[test] - donors[~test].mean(0))
            for i, k in zip(np.where(test)[0], new.round(12).argmax(1)):
                units.append([s, T[i], g, m, arms[base.round(12).argmax()], arms[k]])
    npair = 3
    W = pd.get_dummies(repo).values.astype(float)
    q = W.shape[1]
    D = np.random.default_rng(82601).multinomial(q, [1 / q] * q, size=10000) @ W.T
    D /= D.sum(1)[:, None]
    summary.append((s, T, M, repo, y, D))
a = pd.DataFrame(units, columns="subset task group model global_arm half_arm".split())
q = put(a, "actions")
(out / "liu_actions.sha256").write_text(q + "\n", encoding="ascii", newline="\n")
put(
    pd.DataFrame(totals, columns="subset issues projects targets trials min max".split()), "support"
)
assert q == digest(out / "liu_actions.csv")
a = pd.read_csv(out / "liu_actions.csv")
rows = []
scores = []
for s, T, M, repo, y, D in summary:
    W = np.vstack([np.ones(len(T)) / len(T), D])
    R = []
    for j, m in enumerate(M):
        r = a[(a.subset == s) & (a.model == m)].set_index("task").loc[T].reset_index()
        di = np.delete(y, j, axis=1).mean(1)
        v = y[:, j]
        for h in ["global", "half"]:
            r[h] = v[np.arange(len(T)), r[h + "_arm"].map(arms.index)]
        r["gain"] = r.half - r["global"]
        P = []
        B = []
        for h, k in itertools.combinations(range(3), 2):
            vote = (np.sign((di[:, h] - di[:, k]).round(12)) + 1) / 2
            dif = v[:, h] - v[:, k]
            take = np.array([(np.sign(np.round(dif[repo != g].mean(), 12)) + 1) / 2 for g in repo])
            P.append(W @ (vote * dif) - (W @ vote) * (W @ dif))
            B.append(W @ ((vote - take) * dif))
        R.append(
            np.c_[
                W @ r["global"].values,
                W @ r.half.values,
                W @ r.gain.values,
                np.mean(P, axis=0),
                np.mean(B, axis=0),
            ]
        )
        scores.append(r)
    for m, res in zip(M + ["all"], R + [np.mean(R, axis=0)]):
        for key, obs, l, h in zip(
            ["global", "half", "gain", "targeting", "vote_gain"],
            res[0],
            *np.quantile(res[1:], [0.025, 0.975], axis=0),
        ):
            rows.append((s, m, key, obs, l, h))
r = pd.DataFrame(rows, columns="subset model metric value low high".split())
put(r, "estimates")
put(pd.concat(scores), "scores")
print(totals)
print(r[r.model == "all"].to_string(index=False))
