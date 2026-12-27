"""Matched settings check. Run from extension/ after run.py."""

import sys
import os
import itertools

for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[k] = "1"
sys.path.insert(0, "code")
from pathlib import Path
from sources import fetch, read, sha
import pandas as pd
import numpy as np

out = Path(__file__).resolve().parent


def write(x, name):
    x.to_csv(out / (name + ".csv"), index=False, float_format="%.14g", lineterminator="\n")


plan = read(out / "check.json")
src = fetch("tb.csv")
assert (
    sha(out / "PLAN.md") == plan["plan"]
    and sha(src) == plan["source"]
    and sha("tables/matched_folds.csv") == plan["folds"]
)
d = pd.read_csv(src).query("paper_design").rename(columns={"task_name": "task"})
assert (
    len(d) == 22198
    and d.reward.isin([0, 1]).all()
    and not d.duplicated(["agent", "model", "trial_name"]).any()
)
f = (
    pd.read_csv("tables/matched_folds.csv")
    .query("panel=='terminal'")
    .sort_values("task")
    .reset_index(drop=True)
)
assert (
    f.group.nunique() == 16
    and len(f) == 89
    and f.task.is_unique
    and f.groupby("group").fold.nunique().max() == 1
)
ix = d.groupby(["model", "agent", "task"]).reward.agg(["mean", "size"])


def mod(x):
    a = [k for k in d.model.unique() if k.split("@")[0] == x or k.startswith(x + "-20")]
    assert len(a) == 1, (x, a)
    return a[0]


G = [mod(k) for k in ["gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5-codex"]]
J = [mod(k) for k in ["gemini-2.5-pro", "gemini-2.5-flash"]]
C = [mod(k) for k in ["claude-sonnet-4-5", "claude-haiku-4-5"]]
O = [mod(k) for k in ["claude-opus-4-1", "grok-4-0709"]]
A = ["mini-swe-agent", "openhands", "terminus-2"]
B = ["codex", "mini-swe-agent", "terminus-2"]
blocks = {
    "gpt": (G, B),
    "gemini": (J, ["gemini-cli", "mini-swe-agent"]),
    "claude": (C, ["claude-code", "openhands"]),
    "opus_grok": (O, A[:2]),
    "trio_codex": (G[:3], B),
    "trio_open": (G[:3], A),
    "original": (G[:3] + J + C + O, A),
}


def mix(x, y):
    a = x.round(12)
    mask = a == a.max(axis=1, keepdims=True)
    return (y * mask).sum(1) / mask.sum(1)


units = []
ct = []
for key, (M, H) in blocks.items():
    M, H = sorted(M), sorted(H)
    z = ix.reindex(pd.MultiIndex.from_product([M, H, f.task]))
    assert z.notna().all().all(), z[z["mean"].isna()]
    t = z["mean"].values.reshape(len(M), len(H), len(f)).transpose(0, 2, 1)
    for (m, h), g in z.groupby(level=[0, 1]):
        ct.append((key, m, h, len(g), g["size"].sum(), g["size"].min(), g["size"].max()))
    for j, m in enumerate(M):
        y = t[j]
        x = np.delete(t, j, 0).mean(0)
        for b in sorted(f.fold.unique()):
            r = f.fold.to_numpy() == b
            a = np.broadcast_to(y[~r].mean(0), x[r].shape)
            u = a + 0.5 * (x[r] - x[~r].mean(0))
            yh = y[r]
            i0 = a.round(12).argmax(1)
            i1 = u.round(12).argmax(1)
            v0 = yh[np.arange(len(i0)), i0]
            v1 = yh[np.arange(len(i0)), i1]
            pair = np.mean(
                [
                    mix(x[r][:, [h, k]], yh[:, [h, k]]) - mix(a[:, [h, k]], yh[:, [h, k]])
                    for h, k in itertools.combinations(range(len(H)), 2)
                ],
                axis=0,
            )
            units.append(
                f.loc[r, ["task", "group", "fold"]].assign(
                    block=key,
                    model=m,
                    global_arm=np.array(H)[i0],
                    half_arm=np.array(H)[i1],
                    base=v0,
                    half=v1,
                    gain=v1 - v0,
                    uniform=mix(u, yh) - mix(a, yh),
                    pair=pair,
                )
            )
q = pd.concat(units, ignore_index=True)
ct = pd.DataFrame(ct, columns="block model arm tasks trials min max".split())
write(ct, "matched_counts")
write(q, "matched_units")
orig = q[q.block == "original"]
actual = pd.read_csv("tables/actions.csv").query("panel=='terminal'")
a = orig.merge(actual, on=["task", "model"], validate="1:1", suffixes=("", "_arch"))
assert len(a) == 801 and (a.global_arm == a["global"]).all() and (a.half_arm == a.half_arch).all()
m = q[q.block.isin(["gpt", "gemini", "claude", "opus_grok"])]
assert len(m) == 890
n = q[q.block.isin(["trio_codex", "gemini", "claude", "opus_grok"])]
W = pd.get_dummies(f.group).values.astype(float)
D = np.random.default_rng(82601).multinomial(16, [1 / 16] * 16, size=10000) @ W.T
D /= D.sum(1)[:, None]
summary = []
categories = []
extra = []


def report(k, z):
    a = z.groupby("task")[["base", "half", "gain", "uniform", "pair"]].mean().reindex(f.task)
    assert a.notna().all().all() and z.groupby("task").size().nunique() == 1
    extra.append((k, a))
    changed = z.half_arm != z.global_arm
    for metric, v in a.items():
        lo, hi = np.quantile(D @ v.values, [0.025, 0.975])
        summary.append(
            [
                k,
                metric,
                len(z),
                int(changed.sum()),
                int((z.gain > 0).sum()),
                int((z.gain < 0).sum()),
                int((changed & (z.gain == 0)).sum()),
                v.mean(),
                lo,
                hi,
            ]
        )
    categories.append(z.groupby("group").gain.agg(["size", "mean"]).reset_index().assign(sample=k))


report("matched10", m)
report("matched9", n)
for b, g in q.groupby("block"):
    report(b, g)
for model, z in m.groupby("model"):
    report(model, z)
for model, z in orig.groupby("model"):
    report("original_" + model, z)
for k, m1, m2 in [("swap", "trio_codex", "trio_open"), ("held_targets", "matched9", "original")]:
    e = dict(extra)[m1] - dict(extra)[m2]
    for metric, v in e.items():
        lo, hi = np.quantile(D @ v.values, [0.025, 0.975])
        summary.append(
            [
                k,
                metric,
                len(v) * (3 if k == "swap" else 9),
                None,
                None,
                None,
                None,
                v.mean(),
                lo,
                hi,
            ]
        )
res = pd.DataFrame(
    summary, columns="sample metric n changed helped harmed tied mean low high".split()
)
write(res, "matched")
write(pd.concat(categories), "matched_categories")
print("Matched trials", ct[ct.block.isin(["gpt", "gemini", "claude", "opus_grok"])].trials.sum())
print(res[res.metric.eq("gain") & ~res["sample"].str.contains("@")].to_string(index=False))
