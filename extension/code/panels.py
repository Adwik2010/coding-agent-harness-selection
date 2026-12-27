"""Audit panel eligibility and convert response archives to aligned arrays."""

from pathlib import Path
import numpy as np
import pandas as pd
from sources import fetch, sha, read
from groups import mapping
from live import load_live
from types import SimpleNamespace

O = Path("tables")


def emit(frame, relative):
    p = O / relative
    p.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(p, index=False, lineterminator="\n", float_format="%.14g")
    return p


def check_lock():
    lock = "controls/lock.json"
    assert sha(lock) == Path("controls/lock.sha256").read_text().strip()
    for name, h in read(lock)["sha256"].items():
        assert sha(name) == h, name


def panels():
    check_lock()
    u = pd.read_csv(fetch("hub.csv.gz"), keep_default_na=False, low_memory=False)
    u = u[(u.effort != "low") & ~u.model.str.startswith("ricursiveAI/")].copy()
    assert set(u.loc[u.attempt != "", "verdict"]) == {"pass", "fail"}
    assert u.trial_id.is_unique
    emit(
        u.groupby(
            [
                "benchmark",
                "model",
                "effort",
                "harness",
                "harness_version",
                "provider",
                "verdict",
                "refill",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="n"),
        "board_audit.csv",
    )
    emit(
        u[u.attempt != ""]
        .groupby(["benchmark", "model", "harness"])
        .agg(
            retained=("attempt", "size"),
            unique_jobs=("run_id", "nunique"),
            reused=("reused_from", lambda x: (x != "").sum()),
        )
        .reset_index(),
        "board_retained.csv",
    )
    u = u[u.attempt != ""].copy()
    u["y"] = u.verdict.eq("pass").astype(float)
    u["run"] = u.attempt.astype(int)
    u["arm"] = u.harness
    assert set(u.run) == {1, 2, 3} and set(u.cost_known) == {"yes"}
    u["usd"] = pd.to_numeric(u.cost_usd)
    u["tokens"] = pd.to_numeric(u.tokens, errors="coerce")
    d = u[u.benchmark == "deep-swe"]
    yield "deep", "deep", d
    yield "deep_all", "deep", d
    yield (
        "deep_22",
        "deep",
        d[
            ~d.arm.isin(
                [
                    "claude-code",
                    "hermes",
                    "kimi-code",
                    "mini-swe-agent",
                    "openclaw",
                    "pi",
                    "qwen-code",
                ]
            )
        ],
    )
    yield "deep_4", "deep", d[~d.model.str.startswith(("deepseek-ai/", "zai-org/"))]
    yield "hub_tb", "hub_tb", u[u.benchmark == "terminal-bench-2.1"]
    t = (
        pd.read_csv(fetch("tb.csv"))
        .query("paper_design")
        .rename(columns={"reward": "y", "agent": "arm", "task_name": "task"})
    )
    assert len(t) == 22198 and not t.duplicated(["arm", "model", "trial_name"]).any()
    t = t[t.arm.isin(["terminus-2", "mini-swe-agent", "openhands"])]
    t = t[t.groupby("model").arm.transform("nunique") == 3].sort_values(
        ["started_at", "trial_name"]
    )
    t["run"] = t.groupby(["task", "model", "arm"]).cumcount() + 1
    assert t.model.nunique() == 9
    yield "terminal", "terminal", t
    l = load_live()
    emit(
        l.groupby(["replaced", "preserved", "model", "arm"])
        .agg(assigned=("task", "size"), eligible=("y", "count"))
        .reset_index(),
        "live_eligibility.csv",
    )
    yield "live", "live", l
    yield "live_orig", "live", l[~l.replaced]
    yield "live_pres", "live", l[l.preserved]
    p = pd.read_csv(fetch("pair.csv")).rename(
        columns={"solved": "y", "agent": "arm", "instance": "task"}
    )
    p["run"] = 1
    yield "pair", "pair", p
    h = pd.read_parquet(
        fetch("ht.parquet"),
        columns=[
            "study",
            "benchmark",
            "task",
            "harness",
            "model",
            "replicate_or_slot",
            "score",
            "cost_usd",
            "cost_status",
            "run_key",
        ],
    )
    h = h[h.study == "end-to-end"].rename(columns={"harness": "arm", "score": "y"})
    assert len(h) == 7092 and h.run_key.is_unique
    for k, z in h.groupby("benchmark"):
        z = z.copy()
        z["run"] = pd.to_numeric(z.replicate_or_slot) if k in ["tb2", "swe"] else 1
        if z.cost_status.eq("complete").all():
            z["usd"] = z.cost_usd
        yield "ht_" + k, "ht_" + k, z
    a = pd.read_csv("../audit/attempts.csv.gz").rename(
        columns={"instance_id": "task", "scaffold": "arm", "success": "y", "run_id": "run"}
    )
    for k, z in a.groupby("decoding_setting"):
        yield k, k, z


def tensor(key, src, x, folds, excluded):
    z = folds[folds.panel == src].set_index("task")[["group", "fold"]].copy()
    if key == "deep_all":
        mapping0 = mapping()[0]
        for t in sorted(set(x.task) - set(z.index)):
            repo = mapping0[t]
            used = z[z.group == repo]
            f = used.fold.iloc[0] if len(used) else z.groupby("fold").size().idxmin()
            z.loc[t] = [repo, int(f)]
    idx = ["task", "model", "arm"]
    assert not x.duplicated(idx + ["run"]).any()
    assert x.y.dropna().isin([0, 1]).all()
    arms = sorted(x.arm.unique())
    models = sorted(x.model.unique())
    assert len(models) >= 3 and len(arms) >= 2
    wantN = {
        "ht_swe": 3,
        "ht_tb2": 3,
        "greedy": 10,
        "recommended": 10,
        "deep": 3,
        "hub_tb": 3,
        "terminal": 3,
    }.get(src, 1)
    minN = 2 if key == "deep_all" else wantN
    full = pd.MultiIndex.from_product([sorted(set(x.task) | set(z.index)), models, arms], names=idx)
    n = x.groupby(idx).y.count().reindex(full, fill_value=0)
    ok = n.groupby(level=0).min().loc[lambda a: a >= minN].index
    for (t, m, h), v in n[n < wantN].items():
        excluded.append([key, t, m, h, v, wantN, t in ok and t in z.index])
    if key not in ["live", "live_orig", "live_pres", "deep_22", "deep_4"]:
        assert set(ok) == set(z.index), (
            key,
            len(ok),
            len(z),
            list(set(ok) - set(z.index))[:2],
            list(set(z.index) - set(ok))[:2],
        )
    z = z[z.index.isin(ok)].sort_index()
    assert z.groupby("group").fold.nunique().max() == 1
    d = x[x.task.isin(z.index)].sort_values(idx + ["run"]).copy()
    assert d.y.notna().all() and d.task.nunique() == len(z)
    counts = d.groupby(idx).size()
    expected = pd.MultiIndex.from_product([z.index, models, arms], names=idx)
    assert counts.index.equals(expected)
    shape = (len(z), len(models), len(arms))
    d["half"] = np.where(d.groupby(idx).cumcount() < d.groupby(idx).y.transform("size") // 2, 0, 1)
    rates = d.groupby(idx).y.mean().to_numpy().reshape(shape)
    halves = (
        None if minN < 2 else d.groupby(idx + ["half"]).y.mean().to_numpy().reshape(shape + (2,))
    )
    cost = {
        k: d.groupby(idx)[k].mean().to_numpy().reshape(shape)
        for k in ["usd", "tokens", "wall_ms", "duration_seconds"]
        if k in d and d[k].notna().all()
    }
    return SimpleNamespace(
        key=key,
        t=z.index.to_numpy(dtype=str),
        g=z.group.to_numpy(dtype=str),
        f=z.fold.to_numpy(dtype=int),
        m=np.asarray(models),
        h=np.asarray(arms),
        y=rates,
        halves=halves,
        cost=cost,
        n=len(d),
        rep=(counts.min(), counts.max()),
    )


def load(write=False):
    F = pd.read_csv("controls/folds.csv")
    excluded = []
    D = {}
    summary = []
    hist = []
    for key, src, x in panels():
        p = tensor(key, src, x, F, excluded)
        D[key] = p
        summary.append(
            [
                key,
                len(x),
                len(x) - x.y.count(),
                p.n,
                len(p.t),
                len(set(p.g)),
                len(p.m),
                len(p.h),
                *p.rep,
            ]
        )
        for i, m in enumerate(p.m):
            for j, h in enumerate(p.h):
                hist.append([key, m, h, p.y[:, i, j].mean()])
    if write:
        emit(
            pd.DataFrame(
                excluded, columns="panel task model arm observed expected_min retained".split()
            ),
            "missing.csv",
        )
        emit(
            pd.DataFrame(
                summary,
                columns="panel rows_input rows_unscored rows_matched tasks groups models arms min_runs max_runs".split(),
            ),
            "support.csv",
        )
        emit(pd.DataFrame(hist, columns="panel model arm mean".split()), "arm_rates.csv")
        emit(
            pd.concat(
                [pd.DataFrame(dict(panel=k, task=p.t, group=p.g, fold=p.f)) for k, p in D.items()]
            ),
            "matched_folds.csv",
        )
    return D


if __name__ == "__main__":
    load(True)
