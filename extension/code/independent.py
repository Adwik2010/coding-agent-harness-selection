"""Rebuild fixed-policy values from the locked trial files, using only pandas and NumPy.

Run in extension/ with X_DATA set to the folder of pinned source files. The script
verifies saved action keys before using their outcomes. No study loaders, learning
code, scoring code, or previously aggregated rewards are used for reconstruction.
"""

from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


T = Path("tables")
DATA = Path(os.environ["X_DATA"])
EPS = 1e-10
SEED, B = 80213, 10_000
BASE = ["task", "model"]
CELL = BASE + ["harness"]
POLICIES = ["global", "anonymous", "named", "equal", "vote", "half", "ridge_a", "ridge_n"]
FIELDS = ["mean", "low", "high", "equal_group", "delete_min", "delete_max"]


def digest(path, expected):
    actual = sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Digest mismatch on {path}")
    return actual


def read_inputs():

    prediction = json.loads((T / "predict.json").read_text())
    pinned = prediction["sha256"]
    digest("controls/lock.json", pinned["controls/lock.json"])
    lock = json.loads(Path("controls/lock.json").read_text())["sha256"]
    for path in ("sources.json", "controls/folds.csv", "controls/protocol.md"):
        digest(path, lock[path])
    for name in ("actions", "selections", "inner"):
        file = f"tables/{name}.csv"
        digest(file, pinned[file])
    sources = json.loads(Path("sources.json").read_text())
    raw = ("hub.csv.gz", "tb.csv", "pair.csv", "live.csv", "live_index.jsonl.xz", "ht.parquet")
    hashes = {f: digest(DATA / f, sources[f]["sha256"]) for f in raw}
    actions = pd.read_csv(T / "actions.csv", keep_default_na=False)
    assert not actions.duplicated(["panel"] + BASE).any()
    return actions, {"actions_sha256": pinned["tables/actions.csv"], "sources_sha256": hashes}


def panels():
    columns = CELL + [
        "effort",
        "benchmark",
        "attempt",
        "verdict",
        "verdict_reason",
        "trial_id",
        "cost_usd",
        "cost_known",
        "reused_from",
        "reward",
    ]
    board = pd.read_csv(DATA / "hub.csv.gz", usecols=columns)
    assert board.trial_id.is_unique and board.trial_id.notna().all()
    assert board.verdict.isin(["pass", "fail", "infra-excluded"]).all()
    assert board.attempt.isna().equals(board.verdict.eq("infra-excluded"))
    board = board[board.effort.ne("low")]
    for benchmark, raw in board.groupby("benchmark"):
        coverage = raw.groupby("model").harness.nunique()
        roster = coverage[coverage.eq(29)].index
        assert len(roster) == 6 and list(coverage[coverage.lt(29)].index) == [
            "ricursiveAI/Ripple-65B-Preview"
        ]
        raw = raw[raw.model.isin(roster)]
        assert raw.groupby("model").effort.nunique().eq(1).all()
        valid = raw[raw.verdict.isin(["pass", "fail"])].copy()
        assert valid.cost_known.eq("yes").all() and valid.cost_usd.notna().all()
        assert (
            valid.attempt.isin([1, 2, 3]).all() and not valid.duplicated(CELL + ["attempt"]).any()
        )
        valid["y"] = valid.verdict.eq("pass").astype(int)
        n = valid.groupby(CELL).size()
        assert len(n) == valid.task.nunique() * 29 * 6
        assert n.value_counts().to_dict() == {3: len(n) - 1, 2: 1}
        missing_key = n[n.lt(3)].index[0]
        match = valid[valid.task.ne(missing_key[0])]
        if benchmark == "deep-swe":
            assert (len(match), match.task.nunique()) == (55_854, 107)
            yield "deep", match, raw, missing_key
            yield "deep_all", valid, None, None
            omitted = {
                "openclaw",
                "claude-code",
                "kimi-code",
                "pi",
                "qwen-code",
                "mini-swe-agent",
                "hermes",
            }
            yield "deep_22", match[~match.harness.isin(omitted)], None, None
            affected = {"deepseek-ai/DeepSeek-V4.1-Flash", "zai-org/GLM-5.3-Flash"}
            yield "deep_4", match[~match.model.isin(affected)], None, None
        else:
            assert benchmark == "terminal-bench-2.1"
            yield "hub_tb", match, None, missing_key

    term = pd.read_csv(DATA / "tb.csv").rename(
        columns={"task_name": "task", "agent": "harness", "reward": "y"}
    )
    term = term[
        term.paper_design & term.harness.isin(["mini-swe-agent", "openhands", "terminus-2"])
    ]
    common = term.groupby("model").harness.nunique()
    term = term[term.model.isin(common[common.eq(3)].index)]
    assert term.model.nunique() == 9 and term.trial_name.is_unique
    yield "terminal", term, None, None

    pair = pd.read_csv(DATA / "pair.csv").rename(
        columns={"instance": "task", "agent": "harness", "solved": "y"}
    )
    assert not pair.duplicated(CELL).any()
    yield "pair", pair, None, None

    live = pd.read_csv(
        DATA / "live.csv",
        usecols=["unit_id", "task_id", "model_id", "harness_id", "result_outcome"],
    )
    index = pd.read_json(DATA / "live_index.jsonl.xz", lines=True)
    live = live.merge(
        index[["unit_id", "model_attempt_origin", "selection_kind"]],
        how="left",
        on="unit_id",
        validate="one_to_one",
    )
    assert live.selection_kind.notna().all()
    live = live.rename(columns={"task_id": "task", "model_id": "model", "harness_id": "harness"})
    live = live[
        live.model.isin(["gpt-oss-20b", "nemotron-nano-3-30b", "qwen3-coder-30b-a3b"])
        & live.harness.isin(["codex-cli", "opencode-cli", "mini-swe-agent", "swe-agent"])
    ]
    assert not live.duplicated(CELL).any() and len(live) == 413 * 12
    live = live[
        live.result_outcome.isin(["success", "failure", "empty_patch", "grader_timeout"])
    ].copy()
    live["y"] = live.result_outcome.eq("success").astype(int)
    for label, rows in (
        ("live", live),
        ("live_orig", live[live.model_attempt_origin.eq("original")]),
        ("live_pres", live[live.selection_kind.eq("preserved_original")]),
    ):
        n = rows.groupby("task").size()
        yield label, rows[rows.task.isin(n[n.eq(12)].index)], None, None

    ht = pd.read_parquet(
        DATA / "ht.parquet",
        use_threads=False,
        columns=CELL + ["study", "benchmark", "trial_id", "score", "cost_usd", "cost_status"],
    )
    ht = ht[ht.study.eq("end-to-end")].rename(columns={"score": "y"})
    for benchmark, rows in ht.groupby("benchmark"):
        assert rows.trial_id.is_unique
        if not rows.cost_status.eq("complete").all():
            rows = rows.drop(columns="cost_usd")
        yield "ht_" + benchmark, rows, None, None


def reconstruct(a, trials):
    """One row per decision. Expand each action list directly to integrate its permutations."""
    assert trials.y.isin([0, 1]).all()
    assert len(a) == trials.task.nunique() * trials.model.nunique()
    assert a.groupby("group").fold.nunique().eq(1).all()
    arms = sorted(trials.harness.unique())
    grid = pd.MultiIndex.from_product(
        [sorted(trials.task.unique()), sorted(trials.model.unique())], names=BASE
    )
    assert grid.difference(pd.MultiIndex.from_frame(a[BASE])).empty
    order = pd.MultiIndex.from_frame(a[BASE])
    gb = trials.groupby(CELL)
    rates = gb.y.mean().unstack().loc[order, arms]
    costs = (
        gb.cost_usd.mean().unstack().loc[order, arms].to_numpy() if "cost_usd" in trials else None
    )
    matrix = rates.to_numpy()
    assert np.isfinite(matrix).all()
    row = np.arange(len(a))
    batches = list(a.groupby(["model", "fold"]).indices.values())
    out = {}
    for pol in POLICIES:
        pick = np.array([arms.index(s) for s in a[pol]])
        chosen = matrix[row, pick]
        shuffled = np.empty(len(a))
        for ix in batches:
            shuffled[ix] = matrix[np.ix_(ix, pick[ix])].mean(axis=1)
        out[pol + "_value"] = chosen
        out[pol + "_random"] = shuffled
        out[pol + "_targeting"] = chosen - shuffled
        out[pol + "_mix"] = shuffled - out["global_value"]
        out[pol + "_gain"] = chosen - out["global_value"]
        if costs is not None:
            out[pol + "_usd"] = costs[row, pick]
    out["changed"] = a.named.ne(a.anonymous).to_numpy(dtype=float)
    out["primary"] = out["named_value"] - out["anonymous_value"]
    out["mix_diff"] = out["named_mix"] - out["anonymous_mix"]
    out["assignment_diff"] = out["named_targeting"] - out["anonymous_targeting"]
    out["ridge_diff"] = out["ridge_n_value"] - out["ridge_a_value"]
    for p in ("equal", "half", "vote"):
        out[p + "_diff"] = out[p + "_value"] - out["anonymous_value"]
    if costs is not None:
        out["delta_usd"] = out["named_usd"] - out["anonymous_usd"]
    assert np.abs(out["primary"] - out["assignment_diff"] - out["mix_diff"]).max() < EPS
    return pd.DataFrame(out), rates


def bootstrap(values, groups):
    by_group = values.groupby(groups, sort=True)
    sums, n = by_group.sum(), by_group.size()
    k = len(n)
    assert list(n.index) == sorted(set(groups))
    counts = np.random.default_rng(SEED).multinomial(k, [1 / k] * k, size=B)
    draws = counts @ sums.to_numpy() / (counts @ n.to_numpy())[:, None]
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    jack = (sums.sum() - sums).div(n.sum() - n, axis=0)
    stats = pd.DataFrame(
        {
            "mean": values.mean(),
            "low": lo,
            "high": hi,
            "equal_group": by_group.mean().mean(),
            "delete_min": jack.min(),
            "delete_max": jack.max(),
        }
    )
    return stats, pd.DataFrame(draws, columns=values.columns)


def compare(calculated, archived):
    """Use absolute errors, including for near-zero quantities. Reject missing values."""
    assert calculated.index.equals(archived.index) and calculated.columns.equals(archived.columns)
    delta = calculated.to_numpy(float) - archived.to_numpy(float)
    worst = float(np.max(np.abs(delta)))
    if not np.isfinite(worst) or worst > EPS:
        raise ValueError(f"Archived check failed with maximum difference {worst}")
    return {"numbers": int(delta.size), "max_abs_error": worst}


def replay_fold(a, rates):

    model, outer = "Qwen/Qwen4-35B-A3B-FP8", 1
    one = a[a.model.eq(model)].set_index("task").sort_index()
    ix = one.index
    t = rates.xs(model, level="model").loc[ix].to_numpy()
    donors = rates[rates.index.get_level_values("model") != model]
    assert donors.groupby(level="task").size().eq(5).all()
    d = donors.groupby(level="task").mean().loc[ix].to_numpy()
    labels = one.fold.to_numpy()
    validation = pd.read_csv(T / "inner.csv")
    validation = validation[
        (validation.panel == "deep") & (validation.model == model) & (validation.outer == outer)
    ]
    totals = validation.groupby("candidate", sort=False).sum(numeric_only=True)
    assert len(totals) == 25 and totals.tasks.eq(89).all()
    fit_ids = np.flatnonzero(labels != outer)
    hold_ids = np.flatnonzero(labels == outer)
    assert set(one.group.iloc[fit_ids]).isdisjoint(one.group.iloc[hold_ids])

    def simple(train, test):
        target_mean = t[train].mean(axis=0)
        scores = {"global": np.tile(target_mean, (len(test), 1)), "vote": d[test]}
        for weight in (0.1, 0.25, 0.5, 1, 2):
            scores[f"shrink{weight}"] = target_mean + weight * (d[test] - d[train].mean(axis=0))
        return {name: np.round(z, 12).argmax(axis=1) for name, z in scores.items()}

    max_error = 0.0
    passes = {}
    for fold in sorted(set(labels[fit_ids])):
        train = fit_ids[labels[fit_ids] != fold]
        test = fit_ids[labels[fit_ids] == fold]
        reported = validation[validation.inner.eq(fold)].set_index("candidate")
        for name, pick in simple(train, test).items():
            gain = t[test, pick].sum()
            assert len(test) == reported.loc[name, "tasks"]
            max_error = max(max_error, abs(float(gain - reported.loc[name, "sum_reward"])))
            passes[name] = passes.get(name, 0) + round(3 * gain)
    assert max_error < EPS

    scores = (totals.sum_reward * 3).round().astype(int)
    assert all(scores[k] == v for k, v in passes.items())
    anon = scores[(scores.index == "global") | scores.index.str.startswith("a_")]
    winners = {"anonymous": anon.idxmax(), "named": scores.idxmax()}
    chosen = pd.read_csv(T / "selections.csv")
    chosen = chosen[(chosen.panel == "deep") & (chosen.model == model) & (chosen.fold == outer)]
    assert len(chosen) == 1 and {k: chosen.iloc[0][k] for k in winners} == winners
    picks = simple(fit_ids, hold_ids)
    test_choices = one.iloc[hold_ids]
    for policy, rule in {
        **winners,
        "global": "global",
        "vote": "vote",
        "half": "shrink0.5",
    }.items():
        assert np.array_equal(
            rates.columns.to_numpy()[picks[rule]], test_choices[policy].to_numpy()
        )
    switches = test_choices[test_choices.named != test_choices.anonymous]
    assert len(switches) > 0
    return {
        "target": model,
        "fold": outer,
        "training_tasks": len(fit_ids),
        "test_tasks": len(hold_ids),
        "overlapping_repositories": 0,
        "inner_folds": 5,
        "recomputed_validation_passes_out_of_267": passes,
        "max_abs_inner_sum_error": max_error,
        "selected": winners,
        "anonymous_top_ties": list(anon.index[anon.eq(anon.max())]),
        "named_top_ties": list(scores.index[scores.eq(scores.max())]),
        "outer_switches": switches[["anonymous", "named"]].to_dict("index"),
        "scope": "Global, Vote and five shrinkage weights refit on raw trial means. "
        "The other 18 candidates enter only through their frozen validation totals.",
    }


def inspect_primary(raw, trials, a, rates, values):
    subset = raw[raw.task.isin(trials.task)]
    assert (
        subset[subset.verdict.ne("infra-excluded")]
        .trial_id.sort_values()
        .equals(trials.trial_id.sort_values())
    )
    key = ("anko-default-function-arguments", "deepseek-ai/DeepSeek-V4.1-Flash", "deepseek-harness")
    target = a.index[(a.task == key[0]) & (a.model == key[1])].item()
    assert a.loc[target, "named"] == key[2]
    example = subset[
        (subset.task == key[0]) & (subset.model == key[1]) & (subset.harness == key[2])
    ]
    records = []
    for row in example.sort_values("attempt").itertuples():
        kept = row.trial_id in set(trials.loc[trials.task.eq(key[0]), "trial_id"])
        assert kept == (row.verdict != "infra-excluded")
        records.append(
            {
                "trial_id": row.trial_id,
                "attempt": int(row.attempt) if kept else None,
                "verdict": row.verdict,
                "reason": row.verdict_reason,
                "retained": kept,
            }
        )
    assert [r["verdict"] for r in records] == ["pass", "pass", "fail", "infra-excluded"]
    included = example[example.attempt.notna()]
    assert np.isclose(values.loc[target, "named_value"], 2 / 3, rtol=0, atol=EPS)
    assert abs(values.loc[target, "named_usd"] - included.cost_usd.mean()) < EPS
    return {
        "efforts": trials.groupby("model").effort.first().to_dict(),
        "retained_verdicts": trials.verdict.value_counts().to_dict(),
        "retained_ids_sha256_newline_joined_sorted": sha256(
            "\n".join(sorted(trials.trial_id)).encode()
        ).hexdigest(),
        "retained_with_reused_from": int(trials.reused_from.notna().sum()),
        "excluded_technical_rows_on_matched_keys": int(subset.verdict.eq("infra-excluded").sum()),
        "example": {
            **dict(zip(CELL, key)),
            "policy": "named",
            "trials": records,
            "value": float(values.loc[target, "named_value"]),
            "usd": float(included.cost_usd.mean()),
        },
        "outer_replay": replay_fold(a, rates),
    }


def main():
    actions, evidence = read_inputs()
    evidence.update(
        {
            "seed": SEED,
            "resamples": B,
            "tolerance": EPS,
            "scale": "Proportions for scores and differences. USD per attempt averaged within a decision.",
            "scope": "External panels and sensitivities. Saved predictions held fixed. "
            "Original development conditions and repeat diagnostics excluded.",
            "panels": {},
        }
    )
    folds = pd.read_csv("controls/folds.csv")
    matched = pd.read_csv(T / "matched_folds.csv")
    intervals = pd.read_csv(T / "intervals.csv").set_index(["panel", "metric"]).sort_index()
    units = pd.read_csv(T / "units.csv", low_memory=False).set_index(["panel"] + BASE).sort_index()
    draws = pd.read_csv(T / "draws.csv").set_index(["panel", "draw"]).sort_index()
    models = pd.read_csv(T / "models.csv").set_index(["panel", "model", "metric"]).sort_index()
    for name, trial, raw, missing in panels():
        a = actions[actions.panel.eq(name)].reset_index(drop=True)
        key = a[["task", "group", "fold"]].drop_duplicates().set_index("task").sort_index()
        ref = matched[matched.panel.eq(name)].set_index("task").sort_index()[["group", "fold"]]
        assert key.equals(ref)
        if name == "deep":
            assert key.equals(
                folds[folds.panel.eq(name)].set_index("task").sort_index()[["group", "fold"]]
            )
        values, rates = reconstruct(a, trial)
        stats, sims = bootstrap(values, a.group)
        fixed = pd.MultiIndex.from_frame(a[BASE])
        scored = units.loc[name]
        assert len(scored) == len(a) and scored.index.is_unique
        scored = scored.loc[fixed].reset_index(drop=True)
        assert scored[POLICIES].equals(a[POLICIES])
        saved_draws = draws.loc[name]
        errors = {
            "intervals": compare(stats, intervals.loc[name].loc[stats.index, FIELDS]),
            "units": compare(values, scored[values.columns]),
            "draws": compare(sims[saved_draws.columns], saved_draws),
        }
        report = {
            "tasks": int(a.task.nunique()),
            "groups": int(a.group.nunique()),
            "targets": int(a.model.nunique()),
            "harnesses": int(trial.harness.nunique()),
            "trials": len(trial),
            "decisions": len(a),
            "checks": errors,
            "changed": int(values.changed.sum()),
            "better": int((values.primary > 0).sum()),
            "worse": int((values.primary < 0).sum()),
            "metrics": list(stats.index),
            "summary": stats.loc[["primary", "mix_diff", "assignment_diff"]].to_dict("index"),
        }
        if missing is not None:
            report["incomplete_cell_removed_with_task"] = dict(zip(CELL, missing))
        if name == "deep":
            report["summary"] = stats.to_dict("index")
            report["provenance"] = inspect_primary(raw, trial, a, rates, values)
            replay = report["provenance"]["outer_replay"]
            errors["inner_sums"] = {
                "numbers": replay["inner_folds"]
                * len(replay["recomputed_validation_passes_out_of_267"]),
                "max_abs_error": replay["max_abs_inner_sum_error"],
            }
            report["targets_primary"] = {}
            for model, rows in a.groupby("model"):
                model_ref = models.loc[(name, model)]
                actual, _ = bootstrap(values.loc[rows.index, model_ref.index], rows.group)
                errors["model_" + model] = compare(actual, model_ref[FIELDS])
                report["targets_primary"][model] = actual.loc["primary"].to_dict()
        evidence["panels"][name] = report
    assert len(evidence["panels"]) == 14
    checks = [
        check for report in evidence["panels"].values() for check in report["checks"].values()
    ]
    evidence["numbers_checked"] = sum(c["numbers"] for c in checks)
    evidence["max_abs_error"] = max(c["max_abs_error"] for c in checks)
    evidence["max_interval_error"] = max(
        r["checks"]["intervals"]["max_abs_error"] for r in evidence["panels"].values()
    )
    evidence["status"] = "passed"
    Path("evidence/independent.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False, default=lambda obj: obj.item()) + "\n",
        encoding="utf8",
    )
    print(
        f"Verified {evidence['numbers_checked']:,} entries across 14 panels. "
        f"Maximum absolute error {evidence['max_abs_error']:.4g}."
    )


if __name__ == "__main__":
    main()
