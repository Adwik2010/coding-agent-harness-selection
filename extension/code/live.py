"""Reconstruct Zarzycki's SWE-bench-Live MultiLang common cohort.

Only the flat result table and the metadata index are inputs. See evidence/live.md.
"""

import json
import lzma

import pandas as pd

from sources import fetch, sha


_MODELS = ("gpt-oss-20b", "nemotron-nano-3-30b", "qwen3-coder-30b-a3b")
_ARMS = ("codex-cli", "mini-swe-agent", "opencode-cli", "swe-agent")
_KEYS = ["unit_id", "task_id", "model_id", "harness_id"]
_SCORES = {"success": 1.0, "failure": 0.0, "empty_patch": 0.0, "grader_timeout": 0.0}
_EXCLUDED = {
    "native_startup_failure",
    "provider_error_censored",
    "ungradable_benchmark_defect",
    "ungraded",
}
_SHA = {
    "live.csv": "08f50cba01562149e339bb944b40b39cd67d48c060006394bfe6c9f6fe110562",
    "live_index.jsonl.xz": "74b9cd6bce266e9c4d7e592dc63761255c417ff6dfddd0fcdcd1ec91b03bf7b9",
}


def _verified(name):
    path = fetch(name)
    if sha(path) != _SHA[name]:
        raise ValueError("Zarzycki release checksum differs for " + name)
    return path


def _read_slots():
    counts = [
        "reported_total_tokens",
        "reported_input_tokens",
        "reported_output_tokens",
        "reported_wall_time_ms",
    ]
    data = pd.read_csv(
        _verified("live.csv"),
        dtype=str,
        keep_default_na=False,
        usecols=_KEYS + counts + ["result_outcome"],
    )

    fields = _KEYS + ["selection_kind", "model_attempt_origin"]
    with lzma.open(_verified("live_index.jsonl.xz"), "rt", encoding="utf-8") as stream:
        index = pd.DataFrame.from_records(
            {key: record[key] for key in fields} for record in map(json.loads, stream)
        )
    if any(len(t) != 8260 or t.unit_id.nunique() != 8260 for t in (data, index)):
        raise ValueError("Expected 8,260 unique assigned slots in each source")
    data = data.merge(index, how="inner", on=_KEYS, validate="one_to_one")
    if len(data) != 8260 or not data.result_outcome.isin(set(_SCORES) | _EXCLUDED).all():
        raise ValueError("Unmatched slots or undocumented outcome label")
    data = data.loc[data.model_id.isin(_MODELS) & data.harness_id.isin(_ARMS)].copy()
    if (
        len(data) != 4956
        or data.task_id.nunique() != 413
        or data.duplicated(["task_id", "model_id", "harness_id"]).any()
    ):
        raise ValueError("Expected 413 tasks crossed with three models and four harnesses")
    if not data.task_id.str.fullmatch(r".+__.+-[0-9]+").all():
        raise ValueError("Task IDs must end in an issue number")
    data["group"] = data.task_id.str.rsplit("-", n=1).str[0]
    if data.group.nunique() != 234:
        raise ValueError("Unexpected repository grouping")

    data["replaced"] = data.model_attempt_origin.eq("selected_correction")
    data["preserved"] = data.selection_kind.eq("preserved_original")
    if (
        not data.model_attempt_origin.isin(["original", "selected_correction"]).all()
        or not data.selection_kind.isin(["preserved_original", "accepted_correction"]).all()
        or (data.replaced & data.preserved).any()
        or data.replaced.sum() != 782
        or data.preserved.sum() != 4077
    ):
        raise ValueError("Unexpected execution or correction provenance")
    eligible = data.result_outcome.isin(_SCORES)
    if eligible.sum() != 4943 or eligible.groupby(data.task_id).all().sum() != 402:
        raise ValueError("Outcome eligibility differs from the documented cohort")

    data[counts] = data[counts].astype("int64")
    if (
        data[counts].le(0).any().any()
        or data.reported_total_tokens.ne(
            data.reported_input_tokens + data.reported_output_tokens
        ).any()
    ):
        raise ValueError("Inconsistent reported resource usage")
    return data


def _format(data):
    return pd.DataFrame(
        {
            "task": data.task_id,
            "model": data.model_id,
            "arm": data.harness_id,
            "run": 1,
            "group": data.group,
            "y": data.result_outcome.map(_SCORES).astype(float),
            "replaced": data.replaced,
            "preserved": data.preserved,
            "tokens": data.reported_total_tokens,
            "wall_ms": data.reported_wall_time_ms,
        }
    ).sort_values(["task", "model", "arm"], ignore_index=True)


def load_live():
    """Return all 4,956 common-cohort assignments. Thirteen have missing y."""
    return _format(_read_slots())
