"""Replay three comparisons from the saved decisions using only the standard library."""

import csv
import math
from itertools import combinations
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def records(name, panel=None):
    with (ROOT / name).open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            if panel is None or row["panel"] == panel:
                yield row


def successes(value, attempts):
    count = float(value) * attempts
    if not 0 <= count <= attempts or not math.isclose(count, round(count), abs_tol=1e-9):
        raise ValueError(f"Invalid rate for {attempts} trials: {value}")
    return round(count)


def original_opportunity():
    agreements = total = on_agreements = 0
    decisions = set()
    for unit in records("scores/units_greedy_complete.csv"):
        key = unit["instance_id"], unit["target"]
        if key in decisions:
            raise ValueError(f"Duplicate decision {key}")
        decisions.add(key)
        arms = [successes(unit[field], 10) for field in ("v_nano", "v_r2e")]
        potential = max(arms) - arms[int(unit["choose_baseline"])]
        total += potential
        if unit["choose_transfer"] == unit["choose_baseline"]:
            agreements += 1
            on_agreements += potential
    return agreements, len(decisions), on_agreements, total


def deep_swe():
    counts = dict.fromkeys(("named", "anonymous", "global"), 0)
    decisions = set()
    projects = set()
    for unit in records("extension/tables/units.csv", "deep"):
        key = unit["task"], unit["model"]
        if key in decisions:
            raise ValueError(f"Duplicate decision {key}")
        decisions.add(key)
        projects.add(unit["group"])
        for policy in counts:
            counts[policy] += successes(unit[f"{policy}_value"], 3)
    tasks, targets = map(set, zip(*decisions))
    if len(decisions) != len(tasks) * len(targets):
        raise ValueError("The DeepSWE panel is incomplete")
    attempts = 3 * len(decisions)
    gain = (counts["named"] - counts["anonymous"]) / attempts
    (interval,) = (
        row
        for row in records("extension/tables/intervals.csv", "deep")
        if row["metric"] == "primary"
    )
    if not math.isclose(gain, float(interval["mean"]), abs_tol=1e-12):
        raise ValueError("Replayed value differs from the archived primary estimate")
    return counts, attempts, gain, float(interval["low"]), float(interval["high"]), len(projects)


def terminal_pairs():
    pairs = list(records("extension/checks/reversals.csv", "hub_tb"))
    keys = {tuple(sorted((row["first"], row["second"]))) for row in pairs}
    arms = sorted({arm for pair in keys for arm in pair})
    if len(keys) != len(pairs) or keys != set(combinations(arms, 2)):
        raise ValueError("Missing or repeated harness pair")
    targeting = [float(row["targeting"]) for row in pairs]
    deployment = [float(row["deployment"]) for row in pairs]
    reversals = sum(t > 1e-10 and d < -1e-10 for t, d in zip(targeting, deployment))
    return fmean(targeting), fmean(deployment), reversals, len(pairs)


def main():
    agreements, decisions, shared, total = original_opportunity()
    print(
        f"SWE-bench Verified   {agreements}/{decisions} agreements, {shared}/{total} hindsight gains"
    )
    counts, attempts, gain, low, high, projects = deep_swe()
    print(f"DeepSWE              {projects} projects, {attempts} recorded attempts per policy")
    for policy, count in counts.items():
        print(f"  {policy.title():<19}{count} successes ({count / attempts:.2%})")
    print(
        f"  Named - Anonymous  {100 * gain:+.3f} pp  (95% CI {100 * low:+.3f} to {100 * high:+.3f})"
    )
    versus_shuffle, versus_favorite, reversals, pairs = terminal_pairs()
    print(f"Terminal-Bench 2.1   {reversals}/{pairs} pairs beat a shuffle and lost to the favorite")
    print(
        f"  Mean differences   {100 * versus_shuffle:+.3f} pp vs shuffle, {100 * versus_favorite:+.3f} pp vs favorite"
    )


if __name__ == "__main__":
    main()
