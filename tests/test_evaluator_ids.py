"""Check archived success rates directly against the public evaluator reports."""

import csv
import json
import unittest
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with (ROOT / path).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = read_csv("audit/runs.csv")

    def test_all_run_counts(self):
        self.assertEqual(len(self.runs), 120)
        paths = {row["path"] for row in self.runs}
        self.assertEqual(
            paths, {p.relative_to(ROOT).as_posix() for p in ROOT.glob("sources/reports/*/*.json")}
        )
        for run in self.runs:
            with self.subTest(path=run["path"]):
                report = json.loads((ROOT / run["path"]).read_bytes())
                resolved = set(report["resolved_ids"])
                unresolved = set(report["unresolved_ids"])
                self.assertFalse(resolved & unresolved)
                self.assertEqual(resolved | unresolved, set(report["completed_ids"]))
                self.assertEqual(len(resolved), int(run["resolved"]))
                self.assertEqual(len(unresolved), int(run["explicit_unresolved"]))
                self.assertEqual(len(resolved) + len(unresolved), int(run["evaluated"]))

    def test_complete_cells_and_opportunity(self):
        runs = defaultdict(dict)
        for row in self.runs:
            if row["decoding_setting"] != "greedy":
                continue
            report = json.loads((ROOT / row["path"]).read_bytes())
            labels = {}
            for field in ("resolved_ids", "unresolved_ids", "empty_patch_ids"):
                for task in report[field]:
                    self.assertNotIn(task, labels)
                    labels[task] = field
            runs[row["model"], row["scaffold"]][int(row["run_id"])] = labels

        self.assertEqual(len(runs), 6)
        for cells in runs.values():
            self.assertEqual(set(cells), set(range(10)))
        totals = Counter()
        all_gains = shared_gains = 0
        for unit in read_csv("scores/units_greedy_complete.csv"):
            successes = []
            for harness, field in (("nano-agent", "v_nano"), ("r2e-gym", "v_r2e")):
                trials = runs[unit["target"], harness].values()
                outcomes = Counter(trial[unit["instance_id"]] for trial in trials)
                totals.update(outcomes)
                successes.append(outcomes["resolved_ids"])
                self.assertAlmostEqual(successes[-1] / 10, float(unit[field]))
            gain = max(successes) - successes[int(unit["choose_baseline"])]
            all_gains += gain
            if unit["choose_baseline"] == unit["choose_transfer"]:
                shared_gains += gain

        self.assertEqual(
            totals, Counter(resolved_ids=8553, unresolved_ids=15375, empty_patch_ids=4332)
        )
        self.assertEqual((shared_gains, all_gains), (273, 290))


if __name__ == "__main__":
    unittest.main()
