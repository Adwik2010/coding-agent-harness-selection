# Choosing a harness for a coding agent

[Read the paper](extension/paper/paper.pdf) · [Explore 406 pairs](extension/Pair-explorer.html) · [Inspect the estimates](extension/CLAIMS.csv) · [Replication checks](VALIDATION.md)

A team is switching coding models. It has results from other models on the same issues and a budget of one attempt per issue. Should it choose a harness for each task or keep the new model’s best harness from earlier projects?

**On DeepSWE, keeping the training favorite had the highest observed success rate.** The selector with access to harness identities recorded 932 successes across 1,926 attempts. The training favorite recorded 958. The difference was uncertain.

## Replay the findings offline

From the repository root, run these commands with Python 3.12. No packages, API keys or network access are required.

```sh
python verify_package.py
python summarize.py
python -m unittest discover -s tests
```

The [example](summarize.py) reconstructs the counts from saved decisions, reads the published interval endpoints and averages the pair comparisons. The tests also check the historical rates directly against the 120 included evaluator summaries.

```text
SWE-bench Verified   1383/1413 agreements, 273/290 hindsight gains
DeepSWE              86 projects, 1926 recorded attempts per policy
  Named              932 successes (48.39%)
  Anonymous          925 successes (48.03%)
  Global             958 successes (49.74%)
  Named - Anonymous  +0.363 pp  (95% CI -1.088 to +1.890)
Terminal-Bench 2.1   238/406 pairs beat a shuffle and lost to the favorite
  Mean differences   +1.289 pp vs shuffle, -0.851 pp vs favorite
```

## What changes the decision?

| DeepSWE policy | Information used to choose a harness | Observed success |
| --- | --- | ---: |
| Global | Each target model’s best harness on training projects | 49.74% |
| Anonymous | A choice of 10 rules using training results and donor scores with harness identities hidden | 48.03% |
| Named | A choice of 25 rules that also allow donor scores matched to harness identities | 48.39% |

The [primary comparison](extension/tables/intervals.csv) is Named minus Anonymous. Its **+0.36 percentage point** estimate has a 95% project bootstrap interval from **−1.09 to +1.89**. The study’s practical threshold was +2 points. Against Global, Named averaged **−1.35 points** (−3.31 to +0.80). The expanded menu changes both the features and the available rules. The [matched menu analysis](extension/README.md) addresses that distinction.

![Paired estimates and 95% intervals for the selector comparison and for reassigning the same harness choices across tasks](extension/paper/choice.png)

**Reading the figure.** The left panel compares two selectors. The right panel asks a different question. If a team kept each harness’s usage fixed and shuffled the tasks, how much would it lose? The dashed line marks two percentage points. [Selector estimates](extension/tables/intervals.csv) · [Pair estimates](extension/tables/transport.csv)

On Terminal-Bench 2.1, the rule that followed other models beat that shuffle by 1.29 points on average. It lost 0.85 points to choosing the training favorite within the same pair. [Both signs held for 238 of 406 pairs](extension/checks/reversals.csv), and [six exceeded two points in both directions](extension/checks/pair_concentration.csv). Two models accounted for 90.6% of the loss. The pairs share models, harnesses and tasks.

To inspect one decision, open [Pair-explorer.html](extension/Pair-explorer.html) locally after cloning. Choose a pair, switch between the two suites and compare the vote with the training favorite. The explorer works offline.

## How the study works

- **Historical check.** On [SWE-bench Verified](scores/units_greedy_complete.csv), 273 of 290 extra successes available in hindsight occurred where the donor rule and baseline agreed. The calculation uses ten attempts per harness. It measures missed opportunities with access to the outcomes.
- **Primary study.** DeepSWE covers 107 issues in 86 projects, six rotating target models and 29 harnesses. Every retained cell has three trials. During selection, the target’s outcomes for the held-out projects are hidden. Other models’ results on those same tasks remain available. Inner training folds choose the rule.
- **Uncertainty.** The full run rebuilds 10,000 paired bootstrap draws by project or category, keeping targets and task outcomes together. Intervals condition on the fitted policies and observed models. Scores average the success of the chosen harness across its recorded attempts to estimate one fresh attempt.

These are retrospective results for recurring suites. They leave open how the policies perform on unseen tasks without donor results. Attempt counts are matched. Token usage, cost and latency can differ. Some archives share tasks or executions. See [coverage](extension/tables/support.csv) and [chronology](extension/evidence/chronology.md).

## Rebuild the analysis

Use a **fresh working copy**. The rebuild writes tables, figures and receipts in place. Keep the directory structure intact and leave Python assertions enabled. The tested interpreter is CPython 3.12.15. Create an environment with `python -m venv .venv`, then activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python verify_package.py
python -m pip install -r extension/requirements.txt
cd extension
python code/test_learn.py
python run.py --workers 2
python checks/reproduce.py
python checks/pair_concentration.py
cd ..
python verify_package.py --results
```

- The default run uses local CPUs and retrieves pinned public data on first use. Set `X_DATA` to an absolute directory containing the verified cache and its receipts to reuse prior downloads. Provider availability can change. No model inference or GPU is required.
- To repeat all 86 project deletions, add `--refit` to the main run or run `python code/refit.py` from `extension/` after the main run. Otherwise the archive supplies the existing refit table.
- The last check compares 106 CSVs, six plot files and the explorer byte for byte against the original release. It covers retained inputs as well as regenerated results. A different plotting backend or numerical library may change bytes. The [independent replay](extension/code/independent.py) also checks numerical agreement at a tolerance of `1e-10`.

## Find the evidence

| Question | Files |
| --- | --- |
| Which observations qualified? | [Evaluator reports](sources/reports/) · [Audit](audit/) · [Panel definitions](extension/code/panels.py) |
| How were decisions kept separate from scoring? | [Protocol](extension/controls/protocol.md) · [Folds](extension/controls/folds.csv) · [Learners](extension/code/learn.py) · [Decisions](extension/tables/actions.csv) |
| Can I inspect the estimates? | [Unit scores](extension/tables/units.csv) · [Bootstrap draws](extension/tables/draws.csv) · [Independent check](extension/evidence/independent.json) |
| What happened on other archives? | [Follow-up checks](extension/checks/README.md) · [Claim map](extension/checks/CLAIMS.csv) · [Sensitivity analyses](extension/tables/refits.csv) |
| Where is the paper source? | [LaTeX](extension/paper/paper.tex) · [References](extension/paper/refs.tex) · [Original package guide](START.md) |

## Provenance and reuse

This repository preserves the paper’s replication package, including the earlier two-harness study’s fixed decisions. The [original manifest](integrity.json) records the release digests. The [repository manifest](repository.json) pins the additional files and the cleaned Python sources. The locked fold generator and all original non-Python files retain their release bytes. Historical prediction receipts refer to the original code. The full pipeline writes new prediction receipts before scoring.

The included evaluator summaries come from [ASSERT-KTH](https://huggingface.co/datasets/ASSERT-KTH/agentic-evals-artifacts) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [attribution and transformations](PROVENANCE.md), [Harness Leaderboard and other providers](extension/evidence/sources.md) and [additional data receipts](extension/checks/liu_receipts.json). Source-specific terms apply. External trial caches stay outside Git.

OpenAI Codex designed and ran the analysis, wrote the software, generated the figures and tables, and drafted the manuscript. Separate Codex agents checked the calculations. The [manuscript](extension/paper/paper.pdf) includes a disclosure.
