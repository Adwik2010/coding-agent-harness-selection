# Replication checks

The December 27, 2026 GitHub preparation run used CPython 3.12.15 on Windows with the [pinned packages](extension/requirements.txt). The original study and the replication checks used public records. No model calls were made.

## Source and scope

The source was the anonymous paper’s replication archive, SHA-256 `103c079be5b3a41597392254303cea520cbfac7c78a71a419cd3b28473edc883`. The archive verifier checked all 332 original entries before editing. The 120 evaluator reports, input manifests, protocols, scores, manuscript and other original non-Python files are unchanged.

The Git version adds the [offline summary](summarize.py), [regression tests](tests/) and a [verification command](verify_package.py) that understands two manifests. The [archive manifest](integrity.json) preserves the original digests. The [repository manifest](repository.json) pins that manifest, added files and the cleaned sources. The verifier rejects an override of an archived data file. Git records the digest of the repository manifest itself.

## What was tested

| Check | Observed result |
| --- | --- |
| [Offline tests](tests/) | Nine passed, including replay of the original 273 of 290 count from evaluator IDs and checks for duplicate tasks and missing pairs |
| [Learner tests](extension/code/test_learn.py) | Column invariance, sensitivity to harness identities, target exclusion, copied donors, zero outcomes and ties passed |
| [Main rebuild](extension/run.py) | 449.8 seconds with two workers, including 12 alternate partitions, the figures and 1,118 claim links |
| [Independent numerical replay](extension/evidence/independent.json) | 1,532,709 values on 14 panels, maximum absolute error 3.34 × 10⁻¹³ |
| [Paired checks](extension/code/paired_replay.py) | 732 comparisons, zero differences reported |
| [Additional raw replay](extension/checks/raw_replay.py) | 13,530 values, maximum absolute error 7.55 × 10⁻¹⁵ |
| [Follow-up suite](extension/checks/reproduce.py) | 218.1 seconds, all 23 CSVs identical. The separate [pair concentration check](extension/checks/pair_concentration.py) reproduced 238, 59 and 6 pairs at the three thresholds |
| [Target exclusion](extension/checks/exclusion.csv) | Across 36 folds, perturbing 18,618 rates left 5,136 actions and 288 choices unchanged. The maximum error across 4,500 inner totals was 3.36 × 10⁻¹³ |
| [Project deletions](extension/tables/refits.csv) | In a separate checkout, the full reference and all 86 refits matched the archived CSV byte for byte. Two workers took 1,057.6 seconds |
| [Category metadata](extension/evidence/replication_categories.csv) | Downloaded again from the pinned upstream revision. All 89 rows matched byte for byte |
| [Offline explorer](extension/Pair-explorer.html) | Both suite totals, the model and harness filters, and reset were checked in Edge. Three selected comparisons matched the [exported table](extension/tables/explorer.csv) |

The main and follow-up runs used a local cache of hash-verified source data. Timings overlap across separate checkouts and depend on the machine. The results check covers every CSV, all three plots in both formats and the explorer. Some files are retained inputs. Five JSON receipts change during the main rebuild because of run times, code hashes and downstream receipt references. Original receipts remain in Git.

For an additional cross-check, the earlier two-harness study ran separately from its original archive. All five [historical score tables](scores/) matched this repository byte for byte. Its independent calculation found zero choice discrepancies and checked 712 score cells. This repository uses those frozen scores as inputs to the expanded study. The earlier training pipeline is outside this package.

## Maintenance

Use the [rebuild commands](README.md#rebuild-the-analysis) in a spare checkout. Run `ruff format --check .` and `ruff check .` with Ruff 0.17.8 for formatting, import and Python error checks. The [configuration](ruff.toml) keeps the [fold generator](extension/code/groups.py) outside the formatter and linter because its exact bytes are part of the [scientific lock](extension/controls/lock.json). The analysis verifies its digest before loading panels.

All 58 ordinary Python comments were removed. The explorer template retains the JavaScript marker `/*PAYLOAD*/` because [the generator](extension/code/explore.py) replaces it with the archived results. The count excludes runtime docstrings, prose, strings and generated output.
