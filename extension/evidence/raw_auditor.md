# Independent trial-level audit

Verified on 2026-12-26. I read the protocol and source manifest first. The saved prediction manifest existed before I inspected any actions or raw board trials. The standalone program in `outputs/extension/code/independent.py` imports only standard-library modules, NumPy and pandas. It validates the locked data files, folds, predictions, inner totals and selections by their digests. No study loader, scoring script or learning code entered the recomputation.

## Result

All checks passed at an absolute tolerance of 1e-10. The largest discrepancy across the 4,410 interval-table entries was 5.0e-15. The audit compared 1,532,709 numbers in total, including 407,868 decision-level values, 1,120,000 bootstrap draw entries, 396 per-model statistics and 35 validation sums. The largest discrepancy anywhere was 3.34e-13 in an archived validation sum. Exact checks also covered saved action keys, folds, selected arms, and the matched trial set. The machine-readable record is `outputs/extension/evidence/independent.json`.

## DeepSWE

Six full-coverage models and 29 harnesses contributed 55,854 distinct retained attempts on 107 tasks in 86 repositories. Each retained cell has attempts 1, 2 and 3. The task removed for incomplete support was `yaegi-go-embed-directives`, for which RecursiveSI/flint with kimi-code had two attempts. The matched tasks had 24,348 passes, 31,506 failures and 4,453 additional infrastructure exclusions. Of the retained attempts, 528 had a populated reused_from field.

Named averaged 48.39045% and Anonymous averaged 48.02700%. The difference was +0.36345 percentage points with a 95% fixed-policy percentile interval of [−1.08820, +1.89037]. Across 642 decisions, 215 actions changed, with 50 improvements and 38 degradations. Each of 10,000 draws resampled 86 whole repositories, joining all targets using a common multinomial vector and lexicographically ordered groups with NumPy seed 80213. Equal repository weighting gave +0.24332 points and deleting one repository at a time gave +0.10582 to +0.52910 points.

For each target and outer fold I expanded the list of selected actions into columns of trial means, including repeated columns for repeated choices. The mean over those columns is the exact expected reward after a random permutation of assignments. The difference in this expectation was +0.10893 points and the residual assignment difference was +0.25452 points. The average recorded cost per attempt under each chosen configuration was $0.182668 for Named and $0.179104 for Anonymous. The paired difference was +$0.003564 with interval [−$0.006100, +$0.012522].

## Spot checks and scope

For Qwen fold 1, the training and held-out sets contained 89 and 18 tasks with no shared repository. I independently refit Global, Vote and the five shrinkage weights in all five inner folds. The 0.1 and 0.25 weights tied at 169 of 267 validation attempts, and Global achieved 168. The other 18 learners entered through their frozen validation totals. The tie rule chose Global for Anonymous and shrinkage 0.1 for Named. All 18 held-out pairs matched, including switches from claude-code to deepseek-harness on `claude-code-by-agents-recursive-delegation` and `testem-bail-on-test-failure`.

The selected deepseek-harness cell for DeepSeek-V4.1-Flash on `anko-default-function-arguments` has two passes, a failure and a separately excluded infrastructure failure. The recovered mean is 2/3 and the mean cost is $0.123646. The evidence includes the four source trial IDs, designations and retention flags.

I also recomputed the three DeepSWE sensitivity variants, both Terminal-Bench panels, the three Live variants, the Zhao panel and four HarnessTax panels directly from the pinned sources. These checks compare fixed decisions. They do not refit the full learner menu, estimate training uncertainty, validate the repeat-based diagnostics or cover the two older development conditions. Panel variants reuse trials.

## Reproduction

From `outputs/extension`, set `X_DATA` to the absolute path of `../../work/cachex`, set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1, and run `../../work/.venv/Scripts/python.exe -B code/independent.py`. The program uses a single worker. The pandas parquet read uses the installed engine with threaded reading disabled.
