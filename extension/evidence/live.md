# SWE-bench-Live MultiLang eligibility and execution history

[Zarzycki (2026), §2 and Appendix A](https://arxiv.org/pdf/2611.38385) reports **4,943 eligible results in 4,956 assignments** in the common cohort. The [loader](../code/live.py) recovers both counts from the archived labels. Requiring an observed score on every model and harness leaves **402 issues across 229 repositories**. These are coverage counts. The paper reports that the sets of solved issues can differ across harnesses even when total scores are close. That observation alone cannot tell a developer which harness to use on a held-out repository.

## Which configurations enter

The [dataset card](https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/f8d633cd3f3063d3b37357d8340a41692acb2063/README.md) describes 413 Linux issues from [SWE-bench-Live MultiLang](https://huggingface.co/datasets/SWE-bench-Live/MultiLang/tree/3430730b50bba3ad11b40ca9ba5b224f4034ce1a), four models and five harness families. The paper’s common cohort, `core-r7`, uses the same serving route through LiteLLM and Amazon Bedrock Runtime. It pairs each issue with all twelve combinations below. The other cohorts add Gemma and the DeepSeek harness under different serving conditions and grading budgets.

| Component | Exact identifiers in the released CSV |
| --- | --- |
| Models | `gpt-oss-20b`, `nemotron-nano-3-30b`, `qwen3-coder-30b-a3b` |
| Harnesses | `codex-cli`, `mini-swe-agent`, `opencode-cli`, `swe-agent` |

Appendix A.2 gives Codex CLI 0.147.0, mini-SWE-agent 2.4.6, OpenCode 1.18.15 and SWE-agent 1.1.0. The common cohort had a base grading limit of 900 seconds. Differences in tool access, model integration and grading circumstances remain. The test verdict measures performance of the recorded system.

## Reconstruction

1. Verify the two pinned inputs against the release digests below. Match the [flat results](https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/f8d633cd3f3063d3b37357d8340a41692acb2063/final-resultset/README.md) and the [selection index](https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/f8d633cd3f3063d3b37357d8340a41692acb2063/agent-action-trajectories/README.md) on `unit_id`, `task_id`, `model_id` and `harness_id`. Each has 8,260 unique units. All match one to one. The index supplies only slot identity and the two selection indicators. The result table supplies the recorded verdict and resource measures. The loader uses neither source as a record of additional attempts.
2. Restrict to the exact identifiers above. Preserve task IDs, model IDs and harness IDs in `task`, `model` and `arm`. Parse the repository group by removing the final hyphen and issue number from `owner__repository-number`. All 413 task IDs follow this pattern. There are 234 groups before filtering and case folding yields the same count. Splits can therefore hold all issues of a repository out together. The grouping relies on the archived identifiers.
3. Use the paper’s Table 5 and Appendix A eligibility rule on `result_outcome`. Assign 1 to `success`, 0 to `failure`, `empty_patch` or `grader_timeout`, and missing to `provider_error_censored`, `native_startup_failure`, `ungradable_benchmark_defect` or `ungraded`. The loader rejects unknown labels. This also reproduces the paper’s 8,237 eligible assignments across the full grid. Within the common cohort the exclusions are nine provider errors, three benchmark defects, one ungraded assignment and zero startup failures.
4. Return all 4,956 assignments, keeping 13 missing values in `y`. The constant `run = 1` denotes the retained result for the slot. Ten issues have eleven eligible results and one issue has nine. Requiring all twelve eligible results on an issue retains 4,824 assignments. This intersection is specific to the new comparison. It conditions on coverage of the entire set of configurations.

## Corrections and retained executions

A corrected record need not represent another model execution. The index field `model_attempt_origin` identifies 782 instances of `selected_correction` in the common cohort and 1,007 across all configurations. Both counts agree with Appendix A. Among 879 common-cohort rows with `selection_kind = accepted_correction`, 97 still refer to the original execution. The loader sets `replaced` from the model attempt origin and `preserved` from `selection_kind = preserved_original`. The stricter preserved subset follows the paper’s sensitivity definition.

| Restriction applied before requiring twelve scores | Eligible assignments | Complete issues | Repositories with complete issues |
| --- | ---: | ---: | ---: |
| All retained observations | 4,943 | 402 | 229 |
| Original execution, including corrected records (`~replaced`) | 4,166 | 231 | 144 |
| Preserved original records only (`preserved`) | 4,075 | 196 | 129 |

The authors report that some replacements followed completed executions and the displaced grades are unavailable. These restrictions change the issue population. None recovers the performance of the original executions on the entire cohort. There is one retained observation per slot, so this source cannot separate repeat noise from persistent task-by-harness variation. The index gives provenance at the slot level. The loader does not attempt to reconstruct the history from model interactions.

## Resource use and source integrity

All 4,956 common-cohort rows report positive input tokens, output tokens, total tokens and wall time. Reported input plus output equals reported total on every row. The loader returns `tokens` and `wall_ms` from `reported_total_tokens` and `reported_wall_time_ms`. They cover the retained attempt only. Tokenization, accounting and serving speed can differ across systems. No monetary price or total cost of discarded executions is inferred.

Accessed 26 December 2026. The public commit `f8d633cd3f3063d3b37357d8340a41692acb2063` is pinned in [sources.json](../sources.json). The [paper’s cited result revision](https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/e8789cede466d13625eb2744cfc04ec7c736e574/final-resultset/results.csv) returned HTTP 404. The current release documents local path anonymization. Agreement on the above counts provides a check on interpretation. Byte identity to the earlier revision is unverified. The card specifies no aggregate license and preserves applicable source terms. Only retrieval instructions and aggregate checks are supplied here. No task text, source code changes, commands or conversations are needed for scoring.

| Input | Bytes | SHA-256 from the [results manifest](https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/f8d633cd3f3063d3b37357d8340a41692acb2063/final-resultset/SHA256SUMS) and [index manifest](https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/f8d633cd3f3063d3b37357d8340a41692acb2063/agent-action-trajectories/SHA256SUMS) |
| --- | ---: | --- |
| [Flat CSV](https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/f8d633cd3f3063d3b37357d8340a41692acb2063/final-resultset/results.csv) | 13,649,782 | `08f50cba01562149e339bb944b40b39cd67d48c060006394bfe6c9f6fe110562` |
| [Compressed index](https://huggingface.co/datasets/pzarzycki/swebenchlive-harness-compact-moe/resolve/f8d633cd3f3063d3b37357d8340a41692acb2063/agent-action-trajectories/agent-action-traces.jsonl.xz) | 439,604 | `74b9cd6bce266e9c4d7e592dc63761255c417ff6dfddd0fcdcd1ec91b03bf7b9` |

