# DeepSWE repository groups and scoring provenance

The 108 DeepSWE v1.1 tasks in Harness Leaderboard v0.1.24 map to **87 upstream repositories**. The file [deep_groups.csv](deep_groups.csv) has one row per task, with the exact task ID in `task` and the upstream GitHub owner and project in `repo`. Of the 87 projects, 72 supply one task, 11 supply two each, three supply three each and one supplies five. The grouping uses an exact identifier join. No name prefix or manual alias was needed.

## Reconstructing the groups

All sources were accessed on 26 December 2026. [Huang, Lee, Tng and Ge (2026)](https://arxiv.org/abs/2607.07946) describe the original benchmark of 113 long-horizon software engineering tasks. [Niklaus and Belkada (2026)](https://huggingface.co/spaces/harness-hub/harness-leaderboard/blob/fa56753d930c5d017cadb85b0d602db6d55eec0e/README.md) document the Harness Leaderboard. Its [benchmark manifest](https://huggingface.co/spaces/harness-hub/harness-leaderboard/blob/fa56753d930c5d017cadb85b0d602db6d55eec0e/hlb/data/benchmarks.json) pins the benchmark to Datacurve commit `0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea`.

1. Read the first two columns of the Markdown table in [Datacurve’s provenance manifest](https://github.com/datacurve-ai/deep-swe/blob/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea/PROVENANCE.md). Strip surrounding whitespace and retain the original case. There are 113 unique IDs and 91 distinct upstream projects. Case folding gives the same project count.
2. Select the ID list at `benchmarks["deep-swe"].subsets.full` in the leaderboard manifest. The list matches both the 108 keys of its `task_strata` field and the distinct task IDs in the archived CSV for `benchmark == "deep-swe"`. Only the benchmark and task columns were used for this cross-check.
3. Join these IDs to the provenance table. Every ID matches exactly once. Sort by task in ascending order and write a UTF-8 CSV with header `task,repo` and LF line endings. The final CSV contains no trial results.

The five upstream tasks outside this release are `helm-unified-manifest-stream`, `vulture-persistent-analysis-cache`, `langchain-request-coalescing`, `narwhals-rolling-window-suite` and `skrub-duration-encoding`. The leaderboard manifest documents sandbox and grading concerns for the first two. Its [12 December change log](https://huggingface.co/spaces/harness-hub/harness-leaderboard/blob/fa56753d930c5d017cadb85b0d602db6d55eec0e/CHANGELOG.md) attributes the other exclusions to test or dependency issues discovered in checks. These exclusions follow the release.

## What one observation represents

The [frozen release notes](https://huggingface.co/buckets/harness-hub/harness-leaderboard/resolve/releases/v0.1.24/20261225T140008Z/README.md) describe the trials counted by the board. Its [release index](https://huggingface.co/buckets/harness-hub/harness-leaderboard/resolve/releases/v0.1.24/20261225T140008Z/index.json) covers 253 combinations of harness, model and reasoning effort on each of two benchmarks. The complete archive spans 29 harnesses, seven model identifiers and nine model–effort settings. The archive includes deprecated settings.

- Use the board’s `verdict`. A pass scores 1, a failure scores 0, and `infra-excluded` has no score. A raw reward alone can miss adjudications. A failure can include an unavailable reward, invalidation, answer exposure or exhausted provider retries. Some invalidations instead exclude a trial.
- The board numbers scored attempts chronologically within a task and configuration, up to three. It excludes cancelled runs, trials omitted by a rule and scored attempts beyond the third. For a configuration, the board averages available scored attempts within task and then weights tasks equally within benchmark. It weights the two benchmark rates equally for the headline score. A DeepSWE-only analysis uses a different target from that headline score.
- The repository is a grouping unit for splitting or resampling. Keeping all tasks of a repository together limits direct codebase overlap. Distinct repositories may share libraries, languages, maintainers, model providers and execution infrastructure. Common task IDs support paired task comparisons. Equal attempt numbers do not establish shared random seeds.
- The archive records `harness_version`, `provider`, `run_id`, `trial_id`, `reused_from` and `refill`. A reused result is an earlier execution carried forward. A refill may use a different harness build. Avoid treating archived releases as independent reruns. The [change log](https://huggingface.co/spaces/harness-hub/harness-leaderboard/blob/fa56753d930c5d017cadb85b0d602db6d55eec0e/CHANGELOG.md) documents 42 FreeHand attempts carried forward from earlier runs and counted once on 25 December. It also records Ripple-65B-Preview’s deprecation on 12 December after a parser change. The 8 November entry documents retained online DeepSWE executions for some GLM-5.3-Flash and DeepSeek-V4.1-Flash configurations alongside later offline runs. These are release-level cautions. The grouping check does not establish which observations in an analysis subset are affected.

## Integrity and reuse

The table gives SHA-256 digests of the raw file bytes. The trial archive digest comes from the release index at `files["results/trials.csv.gz"].sha256`. The remaining digests were computed from retrieved metadata or the generated mapping.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| [Datacurve provenance](https://raw.githubusercontent.com/datacurve-ai/deep-swe/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea/PROVENANCE.md) | 14,687 | `fd81ebb986d8fd7fef39eaf9679efb29b31f9c9acb4f95ad41b5da6f333e3fe9` |
| [Leaderboard benchmark manifest](https://huggingface.co/spaces/harness-hub/harness-leaderboard/raw/fa56753d930c5d017cadb85b0d602db6d55eec0e/hlb/data/benchmarks.json) | 78,027 | `e831d42e76e37a506683b833cb35b9a34341e9306c9d0caa955eb0bbbffde612` |
| [Release index](https://huggingface.co/buckets/harness-hub/harness-leaderboard/resolve/releases/v0.1.24/20261225T140008Z/index.json) | 1,248,526 | `4d750012b78b1a28da781f50f1d8db4a6a5179c1f05a61c7b014f1bd847024ec` |
| [Release notes](https://huggingface.co/buckets/harness-hub/harness-leaderboard/resolve/releases/v0.1.24/20261225T140008Z/README.md) | 5,419 | `ed7e968c6d52b79f3e43d823f96f420dddd5afd6db8ab70e05790a488c18f512` |
| [Trial archive](https://huggingface.co/buckets/harness-hub/harness-leaderboard/resolve/releases/v0.1.24/20261225T140008Z/trials.csv.gz) | 15,193,388 | `5789f773b3d66a5d6ff57d08b6d26d35765b9481227958fde8d1e0bba1206537` |
| [Repository mapping](deep_groups.csv) | 5,277 | `b54b21e87767346ee2ff015d1df62df60f77dc49b7e12f22d0478b5921027517` |

Datacurve AI Inc. releases its benchmark curation under [Apache 2.0](https://github.com/datacurve-ai/deep-swe/blob/0b9fabbb63b9104d678fe965e1632f2dd9eaa2ea/LICENSE). Its provenance file preserves separate upstream software licenses. This mapping extracts the two identifier fields, filters to the release, renames the fields and sorts the rows. It contains no upstream code. The [leaderboard Space metadata](https://huggingface.co/spaces/harness-hub/harness-leaderboard/raw/fa56753d930c5d017cadb85b0d602db6d55eec0e/README.md) declares Apache 2.0. The archived bucket’s release notes do not state a separate license for trial data. The mapping carries no trajectories or trial archive.
