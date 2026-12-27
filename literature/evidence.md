# Bounded novelty review and decision

The evidence gate ran on 2026-12-26 UTC before primary summary access. The core screen inspected methods and results in 11 distinct full texts. Seven are in [anchor notes](anchors.md) and four below. Separately, the [venue and proceedings supplement](venues.md) records the related publication screen. Search is bounded, sensitive to indexing and versions, and cannot establish absence. The secondary schema sample was examined for keys only. Published Table 1 aggregates are necessarily known.

The five assignment phrases below were each searched on the web, in the arXiv literature index, OpenAlex works search and the GitHub repository API. [API records](query_log.csv) give the UTC requests, response hashes and first ten titles or zero returns. GitHub exact multi-term queries had zero hits. Repository title/description search cannot rule out code inside a monorepo. The separate web searches on GitHub and arXiv used the additional strings below. Many early OpenAlex hits were unrelated uses of scaffolds. The [agent psychometrics repository](https://github.com/dariakryvosheieva/agent-psychometrics) was a lead to that paper. No external code was run.

- `scaffold effect transfer across models task level`
- `agent harness model interaction repeated runs task selection`
- `agent psychometrics scaffold ability item response`
- `harness routing per task cross model`
- `coding agents scaffold preference predict held out model`
- `site:github.com "agentic-evals-artifacts" scaffold transfer routing`
- `site:arxiv.org coding scaffold interaction preference transfer across models harness task predict cross model repeated runs`
- `site:arxiv.org agent task-level regression routing harness scaffold coding "SWE-bench" model interaction held out scaffold`
- `site:arxiv.org "On Randomness in Agentic Evals" scaffold comparison transfer task-level`
- `site:github.com coding agent per-task cross-harness routing model interaction IRT`
- `SWE-bench Verified official dataset license original repository licenses SWE bench FAQ`
- `"DeepSWE" "agentic-evals-artifacts" nano-agent temperature files issue mislabeled`

## Additional full texts and reference trail

1. Bjarnason, Silva and Monperrus, [On Randomness in Agentic Evals v3](https://arxiv.org/html/2602.07150v3), 25 March 2026 preprint. Compared [v1](https://arxiv.org/html/2602.07150v1). Sections 2.1–2.4 and 3, Tables 1–2 and Appendix C Table 4 (Appendix B in v1) document automated SWE-bench tests, independent runs, 500-task denominators, score ranges and decoding. Single-run variation persists with greedy decoding. Their envelope and divergence study motivates repeated policy scoring. Their two-independent-samples power calculation does not guarantee precision on clustered gains. The paper links Qwen and DeepSWE by fine-tuning and identifies R2E-Gym exposure during DeepSWE training. It cites the [original SWE-bench paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/edac78c3e300629acfe6cbe9ca88fb84-Paper-Conference.pdf) and [SWE-agent](https://arxiv.org/abs/2405.15793). Follow the former for task provenance and use official IDs. Neither a patch nor a trajectory is an input to this study.
2. Li et al., [Finding the Right Fit](https://arxiv.org/html/2610.00917v1), October 2026 preprint. Sections 3.1–3.4 and 4.2, Fig. 2, Table 3 compare 4 configurable harnesses by 5 models across 3 collections, plus two native pairs. Four of five change winners. Kimi's exception and domain-level reversals motivate the per-target and project deletions.
3. Hu et al., [Beyond the Model](https://arxiv.org/html/2609.32459v1), September 2026 preprint. Sections 4 and 5.1, Table 3 compare matched agents across capability levels, with smaller gaps for some stronger models. Their temperature-zero experiments vary task and use fixed step limits. Keep target-specific calibration and state unequal tool limits here.
4. Liu et al., [Coding Agents Have Converged](https://arxiv.org/html/2609.17394v1), September 2026 preprint found via Bulut. Section 4.2 compares scaffold gaps between models on the same issues using paired bootstraps. Six of nine interactions survive Holm adjustment. Rejection of aggregate additivity leaves the task-level policy question open. Cluster this study by repository.

Further abstract-only leads include [Lewis](https://arxiv.org/abs/2608.26218) and [HarnessWeaver](https://arxiv.org/abs/2612.16328). All six required anchor full texts were accessible via arXiv. Citation status follows versions read. No paywalled evidence was required for the core screen.

## Decision before analysis

[Harness-Bench v2](https://arxiv.org/html/2605.27922v2) Appendix C.2, after Table 11, directly checks 56 task disagreements for one model against the mean gap on nine others. Only 21 winners persist. [HM-Router](https://arxiv.org/html/2609.32213v1) §5.8 already predicts model–harness interactions. [Why LLM Routing Is Hard](https://arxiv.org/html/2612.26120v1) uses a split-repetition control. Retire any priority claim about winner transfer, routing, interactions, split oracles or predictive methods. No located study establishes the exact known-issue increment from these two donors over a nested global/difficulty/additive selector on this release. Run the specified comparison even if later evidence makes it a replication.

### Pre-analysis source rule

Three DeepSWE file groups have potentially conflicting scaffold/temperature identifiers. Group by directory first. Use an assignment for each model only when the published Table 1 mean (rounded to 0.1 point) and both extrema uniquely identify one of the four published cells, and the four form a bijection. Compare the run SD convention separately. Record every raw label and filename, verify stems, and retain a literal-folder sensitivity in case of conflict. Never choose by a routing gain. If the fingerprint rule fails, investigate version differences before using that model. A summary can be misfiled even when its adjacent trajectory is correctly filed.

