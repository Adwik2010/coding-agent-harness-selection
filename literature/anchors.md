# Evidence supplement on cross-model transfer

**26 December 2026, 06:59–07:03 UTC.** Seven unique studies in this supplement had methods and results inspected in arXiv HTML at the latest versions shown by the arXiv records. This count excludes the source study, abstract-only leads and any repeat review of these same titles elsewhere. Status here describes the document consulted. A preprint label makes no inference about later acceptance. No paper files, ancillary materials, code or trial outcomes were downloaded to disk for this check.

## Closest threats to the proposed interpretation

**Yao et al., [Harness-Bench](https://arxiv.org/html/2605.27922v2)**, v2 preprint dated 15 October 2026. Section 4.1 reports one run per combination on 274 general and 26 multimodal tasks with seven harnesses. The [unversioned metadata](https://arxiv.org/abs/2605.27922) describes 106 tasks. The v2 body and tables govern this comparison. In Appendix C.2, directly after Table 11, Codex and OpenCode disagree on full credit on 56 general tasks with DeepSeek Pro. In just 21 cases the winner persists when score differences are averaged over nine other models. This is a direct precedent for a cross-model task-winner check. It selects discordances on the target and uses single realizations. The paper also compares a fixed harness per model with one shared harness in grouped validation. Full-credit gains reach 2.53 and 2.73 percentage points under two groupings (§5.1 and Appendix C.1, Table 10). Here the global comparator must already be target-specific. Score all eligible tasks using repeated outcomes and distinguish empirical maxima from implementable choices.

**Chen et al., [HM-Router](https://arxiv.org/html/2609.32213v1)**, v1 preprint dated 26 September 2026. Sections 3–5 and Tables 1–3 study joint selection of a model and harness using query embeddings, shared component representations and interactions. Five 70/30 query splits test new queries. The authors also withhold training histories for entire routes. Equation 9 differences two harness gaps across models **after averaging over test queries**. The interaction model attains 84.8% sign agreement on statistically resolved contrasts versus 55.7% without interactions. Appendix B lists OpenHands, SWE-agent and Tools for SWE-bench Verified. This establishes precedent for prediction of interaction contrasts. Our narrower question fixes the target model, supplies historical results on the exact issue and measures raw success added by two donor contrasts at equal attempt count.

**Fievet, [Why LLM Routing Is Hard](https://arxiv.org/html/2612.26120v1)**, preliminary working paper dated 16 December 2026. Sections 4–5 use disjoint repetitions in both directions to assess model selection and describe upward bias from maximizing noisy observations. SWE-bench uses mini-swe-agent. Section 7.2, Table 6 tests four text-based model routers. None improves on a static model across the three reported test sets. For 25 SWE-bench issues in three groups the privileged same-task policy gains 5 points, with substantial uncertainty. Preserve the split-repeat diagnostic and identify its extra test-task information. This project routes scaffolds on known issues using historical donor outcomes.

## Additivity, task sensitivity and score prediction

**Ge et al., [Agent Psychometrics](https://arxiv.org/html/2604.00594v2)**, v2 preprint dated 20 July 2026. Section 3.2.2, Eq. 4 adds model and scaffold abilities on a logit scale and subtracts task difficulty. Sections 4–5.3, Tables 1 and 4 distinguish random response holdout, unseen combinations of observed components, and held-out benchmarks with task features. For unseen combinations on SWE-bench Verified they report AUC 0.930 versus 0.852 from the training task solve rate. A common difficulty term preserves the ordering of two fixed scaffold intercepts. Keep an outcome-only additive comparator, and measure whether policy choices change. No claim of reproducing the richer feature-based IRT.

**Hardy et al., [Agent Evaluation Reliability](https://arxiv.org/html/2610.00651v1)**, v1 preprint dated 30 September 2026. Sections 3–4 and Table 2 model incomplete leaderboard coverage using Bayesian variance decomposition. Few repeat cells limit separation of the three-way interaction from response noise. Section 5.2, Fig. 2 and the pooled analysis report an 84% posterior probability that task-by-scaffold variation exceeds task-by-model variation. This probability concerns variance components. It gives no accuracy guarantee for a transferred selection rule. Examine signed contrasts, repeated halves and held-out policy value separately.

**Bulut, [Model or Scaffold?](https://arxiv.org/html/2611.41619v1)**, v1 preprint dated 30 November 2026. Sections 6.2–6.3, Tables 3–4 fit crossed explanatory IRT to SWE-bench submissions. In the connected core, the pair accounts for an estimated 5% of ability variance. On 36 unseen pairs of observed components, aggregate resolve-rate MAE is 7.4 points versus 7.2 from the model's other runs. Within-run AUC of 0.92 is matched by empirical task difficulty. Preserve the explicit difficulty control and evaluate the increment in selected success. Reusing the same component labels need not imply a repeat of a fixed configuration.

**Ndzomga, [Efficient Benchmarking of AI Agents](https://arxiv.org/html/2603.23749v1)**, v1 preprint dated 24 March 2026. Sections 3.3–4.2, Table 3 use nested task selection including a historical 30–70% pass band. Under leave-one-scaffold-out evaluation the best-method summary gives rank correlation 0.92 and score R² 0.65. The goal is rank preservation with fewer tasks. Keep actual success, error and calibration separate, and avoid selecting test issues for their apparent information content.

## Search and reference trail

The arXiv literature index was queried in three batches with the following exact strings, in order. Search summaries served only to find primary papers.

**Batch 1**

- `scaffold effect transfer across models task level`
- `agent harness model interaction repeated runs task selection`

**Batch 2**

- `agent psychometrics scaffold ability item response`
- `harness routing per task cross model`
- `coding agents scaffold preference predict held out model`

**Batch 3**

- `"agentic-evals-artifacts" "nano-agent" "r2e-gym" scaffold routing contrast`
- `"On Randomness in Agentic Evals" "SWE-bench Verified" "scaffold" regression per model prediction`
- `"R2E-Gym" "nano-agent" scaffold preference prediction repeat variance cross model winner transfer`

Fievet §2.2 led to the abstract records for [Chen on oracle coupling](https://arxiv.org/abs/2607.03436), [Shihab et al. on selection-valid gains](https://arxiv.org/abs/2608.08265) and [Lu et al. on routeability](https://arxiv.org/abs/2611.34825). Bulut discusses both Ge and Ndzomga and points to [Liu et al. on paired SWE-bench interactions](https://arxiv.org/abs/2609.17394). Hardy and Yao both discuss [HAL](https://arxiv.org/abs/2510.11977), also a data source for Ndzomga. HM-Router Appendix B cites Yao for a HarnessBench matrix. That citation alone cannot establish version parity. Other abstract leads included [Li et al. on model–harness fit](https://arxiv.org/abs/2610.00917) and [HarnessWeaver](https://arxiv.org/abs/2612.16328). The abbreviated screening of these additional leads does not rule out overlap. All seven full-text sources above opened successfully.

**Boundary.** The literature already contains cross-model winner checks, held-out harness selection, interaction prediction and split-repeat routing. No exact replication of the proposed paired, repository-held-out incremental policy test on the two named scaffold archives was identified in these seven texts. This bounded result cannot establish priority.
