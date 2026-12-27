# Additional literature screening and venue context

Screened on 26 December 2026. The study used the [ASE research track criteria](https://conf.researchr.org/track/ase-2027/ase-2027-research-track) as a provisional rubric. This file preserves the complementary publication screen and queries. The internal writing brief is outside the replication package.

## Studies screened in full text

Six distinct articles received targeted readings of methods and results. Three have verified published proceedings versions, one has an official conference listing and two have workshop notes on arXiv. Searches covered proceedings, programs and preprints. The closest two overlap separately on the factorial design and the routing test. None of these six reports the same repeated, within-issue donor scaffold contrast with the same target × repository holdout and controls. This bounded search cannot establish priority.

| Study and evidence | Design and finding | Consequence for the present question |
|---|---|---|
| Zhao, Poskitt and Lo, [Pairing Matters](https://arxiv.org/abs/2610.32131v1), [SANER 2027 Agentic AI4SE listing](https://conf.researchr.org/details/saner-2027/saner-2027-agentic-ai4se-track/18/Pairing-Matters-Performance-Failures-and-Efficiency-in-Lightweight-Coding-Agents). Preprint, §§II-D–E, III, V, VI-B.1, Tables III and V, Fig. 2. | Six harnesses crossed with three lightweight models on 100 Verified tasks. The leading harness depends on the model. They measure overlap and token expenditure. One final attempt per combination precludes separating complementary coverage from sampling variation. | Compare each target and retain whole-configuration scope. Estimate selection value on repeats. An observed union of successes is an optimistic benchmark. |
| Yan et al., [RouteMatrix](https://arxiv.org/abs/2612.09311v1), [full text](https://arxiv.org/pdf/2612.09311). Authors report AAAI 2027 Agentic Software Engineering workshop acceptance. §§3, 4.2–4.3, Appendix C, Table 5 and rerun analysis. | Via ten random splits they evaluate model routing under a fixed harness per benchmark. On 120 Verified tasks, OpenHands is fixed. The main design uses one attempt per model and task. In Table 5, mean SWE performance over 12 routers stays within 0.4 tasks per 100 of shuffled choices. A subset has three real runs, with simulations for other models. | Recalculate predictions under a stratified donor-contrast shuffle and report the frequency and direction of switches. This is a different control from shuffling final choices. Distinguish extra archived outcomes on the exact tasks from task-text routing. |
| Son et al., [SWE-Router](https://arxiv.org/abs/2607.00053v1), [full text](https://arxiv.org/pdf/2607.00053). Authors identify the ICML 2026 Deep Learning for Code workshop. Algorithm 1, §§5.2–5.3, Fig. 2, Appendix B Table 2. | A router sees exploratory turns before deciding whether to escalate to a different model. Route-AUC improves on Verified relative to prompt-only methods. The GPT-5-mini pair shows weaker results on the SWE-Smith test split. | Preserve the pre-attempt information boundary. A further run or trace brings extra information and a different resource budget. Route-AUC cannot be read as single-attempt success. |
| Varangot-Reille, Bouvard and Gourru, [Generalising LLM Routing using Past Performance Retrieval](https://aclanthology.org/2026.eacl-srw.22/), [published EACL Student Research Workshop 2026 paper](https://aclanthology.org/2026.eacl-srw.22.pdf), §§4.1.2, 4.3.4, Tables 1–2 and Fig. 4. | Candidate scores on similar historical queries support routing. On FusionBench, adding candidates at inference is tested with varying amounts of history. Nearest-neighbor averaging remains competitive in their setting. | Explicitly state what is known about each new candidate. Here the target can have history on other repositories. Keep a training-selected global comparator and separate prediction error from policy value. |
| Li et al., [LLMRouterBench](https://aclanthology.org/2026.findings-acl.1881/), [published Findings of ACL 2026 paper](https://aclanthology.org/2026.findings-acl.1881.pdf), §§3.4, 4.2.1, Figs. 3 and 6, Table 5. | They distinguish global, per-dataset and per-query hindsight performance. Different models lead in different domains, while routers still miss rare correct candidates. | A large in-sample oracle gap can coexist with weak deployable routing. Select the global baseline only in training. Report a split-repeat policy separately and account for broad difficulty. |
| Yu et al., [UTBoost](https://aclanthology.org/2025.acl-long.189/), [published ACL 2025 paper](https://aclanthology.org/2025.acl-long.189.pdf), §§4.1, 4.4, Appendix A Table 2. | Retesting archived passing patches with strengthened tests and a revised parser changed 11 of 45 Verified ranks in their December 2024 snapshot. | Interpret the endpoint as success according to the archived evaluator. No semantic repair validation or transfer of their numerical error rate to the current release. No patches need to be fetched for this study. |

The [On Randomness workshop PDF](https://openreview.net/pdf?id=UFukKhqCpr) states publication at the ICLR 2026 Workshop on Agents in the Wild on page 1. Count it only under the source paper. The OpenReview forum required browser verification and ICLR virtual pages were blocked. Workshop notes for RouteMatrix and SWE-Router remain author-reported. Search listings or abstracts alone did not count as full texts.

## Exact web search strings

Searches ran on 2026-12-26 UTC. Source pages and PDFs were read through web tools without retaining local copies. Repeated queries are listed once.

- `site:conf.researchr.org MSR 2027 technical papers review criteria abstract deadline generative AI`
- `site:conf.researchr.org ICSE 2027 research track generative AI policy submission deadline review criteria`
- `site:conf.researchr.org ASE 2027 research papers deadlines criteria AI`
- `site:conf.researchr.org SWE-bench coding agents harness model comparison variability ASE 2026`
- `site:conf.researchr.org MSR 2026 SWE-bench agent repeated performance issue level routing`
- `site:aclanthology.org SWE-bench agent selection coding ensemble routing 2026`
- `site:proceedings.mlr.press LLM agent evaluation scaffolds variability software engineering agents SWE-Bench 2026`
- `SWE-bench agents routing per instance SWE-agent performance level selection SWE-bench empirical analyses router 2026`
- `SWE-bench agents predicting success selection patch agents trajectory single model scaffold comparison variability benchmarks 2026`
- `"Pairing Matters: Performance, Failures" arxiv`
- `site:openreview.net/forum SWE-Router SWE-Bench model`
- `site:arxiv.org "Pairing Matters" lightweight coding agent`
- `site:aclanthology.org "SWE-Bench" agent performance variability agent selection task level`
- `site:proceedings.neurips.cc SWE-bench agents selection costs scaffold`
- `site:aclanthology.org software engineering agents "SWE-Bench" selection agent case studies reliability`
- `site:proceedings.mlr.press 2026 SWE-bench "model" "harness" performance agents benchmark cost routing scaffold`
- `site:openreview.net/forum "SWE-Bench" trajectories outcome regression performance predict evaluation harness scaffolds ICLR`
- `site:aclanthology.org "SWE-Bench" difficulty agent model predictor routing success`
- `"SWE-Router: Routing in Multi-turn Agentic Software Engineering Tasks" accepted paper OpenReview ICML 2026`
- `"SWE-Router" SWE model cost EMNLP benchmark routing findings arXiv authors`
- `site:iclr.cc/virtual/2026 "On Randomness in Agentic Evals"`
- `site:iclr.cc/virtual/2026 "Agent" "difficulty" SWE-bench agents performance prediction`
- `site:proceedings.mlr.press scaling agent benchmark repeated runs SWE-Bench Best-of-N uncertainty reliability`
- `site:aclanthology.org "routing" "agent selection" LLM agents selection cost benchmark`
- `site:aclanthology.org "routing" agentic model pools benchmarking cost difficulty matrix factorization routing 2026`
- `site:ieee.org who qualifies as a IEEE author accountability AI generated content authorship criteria intellectual contribution`
- `site:acm.org authorship criteria generated AI tool accepted publication human authors`
- `"SWE-Router" "Deep Learning for Code" workshop program 2026`
- `"RouteMatrix" AAAI workshop Agentic Software Engineering AAAI 2027 accepted posters`
- `"On Randomness in Agentic Evals" Agents in the Wild ICLR accepted workshop 2026 program`

