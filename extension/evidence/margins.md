# Could task difficulty and harness success rates explain the pair gains?

This exploratory check was designed after seeing the two boards. It concerns the pairwise follow-up only. The primary analysis and its uncertainty estimates are unchanged.

DeepSWE's observed gain falls inside the range simulated under a model with task difficulty and harness effects alone. Terminal-Bench 2.1's gain exceeds every simulated value, including when each harness can have different success rates across task categories. This discrepancy identifies a limitation of the additive model. It does not establish which mechanism caused the extra agreement across models.

## Conditional reference distributions

All estimates in this table are **percentage points**. The interval spans the 2.5th and 97.5th percentiles of simulated gains under the stated null. The final column counts simulated values at least as large as the observation among 1,024 retained draws per row. These are descriptive counts from Markov chains. No exact tail probability is claimed.

| Panel and conditioning | Observed | Null mean | Null SD | Central 95% | Observed − mean | Count |
|---|---:|---:|---:|---:|---:|---:|
| DeepSWE, all tasks | +0.0186 | +0.0862 | 0.1097 | [−0.1279, +0.2937] | −0.0677 | 737 |
| Terminal-Bench 2.1, all tasks | +1.2892 | +0.1041 | 0.1121 | [−0.1118, +0.3082] | +1.1851 | 0 |
| Terminal-Bench 2.1, within category | +1.2892 | +0.4613 | 0.0970 | [+0.2637, +0.6547] | +0.8279 | 0 |
| Terminal-Bench 2.1 minus DeepSWE, all tasks | +1.2706 | +0.0179 | 0.1603 | [−0.2916, +0.3345] | +1.2528 | 0 |

The last row pairs corresponding draws from independent simulation streams. It assumes independent outcomes across boards conditional on their margins. Its range describes a joint reference model. Estimating sampling uncertainty for a population difference would require additional assumptions. Both boards use the same six models and 29 harnesses.

## Statistic and null

Use the complete tasks in `controls/folds.csv` with three scored attempts in each model–harness cell, excluding low effort and Ripple. There are 107 DeepSWE tasks and 86 Terminal-Bench 2.1 tasks. For a target model, let \(y_h\) be its task-specific pass fraction for harness \(h\), and \(d_h\) the corresponding mean among the other five models. For each of 406 unordered pairs \(h<j\), calculate

\[
\tfrac12\operatorname{Cov}_{\rm task}
\left[\operatorname{sign}(d_h-d_j),\ y_h-y_j\right].
\]

The divisor is the task count. Ties contribute zero signed preference. Average equally across pairs and targets, reusing one joint draw of all six models to recompute every donor and target. This compares choosing by donor preference with reassigning the same usage across tasks. Even the category sensitivity keeps this statistic and comparator unchanged.

For each model \(m\) form a binary task-by-87 matrix of successes. Each column \(c\) is one harness at one attempt position. The reference model assumes independent Bernoulli outcomes with

\[
\operatorname{logit}\Pr(Y_{mtc}=1)=\alpha_{mt}+\beta_{mc}.
\]

This allows arbitrary task difficulty for each model, including correlated difficulty profiles across models, and arbitrary model-specific harness and attempt-position effects. At fixed parameters the probability of a matrix is proportional to the exponential of the row totals weighted by \(\alpha\) plus the column totals weighted by \(\beta\). Conditioning on both sets of totals makes every feasible binary matrix equally likely. Sampling each model independently therefore preserves shared difficulty and every model's harness-by-attempt success counts exactly. A positive reference mean is possible because log-odds effects translate to different probability gaps as difficulty varies.

The additional Terminal-Bench check allows \(\beta\) to vary by category. Trades stay within each of the 16 categories in the locked task map. Five single-task categories remain frozen. Conditioning this tightly reduces the available variation and can preserve real alignment. The mean increase under this stronger conditioning has no simple causal interpretation.

## Simulation and validation

1. Each Curveball sweep randomly pairs tasks without replacement within each model and stratum. In odd strata one uniformly chosen task sits out. For each pair of rows, keep common ones and common zeros fixed. Uniformly shuffle the columns holding exactly one success and give the first row its original number of those successes. The second row gets the remainder. Keep unchanged draws too. Each update samples uniformly from the pair's feasible states, so it preserves the uniform conditional law. Disjoint pairs commute. The trades include ordinary two-by-two switches.
2. Four independently seeded chains start at the observed matrices. Each runs 96 initial sweeps followed by 256 draws spaced 12 sweeps apart. Every chain checks binary storage and exact equality of all row and stratum-specific column margins after initialization sweeps and at each saved draw. All 3,084 checks passed.
3. A two-row test with four feasible assignments produced frequencies 0.2446, 0.2556, 0.2521 and 0.2477 across 16,384 trades. A second test covers odd strata, a singleton, frozen rows and tied donor means. The direct covariance calculation agrees with the implementation that sums pairwise signs by harness on synthetic and board data. All 12 observed target estimates and both panel averages match `tables/transport_targets.csv` and `tables/transport.csv` within \(10^{-14}\) in fractional units.

| Simulation | Classical split R̂ | Mean lag-one correlation | Batch SE of mean, pp | Entries changed since preceding draw |
|---|---:|---:|---:|---:|
| DeepSWE | 1.0000 | +0.071 | 0.0037 | 24.9% |
| Terminal-Bench 2.1 | 0.9992 | −0.029 | 0.0034 | 20.7% |
| Terminal-Bench 2.1 within category | 0.9988 | +0.013 | 0.0030 | 15.4% |

The split diagnostic compares variance within and between eight half-chains. The Monte Carlo standard error uses 64 nonoverlapping batches of 16 draws. These diagnostics refer to the scalar gain and cannot establish full mixing, especially with a common starting point. They say little about unobserved tails. The null also omits dependence among attempts, shared infrastructure failures, task-specific scoring artifacts, heterogeneous sensitivity to difficulty and other departures from additive log odds. Any of those could affect agreement. A result inside the reference range cannot rule out interactions whose contributions cancel.

## Reproduction

From the extension directory run `python -B code/margins.py` after generating the transport tables. Set `X_DATA` to the directory containing the pinned `hub.csv.gz` if it differs from `external_inputs`. The script verifies the source and task map digests and uses one CPU worker. The three output CSVs use fractions. Multiply gain columns by 100 for percentage points.

- [Summary and quantiles](../tables/null_summary.csv)
- [Chain seeds and diagnostics](../tables/null_chains.csv)
- [Retained draws](../tables/null_draws.csv)
- [Implementation and tests](../code/margins.py)
