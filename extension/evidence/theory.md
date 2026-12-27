# How much can task assignment improve a fixed harness mix?

**Conditional mathematical result and synthetic checks, 26 December 2026.** Fix the tasks, the available arms and every destination count before scoring. A gain from assigning each harness to better-suited tasks is possible exactly when some active pair's true success gap varies across tasks. The result bounds an informed optimum. A learner may capture none of the gain. The calculations below use synthetic matrices only.

## Fixed counts and a uniform assignment reference

There are n equally weighted tasks. For active harness a let m_a be its positive integer quota, with Σ m_a = n, and q_a = m_a/n. Drop zero-quota arms and call the remaining count K. A stay decision may be one of those arms. The one-attempt success probabilities p_ia lie in [0,1]. Use E for the equal-weight task average and variance divisor n. Each feasible assignment x has one 1 per row, with column sums m. A uniform random permutation of the destination labels has expected success B = Σ_a q_a E p_ia.

Write T(x) = E Σ_a (x_ia − q_a) p_ia and T* = max_x T(x). These measure targeting over the fixed mix. If a common default b has value E p_ib, the total gain is B − E p_ib + T(x). The first term can offset the second. Comparing identical marginal counts also leaves task-dependent costs uncontrolled.

Define

    v_ia = p_ia − E p_ia
    r_ia = v_ia − Σ_b q_b v_ib
    H    = E Σ_a q_a r_ia² = Σ_{a<b} q_a q_b Var(p_ia − p_ib).

The identity follows by expanding the weighted variance across arms and averaging over tasks. When K = 1, H = T* = 0. For K ≥ 2 put C = 2(1 − 1/n)(1 − min_a q_a). Then

    H/2 ≤ H/C ≤ T* ≤ min{ sqrt((K−1) H), 1 − Σ_a q_a² }.

### Proof

The margins imply T(x) = E Σ_a (x_ia − q_a) r_ia even for fractional assignments. The centering removes all task-only and arm-only terms. For any two arms set d_i = p_ia − p_ib. Since d_i lies in [−1,1], |d_i − E d_i| ≤ 2(1 − 1/n). In r_ia the term b = a vanishes, giving |r_ia| ≤ 2(1 − 1/n)(1 − q_a) ≤ C.

Take the fractional assignment x_ia = q_a(1 + r_ia/C). Its entries are nonnegative, Σ_a q_a r_ia = 0 gives the row sums and E r_ia = 0 gives the column sums. Its gain equals H/C. Replace column a by m_a copies of x_ia/m_a. The square matrix has every row and column sum equal to one. By the [Birkhoff–von Neumann theorem, Tropp §5](https://www.tropp.caltech.edu/notes/Tro22-Matrix-Analysis-LN.pdf), it is a convex combination of permutation matrices. Each permutation assigns exactly m_a rows to arm a. At least one attains the fractional value or higher. Also C ≤ 2.

For integral x, E Σ_a q_a (x_ia/q_a − 1)² = K−1. Weighted Cauchy–Schwarz gives the square-root bound. If a is the chosen arm for row i, its advantage over the random mix is Σ_b q_b(p_ia − p_ib) ≤ 1 − q_a. Averaging gives the other upper bound. This proves the claim and the equivalence T* = 0 iff H = 0.

### Boundary examples

* For K equally frequent arms, let each task succeed on one arm only, with each arm specialized on n/K tasks. Then T* = 1 − 1/K and H = (K−1)/K². Both upper bounds are attained.
* With two arms and minority share q ≤ 1/2, let the minority arm's gap be −1 on one row and +1 on all other rows. The optimum avoids the adverse row. T* = 2q/n and H = 4q(1−q)(n−1)/n², attaining H/C. Setting q = 1/n and taking n large makes T*/H approach 1/2. The universal coefficient cannot be increased. This does not establish optimality of every bound for every fixed quota vector.
* In binary groups H = q(1−q) Var(d). Large gaps of constant sign can yield positive targeting over a forced mix while the best default remains preferable. A single active arm has no scope for reassignment even when an excluded arm is superior.

For frozen strata with weights w_g summing to one, apply the bounds separately and average. A looser pooled inequality is H_pool/2 ≤ Σ_g w_g T*_g ≤ sqrt(H_pool Σ_g w_g(K_g−1)), with H_pool = Σ_g w_g H_g. This follows from Cauchy–Schwarz over strata.

## Measuring H and distinguishing execution noise

Hold groups and quotas fixed independently of evaluation noise. For two conditionally independent run matrices A and B with the same conditional mean p, apply the centering separately. Linearity gives

    E_runs [ E_i Σ_a q_a r_ia(A) r_ia(B) ] = H.

Within each matrix the rows may be dependent. With L ≥ 2 independent executions of the entire matrix, averaging over all distinct ordered run pairs also gives H in expectation. The pair terms share runs. Do not count them as independent observations. The cross-product can be negative and truncating it at zero introduces upward bias. Transforming a noisy point estimate through the bounds gives no confidence guarantee. With one execution per cell, these cross-products are unavailable.

For independent Bernoulli noise across all cells and repeats, centering the L-run average and squaring instead gives expectation

    H + (1 − 1/n) E_i Σ_a q_a(1−q_a) p_ia(1−p_ia) / L.

Task centering removes 1/n of the average noise variance. Weighted arm centering subtracts the variance of each row's weighted average, yielding q_a(1−q_a). Shared execution effects can change this formula. For an operational comparison, optimize all assignments on A, evaluate against uniform assignment on B, reverse, and average. Under independence and stationarity this procedure has expected gain at most T*. It uses privileged task-specific repetitions and can lose on an observed panel. Reusing the same outcomes to optimize and score has expected gain at least T* by convexity.

## Reproduction and stress tests

Run `python -B code/theory.py` from the extension directory using the [pinned environment](../requirements.txt). The [single-threaded script](../code/theory.py) writes [theory.csv](theory.csv) without reading any study files. All reported gains in the CSV are probability differences. H and its estimates are squared probability differences.

The deterministic tests use **1,315 matrix and quota combinations**. There are 768 exhaustive cases for four rows and two arms and 512 for three rows and three arms, covering every binary matrix and positive integer quota vector. Every feasible allocation is enumerated in these cases and checked against the assignment solver. Additional cases cover one active arm, additive rows, extremizers and random integer scores with 2, 3 and 29 arms. The script checks the pairwise identity, margins and inequalities with integer arithmetic. It repeatedly extracts a perfect matching of positive slots and subtracts its minimum weight until the residual matrix is exactly zero. The CSV records the largest number of extracted permutations and smallest initial slot probability per test family.

The simulations use **400 synthetic panels per setting**, with uniform quotas on 24 rows for K = 2 or 3 and 58 rows for K = 29. Each panel redraws the outcomes conditional on the same probability matrix. The null sets every p to 0.5. A specialist succeeds with probability 0.7 on its assigned rows and 0.3 elsewhere. Every arm has the same number of specialist rows. The duplicate condition reuses one null draw for all repetitions. Drift starts with a ±0.2 specialist pattern around 0.5 and reverses it, scaling by the ratio of block lengths to preserve the pooled probability 0.5. The first block has floor(L/2) runs. Ties use the pinned solver's deterministic order. Each setting has a fixed seed. Simulations check analytical moment expectations with a six-Monte-Carlo-standard-error tolerance as a software check.

| K = 29, null | Apparent gain, pp | Split gain, pp | Plug-in H | Cross-product H |
| --- | ---: | ---: | ---: | ---: |
| 1 run | 50.04 | unavailable | 0.23701 | unavailable |
| 3 runs | 49.22 | +0.28 | 0.07924 | +0.000241 |
| 5 runs | 41.06 | −0.35 | 0.04734 | −0.000146 |
| 10 runs | 29.80 | −0.06 | 0.02370 | +0.000008 |

In the ten-run null, split gain has Monte Carlo standard error 0.109 pp. Duplicating one run ten times yields +49.98 pp split gain, and reversed preferences yield −8.93 pp. Both violate the cross-product assumptions despite having the same pooled p. In the stationary specialist case the true optimum is +38.62 pp, while the ten-run split achieves +16.51 pp. These deliberately constructed examples demonstrate failure modes. They cannot diagnose a particular archive.

The CSV fields `plugin`, `cross` and `all_pairs` report mean squared plug-in, block cross-product and distinct-run-pair estimates of H. The corresponding expected values in the failure scenarios reflect the simulation law. `negative_share` counts cross-products below −10⁻¹² and `clipped_cross` averages the positive part. `apparent` uses the same runs for assignment and scoring, while `split` uses the opposite block. Fields ending in `mcse` quantify simulation error across 400 panels. Blank cells indicate inapplicable statistics. The `upper` field is the square-root term and `cap` the separate count bound.

## Relation to existing results

[RATE](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002561/) and [multi-arm Qini curves](https://arxiv.org/abs/2306.11979) assess targeting against allocation references. [Work on ideal treatment selection](https://academic.oup.com/aje/article/193/8/1161/7658882) bounds individualization gains from summary moments. [RouteMatrix, §4 and Appendix E](https://arxiv.org/pdf/2612.09311) already compares routing to shuffled assignments preserving usage, and [Why LLM Routing Is Hard, §§5 and 7](https://arxiv.org/html/2612.26120v1) studies squared gaps, selection bias and disjoint valuation. Here the specific question concerns an exact destination count for each active arm and the variation in pairwise gaps after removing task and arm means. The derivation combines standard allocation and moment arguments. This bounded comparison establishes no priority claim.
