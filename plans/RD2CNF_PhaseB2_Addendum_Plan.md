# RD-2CNF Phase B2: addendum analysis plan (v1.0, 21 November 2026)

This addendum registers three analyses added after the confirmatory run of the Phase B plan (v1.3, SHA-256 `ac321dc21e2d4629af299aedd9878c37a1d33fb69c33b554725c5cb8a6cedf3e`). It is fixed before any of them is executed. Its SHA-256 is passed to `rd2cnf_phaseB2.py`, which refuses to run if the file changes. Nothing here alters the confirmatory results, the 16 primary contrasts, or any model: every model is the frozen model of the Phase B run (frozen configuration SHA-256 `7c356c9d51924907dc0f0efe735f53dfc30e938461b4b61a5054d9135f067bd0`), loaded and checked against its recorded hash.

Status of each analysis:

- E12a uses no test data.
- E12b and E13 read the official test files a second time with frozen models. They are post hoc analyses and are reported in a separate, labelled section.
- E14 measures computation only.

## 1. Inputs and reproduction check

The script rebuilds the confirmatory inputs (internal splits, official test sets, benchmark held-out portions) with the Phase B loaders and the frozen models.

**Reproduction check.** For every track, membership-calibrated arm and ε, it recomputes the calibrated thresholds and the unit memberships on the rebuilt test inputs. It compares them with the thresholds in `test_results.json` and the memberships stored in the confirmatory checkpoints.

- **Exact agreement.** The stored per-region results of the Phase B arms are reused for pairing.
- **Otherwise.** The quadratic 2-CNF set is re-evaluated on the rebuilt inputs and used for pairing. The number of disagreeing units is reported.

## 2. E12: Re-DocRED calibration under the test annotation protocol

**Question.** Re-DocRED's evaluation documents received a second, recall-oriented annotation round that its training documents did not. Is the coverage shortfall on the test file explained by that difference between the calibration pool (training file) and the test file?

**Data.** The development file `dev_revised.json` of the pinned release. Documents are eligible under the same rule as the test file: at least two distinct entity pairs carrying a relation. Then the per-track filter applies: at least two entity pairs carrying a tracked relation. No development document duplicates a training or test document; the script verifies this by the normalized text fingerprint and drops any duplicate.

**Features.** Entity features are computed with the archived encoder revision, exactly as for the test file.

### E12a (no test data)

**Design.** R = 1,000 random partitions of the eligible development documents, by normalized title group, into a calibration half and an evaluation half (seed 20261201). For each partition, track, membership-calibrated arm and ε ∈ {0.05, 0.10, 0.15, 0.20}, the script reports the evaluation-half coverage (cluster-weighted, documents as clusters) under two calibrations:

- **pool:** the threshold calibrated on the internal training-file pool (calibration ∪ assessment), as in the confirmatory run;
- **matched:** the threshold calibrated on the development calibration half.

**Outputs.**

- Mean, 5th and 95th percentiles over partitions, and the share of partitions below 1 − ε.
- The pool-calibrated coverage on the whole development file.
- Annotated entity pairs per document in the development file and in the pool.

**Reading rule (fixed now).** The annotation-protocol explanation is supported for a track when two conditions both hold:

- for the quadratic 2-CNF set at ε = 0.10, the mean matched coverage is at least 1 − ε − 0.005;
- the mean pool coverage on the same evaluation halves is below 1 − ε.

Otherwise it is reported as not supported for that track.

### E12b (post hoc; reads the test file)

**Design.** Thresholds are calibrated on all eligible development documents and applied to the official test file.

**Outputs.**

- Coverage for every membership-calibrated arm at every ε, with 95% cluster-bootstrap intervals (2,000 resamples).
- Mean log₂ size of every membership-calibrated arm at ε = 0.10.
- The four primary contrasts against the quadratic 2-CNF set, with 10,000 paired document-bootstrap resamples. Holm adjustment is applied over the 8 contrasts (2 tracks × 4).

## 3. E13: tree-structured comparators of Cauchois et al. (2021) (post hoc; reads the test files)

**Method.** PGM-CQC, as specified in Cauchois, Gupta and Duchi (2021), Section 3.3.2, Algorithms 2 and 5.

- **Per-task scores** s_k(x) are the logits of the frozen marginal model.
- **Model** (on the fit split):

  p(y | x) ∝ exp(Σ_k α_kᵀ φ_k(y_k, x) + Σ_{(k,l) ∈ T} β_{kl}(y_k, y_l)),

  where φ_k(y_k, x) = ½((y_k − 1) s_k(x), (y_k + 1) s_k(x)) with y_k ∈ {−1, 1}, and each β_{kl} is a centered 2 × 2 table.
- **Tree T** (Algorithm 5). Each single-edge model is fitted by maximum likelihood. Edge weights are its in-sample sum of log p(y_k, y_l | x) − log p(y_k | x) − log p(y_l | x). The tree is the maximum-weight spanning tree (Kruskal). The full tree model is then fitted by maximum likelihood with exact sum-product.
- **Fitting choices** (not specified by the paper): L-BFGS-B; ridge penalty 10⁻⁴ on all parameters for numerical stability; each cluster carries equal total weight, as for every other model in this study.
- **Score.** The unnormalized log-probability s(x, y).
- **Quantile step.** q̂_ε is a one-hidden-layer network with 16 rectified linear units, fitted by pinball loss at level ε on the tune split with cluster weights (the paper's architecture).
- **Max-marginals** come from exact max-product on the tree.

**Arms** (calibration on the internal calibration ∪ assessment pool, cluster-weighted conformal risk control with loss bound 1):

- `PGM_IO|score`: the published procedure (Algorithm 2). The threshold is calibrated on q̂_ε(x) − s(x, y), and the output is the inner–outer interval built from max-marginals.
- `PGM_IO|mem`: the same interval family calibrated on its own membership score, q̂_ε(x) − min_k M_k(x; y_k), where M_k(x; v) is the max-marginal of label k at value v.
- `PGM_UNION|score`: the published union refinement with m = 2, applied to `PGM_IO|score`.
  - In every region with at least two free labels, the pair of free labels with the most negative Pearson correlation in the fit split is chosen.
  - For each of the four assignments of that pair, the clamped max-marginals (max-product with the pair fixed) define one interval.
  - The set is the union of the feasible intervals.

**Tracks.** All eight tracks (four language tracks and four benchmarks). For the language tracks the evaluation block is the primary block (calibration ∪ assessment calibration, overlapping GoEmotions comments excluded).

**Metrics.** As in Phase B:

- Cluster-weighted coverage and exact mean log₂ size. Interval and union sizes are counted in closed form.
- Chimeric-union rejection: the conditional rate, and the rate over candidates inside both the comparator and the quadratic set.
- Certified exclusions of never-co-occurring pairs (benchmarks).

**Contrasts.** Comparator minus quadratic 2-CNF in cluster-mean log₂ size, with paired cluster bootstrap (10,000 resamples at ε = 0.10, 2,000 otherwise; seed 20261121 as in Phase B). Holm adjustment is applied over the 12 language-track contrasts at ε = 0.10 (3 arms × 4 tracks).

## 4. E14: computation on one machine

All per-input timings are measured on the same machine, in a single process with numerical libraries limited to one thread:

- predicting the couplings;
- the clamped bounds;
- clause extraction and closure;
- one membership test;
- exact counting (evaluation only);
- PGM max-marginals.

**Inputs.** Up to 1,000 test regions per track. The bounds are timed in batches of 64 inputs.

**Report.** Median and mean milliseconds per input, with the processor model and the core count.

## 5. Reporting

Every outcome is reported, favourable or not, in a section separate from the confirmatory results and labelled as post hoc (E12b, E13) or as development evidence (E12a). The 16 primary contrasts and all confirmatory statements stand unchanged.
