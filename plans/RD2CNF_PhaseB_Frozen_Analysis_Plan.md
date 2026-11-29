# RD-2CNF Phase B: frozen analysis plan (v1.3, 20 November 2026)

This plan was frozen before any new scoring (v1.0) and amended before approval and before any test split was read (v1.1–v1.3; Section 14). Its SHA-256 is passed to the execution script at the confirmatory stage; any edit after approval invalidates the run. Everything here applies to the script `rd2cnf_phaseB.py` (SHA-256 `c578029b3af92a67de4a7e23b55dd3f7ad13666176fc163f5ca38597bde46484`) and the ingestion check `rd2cnf_validate_results.py` (SHA-256 `3bbe4ba70287742e29bc75a1e86a09b0c0c1a702b9c950fb75be242bb938bb42`).

## 1. Questions and estimands

Q1. At matched calibration (each set calibrated on its own membership score at level ε), are 2-CNF sets built from a learned quadratic score smaller than (a) the interval set of the same marginal model, (b) the additive 2-CNF set of the same marginal model, (c) the same construction trained on within-cluster permuted labels, and (d) the inner–outer method of Cauchois et al. (2021, Algorithm 3, CDioC)?

Q2. Do the 2-CNF sets exclude unions of covered label vectors that every interval set must contain, and at what rate under a common denominator?

Q3. How far is the 2-CNF set from the exact superlevel set of the same score (q ≤ 14 by enumeration; q = 28 by exact clamped maxima on a subsample)?

Q4. How variable is achieved coverage over random calibration/test partitions with the models fixed?

Estimands (all reported per track and ε):

- Coverage (guaranteed estimand): cluster-weighted coverage, the mean over clusters of the within-cluster fraction of label vectors inside the set. Clusters: comments (GoEmotions; vectors = raters), documents (Re-DocRED; vectors = active entity pairs), instances (E6). The finite-sample guarantee is E[cluster coverage] ≥ 1 − ε under cluster exchangeability. Unit-weighted coverage is reported as secondary.
- Set size: log₂|Γ| per region (one region per comment, entity pair, or instance), averaged within cluster, then across clusters. Empty sets enter as 0 bits and their share is reported. Each region is flagged exact or upper bound (the counter's clique/edge-packing fallback beyond 4,096 DPLL calls); the fallback share is reported for every arm.
- Contrasts: paired differences in cluster-mean log₂ size (bits). 2^Δ is reported as a geometric-mean size ratio.
- Coherence: chimeric-union rejection. A candidate is (region, vector a, vector b) with a ≠ b, a ∨ b not observed in the cluster (GoEmotions: two raters of a comment; Re-DocRED: an entity pair's vector with its direction swap, or with another pair's vector in the same document, as in the archived code). Conditional rate: among candidates with a and b both inside the arm's set, the share whose union is excluded (archived definition; arm-specific denominator). Common-denominator rate: the same share restricted to candidates whose a and b are inside the sets of every membership-calibrated arm except LP_RESTRICTED.
- E6 coherence: among label pairs never co-occurring in the fit ∪ tune portion, the share of (region, pair) cases with both labels individually admissible in which the set certifies the exclusion clause (¬y_j ∨ ¬y_k). Boxes certify none by construction.

## 2. Data, splits, and exclusions

Development data (already used; development evidence only): the archived internal splits. GoEmotions: 6,000 comments from the official training file in 4,798 thread/text components; fit 3,200, tune 801, cal 1,000, assess 999 (`splits.json`, SHA-256 `a4ba5ccf…`). Re-DocRED: the 1,850-document title-grouped pool of the firewalled training file (`doc_splits.json`, SHA-256 `4462e2d7…`); after track filtering the assess split holds 280 documents / 3,026 pairs (q = 6) and 336 documents / 4,208 pairs (q = 28).

Confirmatory data (used once, by the confirm stage only):

- GoEmotions official `test.tsv` IDs joined to the raw rater archives with the archived filters (very-unclear ratings dropped; duplicate (id, rater) conflicts abort the run). Primary analysis excludes test comments whose normalized text or Reddit `link_id` appears among the 6,000 internal comments; a pre-declared sensitivity analysis keeps them. Bootstrap groups are text/thread components among test comments.
- Re-DocRED `test_revised.json` from the pinned commit `ccfb54f5…`; documents whose NFKC text fingerprint matches any training or development document are removed; eligibility and track filtering as in development. The file hash is recorded at first download. Entity features are computed with the archived encoder revision without cache reuse.
- E6: the held-out 20% portion of each benchmark (Section 9).

## 3. Frozen configuration (one rule for every track)

- Structure: zero-diagonal quadratic score; unary terms anchored to the marginal model (u ≡ u_M0, only pairwise parameters trained); clamped pairwise upper bound with the archived α heuristic (12 sign updates from α = 0.5); 2-SAT closure; archived trainers and epochs.
- Marginal models: GoEmotions, the archived v2 M0 (weight decay 1e-4, selected on tune); Re-DocRED, the archived Pro M0 (1e-4); E6, the Pro trainer with 1e-4.
- Tune-split rule for (pairwise weight decay, γ₊): grid {5e-4, 1e-3, 1e-2, 5e-2} × {0, 0.05, 0.15, 0.50, 99}; the tune split is divided by bootstrap group (seed 20261124) into halves A and B; the 2-CNF set is membership-calibrated on A at ε = 0.10; the configuration with the smallest mean log₂ size on B is selected; ties go to smaller γ₊, then larger decay. The rule is applied separately to the true-label model and to the permuted-label model of each track. The assessment and test splits play no part in it.
- Models are fitted once in the development stage, saved with SHA-256 hashes in `frozen_config.json`, and loaded unchanged by the confirm stage. A resumed development run loads the models already fitted in that run (checked against their recorded hashes) instead of refitting them.

## 4. Arms

Membership-calibrated (primary): BOX_M0 (interval set of the marginal model), 2CNF_M0 (additive 2-CNF), BOX_WR (interval projection of the quadratic set), RD_WR (quadratic 2-CNF, proposed), RD_PERM (quadratic 2-CNF trained on within-cluster permuted labels; E6: column-wise permutation across instances), CDIOC (Cauchois et al. 2021, Algorithm 3: per-label scores are the marginal-model logits; two quantile regressions, one hidden layer of 16 ReLU units, pinball loss at level ε/2, fitted on the tune split with cluster weights; calibration of the combined score on the calibration split), LP_RESTRICTED (label vectors observed in fit ∪ tune, ranked by the additive marginal score; secondary baseline).

Score-calibrated (draft protocol, secondary): BOX_M0, 2CNF_M0, BOX_WR, RD_WR, RD_PERM calibrated on the score of the underlying model, reproducing the draft's arms IO_CP_M0, 2CNF_M0, IO_CP_WR, RD_2CNF_WR, RD_2CNF_Perm.

## 5. Calibration

Cluster-weighted conformal risk control with loss bound 1 (archived `calibrate_cluster_quantile`). Membership scores: BOX_M0, the largest coordinate regret; 2CNF_M0, the sum of the two largest regrets; BOX_WR, Q − min_j max_{k,b′} B_jk(y_j, b′); RD_WR and RD_PERM, Q − min_{j<k} B_jk(y_j, y_k); CDIOC, max(max_{k∈y} (t̂_out − s_k), max_{k∉y} (s_k − t̂_in)); LP_RESTRICTED, the additive score on the support and +∞ off it. Membership in each set is equivalent to its score being at most the threshold; the script verifies this equivalence for every evaluated unit of every arm, LP_RESTRICTED included, and reports mismatches. When a calibrated threshold is +∞ (more than an ε share of calibration scores are +∞), the set is the whole space {0,1}^q. Because Proposition 3 gives r ≤ s pointwise, the membership-calibrated 2-CNF set is contained in the score-calibrated one at every ε; membership calibration is therefore adopted a priori (rule R3).

Confirmatory calibration set: internal cal ∪ assess (primary); internal cal only (sensitivity).

## 6. Grid, primary analysis, multiplicity, uncertainty

- ε ∈ {0.05, 0.10, 0.15, 0.20}; tracks GoE_q6, GoE_q28, ReD_q6, ReD_q28 (confirmatory family) and E6 datasets (secondary).
- Primary family (16 contrasts): at ε = 0.10 in the primary block, for each NLP track, BOX_M0|mem − RD_WR|mem, 2CNF_M0|mem − RD_WR|mem, RD_PERM|mem − RD_WR|mem, CDIOC|mem − RD_WR|mem. Two-sided bootstrap p-values with Holm adjustment across the 16; a contrast is supported when its mean is positive and its Holm-adjusted p < 0.05.
- Uncertainty: paired cluster bootstrap with bootstrap groups as resampling units (GoEmotions text/thread components, Re-DocRED documents, E6 instances), conditional on the fitted models and the calibration set; 10,000 resamples for the primary block at ε = 0.10, 2,000 elsewhere; percentile 95% intervals for means and ratio-of-sums rates. Calibration variability is quantified by E4.

## 7. Pre-declared secondary and sensitivity analyses (confirm stage)

All arms at all ε; the score-calibrated arms; calibration on cal only; GoEmotions with overlapping comments retained; unit-weighted coverage; fallback and empty-set shares; conditional and common-denominator rejection; E6 held-out portions.

## 8. Development-only experiments (dev stage; internal splits; no test data)

- E0: configuration manifest, number audit, fallback and empty-set rates, track-level counts, the m8 statistic (rater vectors assigning admiration or gratitude together with annoyance or disapproval, and all four), and the converse statistics.
- E2a/E2b: all arms of Section 4 on the assessment split at all ε.
- E3: q ≤ 14, enumeration of all 2^q vectors: gap between the 2-CNF set and the exact superlevel set of the same score at the same threshold, the exact joint conformal predictor (true maximum, calibrated on cal), and counter validation; q = 28, exact clamped maxima (persistency reduction plus branch and bound) on 50 assessment regions per track (seed 20261123): slack B − M*, missed-clause share, and the size gap at the same threshold.
- E4: R = 1,000 random group-level partitions of the pooled cal ∪ assess clusters into calibration (original cal size) and test; mean, 5th and 95th percentiles of coverage and the share below 1 − ε, for every arm, mode and ε (seed 20261122).
- E5 (one factor at a time, ε = 0.10): jointly trained unary terms at the selected (decay, γ₊); permuted model with the true-label model's hyperparameters; γ₊ grid at the selected decay. Paired contrasts against the selected anchored model.
- Seeds 23 and 37 at the selected configuration; E8 per-region timing of set construction and counting; E9 linear-programming roof-dual bound against the clamped bound and the exact maximum on 200 regions at q = 6.

## 9. E6 benchmarks

OpenML multi-label datasets identified by data ID: `emotions` (ID 40589, version 3; 593 × 72, q = 6), `scene` (ID 40595, version 4; 2,407 × 294, q = 6), `yeast` (ID 40597, version 4; 2,417 × 103, q = 14), `enron` (ID 40590, version 2; 1,702 × 1,001, q = 53). Name, version and shapes are verified; a download is attempted up to three times, 60 s apart; any mismatch or download failure is reported as not run. Seeded split (20261125): fit 45%, tune 10%, cal 15%, assess 10%, held-out test 20%; features standardized on fit. Clusters are instances. Every dataset attempted is reported (R7).

## 10. Decision rules (frozen)

- R1: in a track, the ordering RD_WR|mem < 2CNF_M0|mem < BOX_M0|mem holds when both "2CNF_M0|mem − RD_WR|mem" and "BOX_M0|mem − 2CNF_M0|mem" have 95% lower bounds above zero (primary block, ε = 0.10). If it holds in all four NLP tracks, the headline is smaller sets at matched calibration together with chimeric-union rejection; otherwise results are stated per track.
- R2: if the matched-calibration gap BOX_M0|mem − 2CNF_M0|mem is below half the score-calibrated gap in either q = 28 track, the draft's 13–19-bit framing is dropped; the article leads with coherence and the learned-interaction contrasts and reports interval comparisons at matched calibration.
- R3: membership calibration is primary for every arm (Section 5).
- R4 (development): small relaxation gap when, at ε = 0.10, the mean gap is ≤ 0.10 bits with ≥ 90% of regions at zero gap (q ≤ 14), and the missed-clause share is ≤ 5% (q = 28). If met, the article reports measured near-exactness with the numbers; otherwise it presents the 2-CNF set as a certified outer approximation with its measured gap.
- R5: any primary contrast that is not supported (Section 6) is stated plainly at abstract level; the corresponding development results become exploratory.
- R6: anchoring claims are made only for tracks where E5's joint-minus-anchored contrast (membership mode) has a 95% interval excluding zero in favor of anchoring.
- R7: every E6 dataset attempted is reported.
- Coverage alert: a primary-block cluster coverage below 1 − ε − 0.03 in any track is reported at abstract level as a possible exchangeability failure between calibration and test data.

## 11. Seeds

Model 11 (sensitivity 23, 37); bootstrap 20261121; E4 20261122; E3 subsample 20261123; tune halves 20261124; E6 split 20261125 (permutation null 20261126); archived split seeds 20261020 (GoEmotions) and 20261021 (Re-DocRED).

## 12. Execution protocol

1. `verify`: unit tests (bound soundness, r ≤ s, counter against the original and enumeration, exact clamped maxima, membership consistency), input hashes, and a reproduction gate that re-runs the archived ε = 0.10 configurations of both domains with the original functions. The gate passes when every summary metric is within the pre-declared tolerances (coverage 0.002, bits and gap 0.01, mean gap clauses 0.25, rejection rate 0.005, candidate counts 1%); exact agreement is reported separately. The development stage refuses to run unless the gate passes.
2. `dev`: Sections 3, 8 and 9 on internal data; writes `dev_results.json`, the saved models, and `frozen_config.json`, then prints the confirm command with both hashes.
3. Approval: the author confirms this plan's SHA-256 and the printed `frozen_config.json` SHA-256.
4. `confirm`: runs only with `--plan-sha256`, `--frozen-config-sha256` and `--i-approve-the-single-test-run`; checks script and model hashes; writes a lock at start; resumes an interrupted run from checkpoints without refitting or re-selecting anything; refuses to run again once `test_results.json` exists.
5. `rd2cnf_validate_results.py RESULTS_DIR PLAN_FILE`: structural checks and mechanical application of R1, R2, R5.

Deviations: any change to data, configuration, arms, metrics or rules after the confirm stage starts is reported as a deviation with its reason; no result is replaced.

## 13. Not run in this plan

- E7 (refit on the full 43,410-comment GoEmotions pool) and use of the 3,040 eligible Re-DocRED documents beyond the 1,850-document pool: not run; the confirmatory evaluation keeps the archived fitted pools so that development and confirmatory results share one configuration.
- E10 (stronger encoder): not run.
- The tree-structured methods of Cauchois et al. (PGM-CQC, ArbiTree-CQC) and their index-based unions of intervals: not implemented; CDIOC is the implemented literature baseline, and BOX_WR is the interval projection of the same quadratic score.

## 14. Amendments (made before approval; no test split read)

A1 (20 November 2026). E6 datasets are identified by OpenML data ID (Section 9). Version 1.0 named "version 1", which does not identify the intended datasets: OpenML has no active version 1 of `emotions` or `enron`, and version 1 of `yeast` (ID 181) is the 1,484-instance single-label UCI dataset. The four IDs are the multi-label uploads of 16 February 2017. The first development run (script v1.0.0, 19–20 November 2026) recorded all four E6 datasets as not run: three by a temporary OpenML outage (HTTP 503) and `enron` because version 1 was not found. No E6 data had been loaded.

A2 (20 November 2026). The development-stage reading of R1 in `dev_results.json` used the contrast BOX_M0|mem − RD_WR|mem in place of BOX_M0|mem − 2CNF_M0|mem. It is corrected in the script. The confirmatory application of R1 in `rd2cnf_validate_results.py` already used the rule as written in Section 10.

A3 (20 November 2026). The amended development run reuses the checkpoints of the first run for the four NLP tracks (tune-split selections and evaluations; the code for these tracks is unchanged) and refits their models. It is valid only if every refitted model hash (M0, WR, PERM) equals the hash recorded by the first run (`frozen_config.json` SHA-256 `d6fb9a11833e36f639884f7af5a0b121343d55926ad0972d794dc91ae56ce76e`). Otherwise the development checkpoints and models are discarded and the development stage is rerun from the start.

A4 (20 November 2026). LP_RESTRICTED at an infinite threshold. Its membership score is +∞ for label vectors outside the observed support, so when more than an ε share of calibration scores are +∞ the calibrated threshold is +∞ and the set {y : r(y) ≤ τ} is the whole space {0,1}^q. Script v1.0.1 returned only the support in that case. The amended development run (script v1.0.1, `frozen_config.json` SHA-256 `8a4f4143b0b239f5800b8bdbbbb3e577774b357b76912f31f82f8d0199d5ef39`) showed this for E6 `enron` at every ε and E6 `emotions` at ε = 0.05: assessment coverage 0.62 on `enron`, while E4, which uses the score, gave 1.0. Script v1.0.2 returns {0,1}^q at an infinite threshold. It includes LP_RESTRICTED in the membership consistency checks of the self-test, development and confirm stages, and the self-test now covers both a finite and an infinite threshold. The E6 development checkpoints and models of that run are set aside and recomputed. The four NLP tracks are reused under the A3 condition: their LP_RESTRICTED thresholds are finite, so their evaluations are unaffected. LP_RESTRICTED is a secondary baseline and is not in the primary family.

A5 (20 November 2026). The A3 condition failed in the third development run (script v1.0.2; `frozen_config.json` SHA-256 `70307504171e34e7e151ccd284cb6fb350d61931994037a03181278110bae24d`). That run used a Colab T4 runtime with 8 CPU cores; runs 1 and 2 used 12-core L4 and A100 runtimes and agreed with each other.
- What differed: the refitted WR and PERM models of GoE_q28 and ReD_q28 did not reproduce the hashes of run 1.
- What reproduced exactly: the M0 and CDIOC models of every track, every q = 6 model, and every E6 model.
- Likely cause: the trainer is pure NumPy and its inputs and M0 models were identical, so the most likely cause is hardware-dependent floating-point results in the linear-algebra kernels. This was not investigated further.

As A3 prescribes, all development checkpoints and models are set aside and the development stage is rerun from the start (run 4).

Script v1.0.3 fits each track's models once per development run and records their hashes in the checkpoints. A resumed run loads the saved models instead of refitting them, and it stops if a saved model file no longer matches its recorded hash. Every development result therefore refers to the saved models, even if a run resumes on a different machine.

The confirm stage already loads the saved models without refitting. Bit-level reproduction of the q = 28 pairwise fits is not claimed across machine types; reproducibility of the reported results rests on the released models and their hashes.
