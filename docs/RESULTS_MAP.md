# Manuscript-to-evidence map

The manuscript's terminology is used in the table and figure generator. `RD_WR` denotes the quadratic formula, `2CNF_M0` the additive formula, `BOX_M0` the marginal interval, `BOX_WR` the interval projection, `RD_PERM` the permuted-label control, `CDIOC` the direct calibrated inner/outer interval and `LP_RESTRICTED` the observed-support set. `mem` and `score` distinguish membership and score calibration.

| Manuscript evidence | Frozen inputs | Verification / generated output |
|---|---|---|
| Data partitions and eligibility | `reference/dataset_counts.json`, `reference/test_results.json` | `tab_data.tex`; counts are derived from pinned original inputs |
| Primary coverage and mean log size | 20 numerical archives, grouping maps, `test_results.json` | `replay_grouped.py`; `tab_primary.tex`, `supp_full_primary.tex` |
| Prespecified paired size and coverage differences | Same | `replay_grouped.py`; `tab_contrasts.tex`; 16 p-values and Holm adjustment |
| Score versus membership calibration | Same, including score-calibrated arms | `tab_secondary.tex`, `supp_full_calonly.tex`, `supp_sensitivity.tex`, `fig2_frontier.pdf` |
| Chimeric unions and structural exclusion | Candidate membership arrays, group maps and candidate-type indicators | `replay_checkpoints.py`, `replay_grouped.py`, `verify_descriptive.py`; `tab_chimera.tex`, `supp_chimera.tex`, Figure 4 (`fig3_coherence.pdf` in the historical generator) |
| Exactness, calibration variability, selected configurations, ablations | `development_results.json` | `tab_dev.tex`, `supp_e4.tex`, `supp_e5.tex`, `supp_selected.tex`, Figure 5 (`fig4_coverage.pdf` in the historical generator); archived evidence |
| Standard benchmarks and non-co-occurring pairs | Numerical archives, `test_results.json` | `tab_e6.tex`, Figure 4 (`fig3_coherence.pdf` in the historical generator); independent numerical replay |
| Tree-structured comparisons and calibration under annotation protocol | `additional_results.json` | `tab_tree.tex`, `tab_annotation.tex`, `supp_tree_all.tex`, `supp_tree_coherence.tex`, `supp_e12_all.tex`, `supp_e12_sizes.tex`; archived result regeneration |
| Per-input stage costs | `additional_results.json` | `tab_timing.tex`; archived measurement summary |
| Provenance | `reference/original_source_hashes.json`, `configs/frozen_config.json`, original results | `supp_provenance.tex`, `supp_b2_provenance.tex` |
| Numerical register | Original manuscript register and reconstructed archive-derived outputs | `reproduce_assets.py`; 1,490 entries; six additional descriptive entries have a separate verification scope |

Generated files are placed in `outputs/`. All 24 generated table SHA-256 fingerprints are checked against the source inventory. Rendered manuscript figures and formatted tables are generated locally rather than distributed. The contribution-summary table is narrative, not an independently generated numerical table.

The figure-data verification checks all 96 frontier points and the registered same-target contrast against the frozen results. The figure scripts produce the frontier and a label-only example; the earlier overview generator is not identical to the final overview artwork. The original coherence and coverage generators retain their historical output names.
