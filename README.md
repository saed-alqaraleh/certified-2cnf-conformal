# From Scores to Logic: Certified Pairwise Exclusions for Multi-Label Conformal Prediction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24663835.svg)](https://doi.org/10.5281/zenodo.24663835) [![Release](https://img.shields.io/badge/release-v1.0.0-blue)](https://github.com/saed-alqaraleh/certified-2cnf-conformal/releases/tag/v1.0.0) [![Verification](https://github.com/saed-alqaraleh/certified-2cnf-conformal/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/saed-alqaraleh/certified-2cnf-conformal/actions/workflows/verify.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Research implementation and reproducibility materials for certified 2-CNF prediction sets. A learned, input-dependent quadratic score is converted into unary and binary exclusions using sound clamped upper bounds. The representation supports construction, membership and satisfiability without enumerating the label powerset. Calibration of the formula's own membership score controls expected within-cluster miscoverage under the independence and cluster-exchangeability conditions in the article. Exact model counting is an evaluation operation, not a polynomial-time inference claim.

**Research areas:** conformal prediction · multi-label classification · uncertainty quantification · Boolean constraints · 2-SAT · structured prediction

## Research artifact and availability

| Resource | Persistent access |
|---|---|
| Versioned research implementation | [v1.0.0 release](https://github.com/saed-alqaraleh/certified-2cnf-conformal/releases/tag/v1.0.0) |
| Zenodo record | [10.5281/zenodo.24663835](https://doi.org/10.5281/zenodo.24663835) |
| Numerical evidence and provenance | [Results mapping](docs/RESULTS_MAP.md) · [Source provenance](docs/SOURCE_PROVENANCE.md) |
| Verification and reproduction | [Reproduction scope](docs/REPRODUCTION_SCOPE.md) · [Automated verification](https://github.com/saed-alqaraleh/certified-2cnf-conformal/actions/workflows/verify.yml) |
| Original benchmark data | [Provider links and exact dataset identifiers](data/README.md) |

The versioned public source release includes the implementation, frozen analysis protocols and configurations, numerical evaluation checkpoints, statistical replay code, numerical register, and table- and figure-generation scripts. The archived numerical evidence supports CPU-based verification without downloading the original datasets or fitted models. Source datasets are obtained from their original providers. Frozen-model evaluation additionally requires the separate matching model archive (40 parameter/support artifacts), whose checksum and inventory are recorded in the repository; the ZIP is not included in the source release. See [model replay](docs/MODEL_REPLAY.md) for access requirements and verification commands.

## Experimental scope

The evaluation covers four language tracks (GoEmotions-6/28 and Re-DocRED-6/28) and four multilabel benchmarks (Emotions, Scene, Yeast and Enron). Confirmatory comparisons use frozen models, method-specific membership calibration and paired cluster resampling. Tree-based comparisons, development-file calibration and computation measurements are post hoc analyses. The replay commands reconstruct coverage, set size, paired contrasts and uncertainty intervals directly from the archived numerical evidence. See [results mapping](docs/RESULTS_MAP.md) for the corresponding outputs.

## Quick start

Python 3.13 is the tested replay environment. From the repository root:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-figures.txt
python scripts/demo.py
```

The demonstration computes certified clauses and counts their satisfying assignments for a synthetic two-label score. It needs no datasets or model weights.

The replay dependencies are pinned separately from the original experimental environment recorded in `reference/test_results.json`. No accelerator or network access is required after installing the replay dependencies.

## Reproduction

| Workflow | Inputs | Verification scope |
|---|---|---|
| CPU numerical replay | Included numerical records | 20 checkpoints, 960 method–threshold cells, 880 paired contrasts and 24 regenerated table fingerprints |
| Frozen-model evaluation | Separate verified model archive and provider datasets | 40 parameter/support hashes; model replay on Emotions, Scene and Yeast |
| Full fitting | Original data, frozen protocols and fitting code | Operators supplied; end-to-end refit not verified |


### Tier 1 — numerical replay and publication assets

```sh
python scripts/verify_integrity.py
python scripts/audit_privacy.py
python scripts/validate_archive.py
python scripts/verify_publication_source.py
python -m unittest discover -s tests -v
python -I tests/tree_enumeration.py src/tree.py src/quadratic.py
python scripts/replay_checkpoints.py
python scripts/replay_grouped.py
python scripts/verify_descriptive.py
python scripts/reproduce_assets.py
python scripts/publication_assets.py
python scripts/make_overview_tikz.py outputs/overview_geometry
python scripts/verify_figure_data.py
python scripts/make_fig2_frontier.py figure_data outputs/figures/frontier_article.pdf
python scripts/make_fig3_example_cards.py figure_data outputs/figures/example_label_only.pdf
```

For a Git checkout, `python scripts/audit_history.py --release-content` also verifies every reachable commit and its checksum inventory, rejecting historical rendered manuscript assets. The grouped replay uses the original resampling seed, ordering, estimand and number of draws (10,000 for the primary 0.10 level; 2,000 elsewhere). It independently computes confirmatory paired contrasts and Holm adjustment. A dense resampling-count matrix may require several hundred MB of RAM. Generated assets are written to `outputs/`. Publication assets are generated on demand; rendered article figures and formatted tables are not tracked. The canonical frontier generator uses the exact archived inputs. The distinct diagnostic plots and historical asset outputs are described in [figure generation](figures/README.md). The example generator uses aggregate rater counts, without the source comment. The overview geometry is reproducible with the earlier generator, not the final editable layout. See [reproduction scope](docs/REPRODUCTION_SCOPE.md) for the precise coverage of each command.

### Tier 2 — frozen-model evaluation

The separate frozen model archive contains 40 frozen parameter/support artifacts. Access requires the matching authorized model archive; its archive digest and per-file inventory are recorded in `reference/model_archive.json` and `reference/model_inventory.json`. Verify the archive before extraction. The ZIP contains the `models/` directory; extract it at the repository root, then verify all scientific parameter hashes:

```sh
python scripts/verify_model_archive.py local_data/model_archive.zip
python -m zipfile -e local_data/model_archive.zip .
python scripts/verify_models.py models
python -m pip install -r requirements-models.txt
python scripts/prepare_openml.py emotions local_data/emotions.arff local_data/emotions
python scripts/replay_models.py --track E6_emotions --models models --calibration local_data/emotions/cal+assess.npz --test local_data/emotions/test.npz --workers 2
```

Obtain the original ARFF files from the [data sources](data/README.md). The preparation command checks the scientific array hash, reproduces the frozen split and scales features using only the fitting split. The evaluation command checks model hashes, recalibrates thresholds, constructs regions and compares the resulting arrays to the original checkpoints. Use `scene`, `yeast` or `enron` in place of `emotions` for the other benchmarks. Model replay was verified on Emotions, Scene and Yeast; Enron has a substantially higher counting workload. Language-track input reconstruction is provided by `scripts/prepare_language.py`; input-only checks reproduce the original split hashes. Full encoder-to-prediction equivalence has not been verified. See [feature bundle format](docs/FEATURE_BUNDLES.md) and [model replay](docs/MODEL_REPLAY.md) for the complete commands and archive layout.

### Tier 3 — full model fitting

The mathematical operators, fitting functions and selection/calibration protocols are provided in `src/`, `configs/` and `plans/`. Complete dataset-to-feature and full-fit orchestration is not verified as a standalone release command. The original frozen parameter hashes and results are the reference for exact replay; retraining on different machines is not assumed to be bit-identical.

## Repository organization

| Path | Contents |
|---|---|
| `src/` | Research implementation: quadratic bounds, 2-SAT, fitting, calibration, evaluation and tree comparators |
| `scripts/` | Integrity, privacy, model verification, numerical replay and asset generation |
| `configs/` | Frozen configuration |
| `plans/` | Original frozen analysis protocols |
| `data/` | Data access instructions and numerical evaluation checkpoints |
| `reference/` | Original results, numerical register and provenance hashes |
| `figure_data/` | Verified numerical inputs for on-demand figures |
| `tests/` | Independent mathematical and numerical regression tests |
| `docs/` | Reproduction boundaries, feature schema, results mapping and data rights |

The coverage theorem assumes independent fitting and selection before calibration and exchangeable clusters. The empirical primary calibration pool includes the internal assessment split used during development; the theorem is not asserted unconditionally for that reuse.

## Citation and license

For reproducible research, cite the versioned software release and its archival DOI. Citation metadata is provided in [CITATION.cff](CITATION.cff).

Alqaraleh, S. (2026). *From Scores to Logic: Certified Pairwise Exclusions for Multi-Label Conformal Prediction* (v1.0.0) [Research software]. [Zenodo record](https://doi.org/10.5281/zenodo.24663835) · [Source release](https://github.com/saed-alqaraleh/certified-2cnf-conformal/releases/tag/v1.0.0).

The original software is licensed under the [MIT License](LICENSE). Third-party datasets and data-derived artifacts are governed separately; see [data usage](docs/DATA_USAGE.md).
