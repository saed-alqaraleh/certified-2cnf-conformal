# Frozen-model evaluation

The model inventory (`reference/model_inventory.json`) specifies the original scientific parameter hashes, SHA-256 file hashes and sizes for all eight tracks. Each track has five files: `m0.npz`, `wr.npz`, `perm.npz`, `cdioc.npz`, and `support.npy`. The model archive is distributed separately from Git. Observed support matrices contain dataset-derived label configurations; data and model artifacts are governed separately from the code license.

The frozen model verification does not require datasets or fitting. Check the ZIP before extraction with `python scripts/verify_model_archive.py path/to/model_archive.zip`. Extract at the repository root (the archive already contains the `models/` prefix), then verify every parameter hash:

```sh
python scripts/verify_models.py models
```

## OpenML benchmark inputs

The provider data are required locally; they are not redistributed. Obtain the specified ARFF versions from OpenML. The four array fingerprints are checked against the frozen configuration before splitting or standardization. The frozen split rule uses seed 20261125, fractions 45%, 10%, 15%, 10%, and the remainder for fitting, tuning, calibration, assessment, and test, respectively. Only the fitting data determine the feature means and standard deviations.

| Track | OpenML ID | Version | Provider download file ID |
|---|---:|---:|---:|
| emotions | 40589 | 3 | 4644182 |
| scene | 40595 | 4 | 4644188 |
| yeast | 40597 | 4 | 4644190 |
| enron | 40590 | 2 | 4644183 |

Install `requirements-models.txt`. With the provider's ARFF or compressed ARFF saved locally, run:

```sh
python scripts/prepare_openml.py emotions local_data/emotions.arff local_data/emotions
python scripts/replay_models.py --track E6_emotions --models models --calibration local_data/emotions/cal+assess.npz --test local_data/emotions/test.npz --workers 2
python scripts/replay_models.py --track E6_emotions --models models --calibration local_data/emotions/cal.npz --test local_data/emotions/test.npz --block 'cal|test' --workers 2
```

The evaluation computes marginal and quadratic potentials, clamped bounds, membership scores, independent thresholds, formula closure, set size and membership decisions using the frozen models. It compares each threshold and all 14 non-timing outcome arrays for each method-level cell to the original checkpoint. Hardware-dependent timing is deliberately excluded from the comparison. Use `--epsilon 0.10` for a single coverage level. The enron track has 53 labels and requires more memory and time than the six-label tracks.

## Language-track feature bundles

`replay_models.py` also accepts the language-track feature bundles produced using the original dataset and encoder pipelines. The exact feature order, cluster order, label order, candidate order and calibration pool are required; substituting an unrelated feature extractor is not valid reproduction. The `.npz` bundle contains exactly these numeric arrays:

| Field | Shape / meaning |
|---|---|
| `X` | `(R,d)`, region features |
| `region_cluster` | `(R,)`, contiguous cluster index for each region |
| `unit_vec` | `(U,q)`, observed binary label vectors |
| `unit_region` | `(U,)`, region index for each unit |
| `cluster_group` | `(C,)`, resampling-group assignment |
| `cand_region` | `(K,)`, region for each candidate |
| `cand_a`, `cand_b` | `(K,q)`, binary constituent vectors |

The original analysis scripts in `reference/source/` and the plans specify source-side preparation and scoring. The repository does not distribute raw text, rater-level IDs or original feature caches. The portable preparation entry point is described in [Local feature bundles](FEATURE_BUNDLES.md); input reconstruction is verified, but complete encoder-to-prediction replay is not. The available numerical replay fully reproduces confirmatory statistical summaries without those inputs.

## Verified scope

All 40 model/support artifacts and all four OpenML source array hashes were checked. Model-based evaluation on Emotions, Scene and Yeast verified 2,160 threshold and outcome-array comparisons for the primary calibration block. The full enron replay exceeded the available execution budget; no complete model-based match is asserted for enron or the language tracks. The benchmark input verification and frozen-model replay use the local environment (Python 3.13.5, NumPy 2.3.5, pandas 2.2.3); the original recorded environments remain in the result archives. No retraining was performed. The original plan documents hardware-dependent differences in 28-label pairwise refits.
