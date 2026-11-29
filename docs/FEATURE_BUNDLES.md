# Local feature bundles

`replay_models.py` consumes a NumPy `.npz` for each calibration and evaluation block. All arrays must be numeric and readable with `allow_pickle=False`. Features and labels remain local.

| Field | Shape / meaning |
|---|---|
| `X` | `(regions, feature_dim)` float64; one feature vector per region |
| `region_cluster` | `(regions,)` integer; zero-based cluster index |
| `unit_vec` | `(units, q)` binary observed vectors |
| `unit_region` | `(units,)` integer; region index for each observation |
| `cluster_group` | `(clusters,)` integer; resampling group for each cluster |
| `cand_region` | `(candidates,)` integer; region evaluated for each candidate union |
| `cand_a`, `cand_b` | `(candidates, q)` binary constituent vectors |

Rows must follow the original frozen ordering. Calibration on `cal+assess` uses the concatenated calibration and assessment pools with the original cluster/group handling. GoEmotions uses one region per comment and one unit per retained rater vector. Re-DocRED uses one region and unit per eligible entity pair; a document is a cluster. Benchmark observations are singleton clusters. The original procedures are described in the frozen protocols.

The benchmark adapter reconstructs bundles from the source ARFF. A language feature bundle is not accepted as a reproduction of the original inputs merely because its dimensions are correct: the model replay must also match the stored thresholds and numerical outputs. Feature bundles, raw texts and source-ID manifests are not included in the repository.

## Language input preparation

Download the pinned raw files described in [dataset access](../data/README.md) into a local directory. Use an encoder environment compatible with the recorded original versions (`reference/test_results.json`, `environment`); the original PyTorch build is 2.14.1+cu130. Install the language dependencies and the appropriate PyTorch build for the machine. The encoder revision is pinned in `configs/language_features.json`.

```sh
python scripts/prepare_language.py goemotions local_data/raw local_data/language --verify-inputs
python scripts/prepare_language.py redocred local_data/raw local_data/language --verify-inputs
python -m pip install -r requirements-language.txt
python scripts/prepare_language.py goemotions local_data/raw local_data/language
python scripts/prepare_language.py redocred local_data/raw local_data/language
python scripts/replay_models.py --track GoE_q6 --models models --calibration local_data/language/GoE_q6/cal+assess.npz --test local_data/language/GoE_q6/test.npz --workers 2
```

The input-only checks reproduce the GoEmotions split and label files and Re-DocRED split file exactly. Re-DocRED test eligibility and label vocabulary are also verified. The full encoder-to-prediction commands require local encoder weights and have not been validated end to end in the replay environment. Compare all thresholds and outputs to the frozen checkpoints; encoding on different devices can change floating-point values. Generated workspaces and bundles contain source-derived information and must remain local.
