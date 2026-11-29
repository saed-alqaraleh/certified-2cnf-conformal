# Dataset access

Raw data, source identifiers, text and pretrained encoder weights are not distributed in this repository. Download data from their original providers under the applicable terms. The source files and array fingerprints are recorded in `reference/grouping_source_hashes.json` and `configs/frozen_config.json`.

| Dataset | Source | Frozen configuration |
|---|---|---|
| GoEmotions | [Google Research](https://github.com/google-research/google-research/tree/master/goemotions) | Official training/test TSVs and three full rater CSVs; SHA-256 in source record |
| Re-DocRED | [Re-DocRED](https://github.com/tonytan48/Re-DocRED/tree/ccfb54f5ddf5836027c87badda10f6dfc56efaac/data) | Pinned upstream commit and three source files; SHA-256 in source record |
| Emotions | [OpenML 40589](https://www.openml.org/d/40589) | Version 3 |
| Scene | [OpenML 40595](https://www.openml.org/d/40595) | Version 4 |
| Yeast | [OpenML 40597](https://www.openml.org/d/40597) | Version 4 |
| Enron | [OpenML 40590](https://www.openml.org/d/40590) | Version 2 |

For OpenML model replay, obtain the ARFF file for the listed dataset ID and version. `scripts/prepare_openml.py` accepts an uncompressed ARFF or a gzip-compressed ARFF and checks the hash of the decoded feature and label arrays before preparing any feature bundles. The array hash, not a filename or an unversioned download link, determines whether the data are the frozen input.

The [GoEmotions dataset card](https://huggingface.co/datasets/google-research-datasets/go_emotions) lists Apache-2.0, and the [Re-DocRED dataset card](https://huggingface.co/datasets/tonytan48/Re-DocRED) lists MIT. These notices do not supersede rights in underlying texts or establish clearance for every derived artifact. OpenML resources have dataset-specific terms; Yeast's provider record declares `Public`. Consult each dataset's provider record for its applicable terms. No third-party raw dataset is redistributed here. See [data usage and rights](../docs/DATA_USAGE.md).

For GoEmotions and Re-DocRED, `scripts/prepare_language.py` accepts the original files in a local directory and reconstructs the pinned splits and features. See [language preparation](../docs/FEATURE_BUNDLES.md).

## Dataset citations

- GoEmotions: Demszky et al., *GoEmotions: A Dataset of Fine-Grained Emotions*, ACL 2020 ([paper](https://aclanthology.org/2020.acl-main.372/)).
- Re-DocRED: Tan et al., *Revisiting DocRED—Addressing the False Negative Problem in Relation Extraction*, EMNLP 2022 ([paper](https://arxiv.org/abs/2205.12696)).
- Emotions, Scene, Yeast and Enron: cite the original datasets through their exact OpenML records above.
