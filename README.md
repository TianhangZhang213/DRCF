# DRCF: Structure-Guided Dynamic–Recurrence Compact Fusion

This repository provides the **method implementation** of DRCF for three representative cross-condition transfer tasks on the PU, CWRU, and HUST datasets.

The repository is intended to let researchers prepare the datasets locally, construct the DRCF inputs, train the model, select checkpoints using source-domain validation data, and evaluate the held-out target test set.

> **Scope.** The released scripts cover the three representative tasks listed below. They do not constitute a one-command reproduction package for all 26 transfer tasks, all baseline methods, or every ablation/noise experiment reported in the manuscript.

## 1. Repository contents

```text
DRCF/
├── PU/
│   ├── PU_N15F04_to_N09F10_preprocessing.py
│   └── PU_N15F04_to_N09F10_training.py
├── CWRU/
│   ├── CWRU_3HP_to_0HP_preprocessing.py
│   └── CWRU_3HP_to_0HP_training.py
├── HUST/
│   ├── HUST_30L2_to_20L3_preprocessing.py
│   └── HUST_30L2_to_20L3_training.py
├── configs/
│   └── MANUSCRIPT_CONFIGURATIONS.md
├── docs/
│   ├── DATA_LAYOUT.md
│   ├── IMPLEMENTATION_MAPPING.md
│   ├── EXPERIMENTAL_PROTOCOL.md
│   ├── VALIDATION_REPORT.md
│   └── SOURCE_PROVENANCE.md
├── .gitignore
├── CITATION.cff.template
├── LICENSE_SELECTION_REQUIRED.txt
├── README.md
├── requirements.txt
└── SHA256SUMS.txt
```

The preprocessing and training scripts are kept as dataset-specific, self-contained entry points. Their main hyperparameters are defined in the scripts; the `configs/` document is a reference summary and is not a separate runtime configuration loader.

## 2. Manuscript-aligned representative tasks

| Dataset | Source → target | Sampling rate | Window / stride | Embedding dimensions | Delays | RP percentages | Original RP size | CNN RP size |
|---|---|---:|---:|---|---|---|---:|---:|
| PU | N15_F04 → N09_F10 | 64 kHz | 2048 / 1024 | [3, 5, 7] | [15, 20, 32] | [15, 25, 35]% | 512 | 64 × 64 |
| CWRU | 3HP → 0HP | 12 kHz | 1024 / 512 | [3, 5, 7] | [2, 3, 4] | [15, 25, 35]% | 512 | 64 × 64 |
| HUST | 30Hz-L2 → 20Hz-L3 | 25.6 kHz | 1024 / 512 | [3, 5, 7] | [3, 11, 20] | [15, 25, 35]% | 256 | 64 × 64 |

For HUST, the source-domain rotational frequency (30 Hz) is used for the initial periodic components. The factors are [0.8, 1.2, 1.0]. The common PST temporal length is 904.

The DER descriptor is computed from the original-resolution binary recurrence matrices, before the 64 × 64 CNN resizing. The implementation uses a Theiler window of W = 8 and a minimum diagonal-line length of 3. See `docs/EXPERIMENTAL_PROTOCOL.md`.

## 3. Environment

- Python 3.10 is recommended.
- Install the scientific Python dependencies:

```bash
pip install -r requirements.txt
```

- Install PyTorch separately using the official PyTorch installation selector for the local CPU/CUDA environment. The correct PyTorch wheel depends on the operating system, Python version, and CUDA runtime.
- Verify the installation:

```bash
python -c "import numpy, pandas, scipy, sklearn, torch, pyts, skimage; print('imports OK')"
```

## 4. Obtain and arrange the datasets

The raw datasets are **not included** in this repository. Obtain them from their respective official dataset providers and ensure that their use and redistribution conditions are followed.

Expected directory layouts and environment-variable overrides are documented in `docs/DATA_LAYOUT.md`.

## 5. Run the representative tasks

Run commands from the repository root. Preprocessing must finish successfully before training.

### PU: N15_F04 → N09_F10

Default input root: `PU1504_0910/`, containing `N15_F04/` and `N09_F10/`.

```bash
python PU/PU_N15F04_to_N09F10_preprocessing.py
python PU/PU_N15F04_to_N09F10_training.py
python PU/PU_N15F04_to_N09F10_training.py --evaluate-frozen
```

Optional environment variables:

- `PU_MAT_DIR`: root containing `N15_F04/` and `N09_F10/`.
- `PU_OUTPUT_DIR`: preprocessing/training artifact directory.

### CWRU: 3HP → 0HP

Default input directories: `3HP/` and `0HP/`.

```bash
python CWRU/CWRU_3HP_to_0HP_preprocessing.py
python CWRU/CWRU_3HP_to_0HP_training.py
python CWRU/CWRU_3HP_to_0HP_training.py --evaluate-frozen
```

Optional environment variables:

- `CWRU_MAT_DIR_3HP`: 3HP source MAT directory.
- `CWRU_MAT_DIR_0HP`: 0HP target MAT directory.
- `CWRU_OUTPUT_DIR`: preprocessing artifact directory.
- `CWRU_DATA_PATH`: training artifact path override.
- `CWRU_RESULTS_DIR`: model/result output directory.

### HUST: 30Hz-L2 → 20Hz-L3

Default input root: `data/HUST/20Hz-L3T30Hz-L2/`.

```bash
python HUST/HUST_30L2_to_20L3_preprocessing.py
python HUST/HUST_30L2_to_20L3_training.py
python HUST/HUST_30L2_to_20L3_training.py --evaluate-frozen
```

Optional environment variables:

- `HUST_DATA_ROOT`: directory containing the HUST task folder.
- `HUST_SOURCE_FOLDER`: task folder name (default `20Hz-L3T30Hz-L2`).
- `HUST_OUTPUT_DIR`: preprocessing/training artifact directory.

### Important execution protocol

1. Download and arrange the raw dataset locally.
2. Run the matching preprocessing script.
3. Confirm that preprocessing completed and its manifests/metadata were written.
4. Run training. The scripts use the source-domain validation subset for checkpoint selection.
5. Do not run frozen target-test evaluation until training/checkpoint freezing is complete.
6. Run `--evaluate-frozen` to evaluate the held-out target test subset.

The scripts refuse certain stale or incompatible preprocessing artifacts. Use a fresh output directory when changing task settings or data versions. Back up any previous output before rerunning.

## 6. Data partitioning and label access

- **PU:** recordings are assigned to source Train/Validation and target Adapt/Test before windowing.
- **CWRU:** each class/condition MAT recording is divided into non-overlapping temporal blocks before windowing.
- **HUST:** the supplied TXT recordings are partitioned according to the timestamp-block/file protocol implemented in the preprocessing script.

For CWRU and HUST, disjoint temporal blocks prevent raw-sample overlap, but do not establish independent recording-level splits when multiple subsets originate from the same original recording. This distinction is also stated in the manuscript.

Target Adapt labels are not used for model training, tuning, or checkpoint selection. Target Test data and labels are reserved for final evaluation. The scripts store locally generated preprocessing artifacts and test labels under the configured output directory; none of these artifacts are bundled here.

## 7. What is and is not included

Included:

- preprocessing and segmentation implementations;
- multi-scale phase-space and recurrence-plot construction;
- original-resolution binary RP storage used for DER calculation;
- DRCF model/training implementations;
- source-validation checkpoint selection;
- frozen target-test evaluation entry points;
- dataset-specific manuscript parameter settings.

Not included:

- raw PU, CWRU, or HUST dataset files;
- generated feature caches or split manifests;
- target-test labels or any processed dataset;
- trained checkpoints, logs, or experiment-result tables;
- personal AutoDL paths or private environment files.

All data-derived artifacts are generated locally when the user runs preprocessing/training.

## 8. Implementation naming note

Some internal Python class/function identifiers retain historical names from the development code (for example, `MACFNet_DANN_SupCon_3Scales` and `PhysicsInformedGate`). The paper-to-code correspondence is documented in `docs/IMPLEMENTATION_MAPPING.md`. These identifiers do not indicate a separate model version; consult the mapping and the actual forward/loss implementation when tracing the manuscript components.

## 9. Validation status and limitations

The release scripts have been checked for Python syntax and key manuscript configuration values. This packaging environment did not contain the original datasets or the user's training GPU environment, so a clean, end-to-end run on all three original datasets has **not** been certified here.

The code is intended to implement the described method and protocol. Exact numerical results can vary with hardware, library versions, data organization, and random initialization. No fixed accuracy is hard-coded.

## 10. Citation and license

Please cite the associated DRCF manuscript when using this implementation. Complete `CITATION.cff.template` with the final author list and publication metadata before release.

**A license has not been assigned in this package.** Before publishing the repository as reusable open-source software, select a license only after confirming that you have the right to license all included code and dependencies. See `LICENSE_SELECTION_REQUIRED.txt`.
