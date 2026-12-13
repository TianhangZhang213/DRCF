# Dataset layout and path configuration

Raw datasets are not redistributed in this repository. Download them from their official providers and check their terms of use.

## PU

Default root: `PU1504_0910/`

Expected folders:

```text
PU1504_0910/
├── N15_F04/
│   └── *.mat
└── N09_F10/
    └── *.mat
```

Override the root with `PU_MAT_DIR`. The preprocessing script recursively searches for the two named condition folders.

## CWRU

Default folders, relative to the repository root:

```text
3HP/
└── *.mat
0HP/
└── *.mat
```

Override independently using `CWRU_MAT_DIR_3HP` and `CWRU_MAT_DIR_0HP`.

The preprocessing code expects the file-variable mappings specified in its `CLASS_CONFIG`; if a preferred MATLAB variable is absent, it accepts a unique DE-time candidate and reports the fallback.

## HUST

Default layout:

```text
data/
└── HUST/
    └── 20Hz-L3T30Hz-L2/
        └── [original HUST TXT files]
```

Override the root with `HUST_DATA_ROOT` and the task-folder name with `HUST_SOURCE_FOLDER`.

The HUST preprocessing script validates timestamp blocks and sampling intervals. Do not rename, concatenate, or edit the raw TXT files unless the corresponding file parsing/configuration is updated consistently.

## Output directories

Each preprocessing script writes its generated features, manifests, metadata, and locally separated target-test labels to its output directory. The corresponding training script reads those artifacts. Keep preprocessing and training output paths consistent; changing the output directory between stages will make the training script unable to locate the generated artifacts.

Environment variables for output paths:

- PU: `PU_OUTPUT_DIR`
- CWRU: `CWRU_OUTPUT_DIR`
- HUST: `HUST_OUTPUT_DIR`

For CWRU, the training artifact and result paths can additionally be overridden with `CWRU_DATA_PATH` and `CWRU_RESULTS_DIR`.
