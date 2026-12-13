# Manuscript configurations (reference only)

These values summarize the three representative task scripts. The scripts themselves are the executable source of truth; this file is not loaded by the training programs.

| Setting | PU | CWRU | HUST |
|---|---|---|---|
| Transfer task | N15_F04 → N09_F10 | 3HP → 0HP | 30Hz-L2 → 20Hz-L3 |
| Sampling frequency | 64,000 Hz | 12,000 Hz | 25,600 Hz |
| Window length | 2,048 | 1,024 | 1,024 |
| Stride | 1,024 | 512 | 512 |
| Embedding dimensions | 3, 5, 7 | 3, 5, 7 | 3, 5, 7 |
| Delays | 15, 20, 32 | 2, 3, 4 | 3, 11, 20 |
| RP recurrence percentages | 15%, 25%, 35% | 15%, 25%, 35% | 15%, 25%, 35% |
| Original RP size for DER | 512 × 512 | 512 × 512 | 256 × 256 |
| CNN RP size | 64 × 64 | 64 × 64 | 64 × 64 |
| Common PST temporal length | 1,856 | 1,000 | 904 |
| Seeds | 1, 7, 24, 124, 999 | 1, 7, 24, 124, 999 | 1, 7, 24, 124, 999 |

Shared training settings in the released scripts include batch size 32, maximum 150 epochs, AdamW, initial learning rate 1e-3, weight decay 1e-4, early-stopping patience 30, supervised contrastive temperature 0.2 and weight 0.1, DANN warm-up/ramp schedule, and source-validation-only checkpoint selection. Refer to each training script for dataset-specific details and any deviations.

DER settings: Theiler window W = 8, minimum diagonal-line length = 3. DER is computed from original-resolution binary recurrence matrices, not resized 64 × 64 CNN inputs.

HUST initial periodic components use source-domain rotational frequency 30 Hz, sampling frequency 25.6 kHz, and factors [0.8, 1.2, 1.0], giving initial periods of approximately [682.67, 1024.00, 853.33] samples.
