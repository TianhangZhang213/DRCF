# Experimental protocol implemented by the release scripts

## Input construction

Each dataset script constructs the three-scale PST and RP inputs using the task-specific sampling rate, segment length, stride, embedding dimensions, and delays listed in `configs/MANUSCRIPT_CONFIGURATIONS.md`.

The recurrence percentages are 15%, 25%, and 35%. Original-resolution binary recurrence matrices are retained in packed form for DER calculation. Resized 64 × 64 RP tensors are used by the recurrence CNN stream.

## DER_line

DER is computed from original-resolution binary recurrence matrices before resizing. The implementation applies:

- Theiler window: W = 8;
- minimum diagonal-line length: 3;
- upper-triangular valid region, taking recurrence-matrix symmetry into account;
- squared diagonal-line-length weighting;
- equal averaging of the scale-level descriptors.

The exact normalization and implementation are in each training script's `der_line_per_scale` function. Do not substitute DER calculated from the resized 64 × 64 images.

## Training objective

The training scripts combine:

- class-weighted, label-smoothed source classification loss;
- domain-adversarial loss through a gradient reversal layer;
- supervised contrastive loss on labeled source samples.

The target adaptation batch is unlabeled. The domain-adversarial coefficient is zero during the initial warm-up and is ramped according to the values in the training script. SupCon is applied to source samples only.

## Model selection and target testing

Checkpoint selection is based on source-domain validation performance. Target Adapt labels are not used for training, tuning, or checkpoint selection. The target test set is held out for final evaluation and is loaded only through the explicit frozen-evaluation path.

TTA and post-training RPM correction are disabled in these representative scripts.

## Split-unit caveat

The split unit differs by dataset:

- PU: source and target recordings are assigned to subsets before windowing.
- CWRU: non-overlapping temporal blocks are assigned to subsets within the original MAT recordings.
- HUST: the preprocessing script uses its timestamp-block/file partition protocol.

Non-overlapping temporal blocks prevent raw-sample overlap but should not be described as independent recording-level splits when subsets originate from the same original recording.
