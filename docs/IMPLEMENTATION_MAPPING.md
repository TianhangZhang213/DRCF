# Manuscript-to-code implementation mapping

The six dataset-specific scripts are self-contained implementations rather than a package split into one Python module per conceptual component. The following map identifies where the manuscript concepts are implemented.

| Manuscript component | Implementation location |
|---|---|
| Multi-scale phase-space tensor (PST) construction | Each dataset's preprocessing script: `phase_space_reconstruction` / corresponding multi-scale feature construction |
| Multi-scale recurrence plots (RP) | Each dataset's preprocessing script: recurrence-plot construction, binary thresholding, resizing, and original-resolution packed RP storage |
| Multi-scale dynamic-recurrence synergistic encoder (MDRSE) | Training script's PST stream and RP stream classes, assembled in the main network class |
| Periodic positional encoding | Training script's `MultiScalePeriodicPE` (or dataset-specific equivalent) |
| Recurrence topology encoder | Training script's RP stream |
| DER_line | Training script's `der_line_per_scale` and packed-RP DER calculation/cache functions |
| Theiler masking | DER implementation, with `THEILER_W = 8` |
| Minimum diagonal-line length | DER implementation, with `MIN_DER_LINE = 3` |
| Structure-guided recurrence modulation fusion (SGRMF) | Training script's `PhysicsInformedGate` and its use of DER plus the dynamic/recurrence feature-norm ratio |
| Compact discriminative optimization (DICO) | Training loop's weighted source classification loss, source-only supervised contrastive loss, and domain-adversarial loss |
| DANN / gradient reversal | Training script's gradient-reversal layer, domain discriminator, and ramped domain coefficient |
| SupCon | Training script's `SupConLoss` and source-domain-only invocation |
| Source-only checkpoint selection | Training loop's source validation evaluation and checkpoint-selection logic |
| Frozen target test | Explicit `--evaluate-frozen` path, which is run only after training/checkpoint freezing |

## Historical internal identifiers

Some identifiers retain names from the development implementation, including `MACFNet_DANN_SupCon_3Scales`, `PSTStream_MACF_3Scales`, `RPStream_MACF_3Scales`, and `PhysicsInformedGate`. The method's manuscript terminology is MDRSE, SGRMF, and DICO. The names are documented here rather than silently renamed during packaging, so that the published source remains traceable to the tested scripts.

This mapping is a navigation aid. For equations, definitions, and exact mathematical claims, the manuscript remains authoritative; the code is the executable implementation.
