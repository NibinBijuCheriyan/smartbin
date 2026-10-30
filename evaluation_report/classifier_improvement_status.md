# Classifier improvement status

## Completed in order

1. **Canonical class contract** — six routable classes plus the non-routable
   `unknown` abstention are defined in `smartbin/taxonomy.py` and documented in
   `docs/classifier_class_contract.md`.
2. **Deployment-style test construction** — 1,563 crops were generated from
   `full_test_dataset_annotations` with 8% box padding and source provenance.
3. **Corrected evaluation** — zero-support classes are excluded from macro
   averages, legacy outputs are mapped explicitly, and routing coverage,
   routing precision, calibration error, per-class metrics, and latency are
   reported.
4. **Dataset audit and readiness gate** — corrupt images, exact duplicates,
   cross-label near-duplicates, imbalance, and missing classes are reported.
5. **Retraining pipeline prepared** — a seven-output EfficientNet-B0 transfer-
   learning script is ready but refuses incomplete datasets by default.

## Honest deployed-model baseline

Measured on 1,563 crops from the held-out annotated images:

| Metric | FP32 model |
|---|---:|
| Accuracy | 43.70% |
| Macro F1 over represented classes | 21.33% |
| Routing precision | 50.07% |
| Routing coverage | 87.27% |
| Expected calibration error | 39.41% |
| Mean CPU latency | 31.11 ms |
| P95 CPU latency | 46.94 ms |

The old 93% clean-image result must not be used as a deployment claim.

## Data currently available

| Split | plastic | paper | metal | glass | organic | other | unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 337 | 697 | 287 | 350 | 0 | 95 | 0 |
| Validation | 96 | 199 | 82 | 100 | 0 | 27 | 0 |
| Final test | 393 | 837 | 220 | 1 | 0 | 49 | 63 |

The readiness gate therefore blocks training. The minimum collection shortfall
is recorded in `data/classifier_dataset/readiness_report.json`. Most urgently,
the project needs human-labeled deployment crops for `organic_waste`, `other`,
`unknown`, and test-set `glass`.

## Not yet valid to perform

- Retraining or model architecture comparison
- Confidence or class-specific threshold selection
- INT8 calibration or quantization-aware training
- Final end-to-end acceptance testing

These steps depend on a representative validation set. Tuning them on the final
test set would leak test information and make the resulting score unreliable.
