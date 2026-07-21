# Evaluation protocol

The repository treats the lesion—not the image—as the independent sampling
unit. HAM10000 contains multiple photographs of some lesions, so image-level
random splitting can place near-duplicate biological subjects in both training
and evaluation data.

## Required protocol

1. Freeze the metadata file and record its digest.
2. Split on `lesion_id`, stratified approximately by `dx`.
3. Choose transformations, class weighting and thresholds on training and
   validation data only.
4. Evaluate once on the untouched grouped test split and, where possible, on
   an external cohort.
5. Report macro F1, balanced accuracy, per-class sensitivity, a confusion
   matrix, calibration and confidence intervals—not accuracy alone.
6. Compare two models on the same examples. McNemar's test requires their
   paired correctness vectors; aggregate confusion matrices are insufficient.
7. Document exclusions and subgroup performance before making any clinical
   interpretation.

The supplied `ham10000-split` command creates the grouped manifest. It does not
download images, infer diagnoses or claim clinical validity.

