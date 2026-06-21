# Reviewer reproducibility checklist

- [x] One dataset is identified consistently: GSE209537 human lung GeoMx DSP.
- [x] Raw input tables and preprocessing scripts are included.
- [x] AOIs are described as tissue regions, not cells or Visium spots.
- [x] Infection probability and label-associated metadata are excluded.
- [x] GraphMLP uses the graph explicitly through `A @ X` aggregation.
- [x] Fixed final hyperparameters and random seed are machine-readable.
- [x] Outer-test and training metrics are separated.
- [x] Five matched ablations use identical outer folds.
- [x] Complete predictions, histories, metrics, and confusion counts are included.
- [x] Figure-generation scripts and rendered manuscript figures are included.
- [x] Partial/resume artifacts are excluded from version control.
- [x] Environment files and one-command examples are provided.
- [x] Fast automated integrity tests are included.

