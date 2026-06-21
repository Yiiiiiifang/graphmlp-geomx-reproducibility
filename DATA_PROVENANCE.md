# Data provenance and analytical boundaries

## Source

All data originate from public GEO accession **GSE209537**. The repository
contains the three compressed CSV inputs required by the supplied preprocessing
scripts:

- `GSE209537_Initial.csv.gz`: AOI metadata
- `GSE209537_qc.csv.gz`: QC-normalized expression used for modeling
- `GSE209537_q3.csv.gz`: additional expression table inspected during QC

No synthetic data and no GSE202322 data are used.

## Unit of analysis

The unit is a GeoMx area of interest (AOI). An AOI is a spatially selected
tissue region with an aggregate expression profile. It is not a single cell,
Visium spot, patient, or independent clinical cohort.

## Labels

The three-class target is derived from the disease-group annotation associated
with each AOI: COVID-19, H1N1, or normal lung.

## Prohibited predictors

The final modeling script explicitly excludes:

- disease-group labels and aliases
- `SlideName` and `ScanLabel`
- `AOI_ID`, ROI, segment, sample, and patient identifiers
- infection-probability variables
- coordinate columns named `x`, `y`, `X`, or `Y`

Only numeric expression features that remain after exclusion enter fold-local
log transformation, scaling, and PCA.

## Known limitation

Disease group is aligned with `ScanLabel`, preventing an identifiable
leave-one-scan-out evaluation that retains all classes. Reported metrics are
therefore restricted to within-dataset AOI discrimination.

