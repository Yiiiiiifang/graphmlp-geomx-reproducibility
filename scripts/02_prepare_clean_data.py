import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"
OUT = ROOT / "data_processed"

OUT.mkdir(exist_ok=True)

# 1. Read files
meta = pd.read_csv(RAW / "GSE209537_Initial.csv.gz")
expr = pd.read_csv(RAW / "GSE209537_qc.csv.gz")  # use QC-normalized expression

print("Raw metadata shape:", meta.shape)
print("Raw expression shape:", expr.shape)

# 2. Standardize key columns
keys = ["ScanLabel", "ROILabel", "SegmentLabel"]

def clean_segment_label(x):
    """
    Make 'Segment 1' and 'Segment.1' consistent.
    """
    s = str(x).strip()
    s = s.replace(".", " ")
    s = " ".join(s.split())
    return s

for df in [meta, expr]:
    df["ScanLabel"] = df["ScanLabel"].astype(str).str.strip()
    df["ROILabel"] = df["ROILabel"].astype(str).str.strip()
    df["SegmentLabel"] = df["SegmentLabel"].apply(clean_segment_label)

# 3. Create disease group labels
def parse_group(scan_label: str) -> str:
    s = str(scan_label).lower()
    if "covid" in s:
        return "COVID"
    if "h1n1" in s:
        return "H1N1"
    if "normal" in s:
        return "Normal"
    return "Unknown"

meta["disease_group"] = meta["ScanLabel"].apply(parse_group)

# 4. Create AOI_ID after cleaning labels
meta["AOI_ID"] = (
    meta["ScanLabel"].astype(str)
    + "__" + meta["ROILabel"].astype(str)
    + "__" + meta["SegmentLabel"].astype(str)
)

expr["AOI_ID"] = (
    expr["ScanLabel"].astype(str)
    + "__" + expr["ROILabel"].astype(str)
    + "__" + expr["SegmentLabel"].astype(str)
)

# 5. Identify gene columns
non_gene_cols = keys + ["AOI_ID"]
gene_cols = [c for c in expr.columns if c not in non_gene_cols]

expr[gene_cols] = expr[gene_cols].apply(pd.to_numeric, errors="coerce")
gene_cols = [g for g in gene_cols if not expr[g].isna().all()]
expr[gene_cols] = expr[gene_cols].fillna(0)

# 6. Keep clean metadata columns
meta_keep = [
    "AOI_ID",
    "SlideName",
    "ScanLabel",
    "ROILabel",
    "SegmentLabel",
    "SegmentDisplayName",
    "disease_group",
    "AOISurfaceArea",
    "AOINucleiCount",
    "ROICoordinateX",
    "ROICoordinateY",
    "RawReads",
    "AlignedReads",
    "DeduplicatedReads",
    "SequencingSaturation",
    "UMIQ30",
    "RTSQ30",
    "ROIID",
    "SegmentID",
]

meta_keep = [c for c in meta_keep if c in meta.columns]

metadata_clean = meta[meta_keep].copy()
expression_clean = expr[["AOI_ID"] + gene_cols].copy()

# 7. Check overlap before merge
meta_ids = set(metadata_clean["AOI_ID"])
expr_ids = set(expression_clean["AOI_ID"])
overlap = meta_ids & expr_ids

print("\nAOI_ID overlap:", len(overlap))
print("Metadata IDs:", len(meta_ids))
print("Expression IDs:", len(expr_ids))

if len(overlap) == 0:
    print("\nExample metadata AOI_ID:")
    print(metadata_clean["AOI_ID"].head().tolist())
    print("\nExample expression AOI_ID:")
    print(expression_clean["AOI_ID"].head().tolist())
    raise ValueError("No AOI_ID overlap. Please check key formatting.")

# 8. Merge full clean data
full = metadata_clean.merge(expression_clean, on="AOI_ID", how="inner")

# 9. Save outputs
metadata_clean.to_csv(OUT / "metadata_clean.csv", index=False)
expression_clean.to_csv(OUT / "expression_clean.csv", index=False)
full.to_csv(OUT / "full_clean_data.csv", index=False)

# 10. Print summary
print("\nClean metadata shape:", metadata_clean.shape)
print("Clean expression shape:", expression_clean.shape)
print("Full clean data shape:", full.shape)

print("\nDisease group counts:")
print(metadata_clean["disease_group"].value_counts())

print("\nFull data disease group counts:")
print(full["disease_group"].value_counts())

print("\nNumber of genes:", len(gene_cols))

print("\nFirst 10 genes:")
print(gene_cols[:10])

print("\nSaved files:")
print(OUT / "metadata_clean.csv")
print(OUT / "expression_clean.csv")
print(OUT / "full_clean_data.csv")