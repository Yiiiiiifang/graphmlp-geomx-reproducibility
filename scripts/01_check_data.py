import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data_raw"

meta = pd.read_csv(RAW / "GSE209537_Initial.csv.gz")
q3 = pd.read_csv(RAW / "GSE209537_q3.csv.gz")
qc = pd.read_csv(RAW / "GSE209537_qc.csv.gz")

print("metadata shape:", meta.shape)
print("q3 shape:", q3.shape)
print("qc shape:", qc.shape)

print("\nMetadata columns:")
print(meta.columns.tolist())

print("\nQ3 first columns:")
print(q3.columns[:10].tolist())

print("\nScanLabel counts:")
print(meta["ScanLabel"].value_counts())