import pandas as pd
import numpy as np
from pathlib import Path

import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_processed"
FIG = ROOT / "figures"
RESULTS = ROOT / "results"

FIG.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# =========================
# 1. Read clean data
# =========================
metadata = pd.read_csv(DATA / "metadata_clean.csv")
expression = pd.read_csv(DATA / "expression_clean.csv")

print("Metadata shape:", metadata.shape)
print("Expression shape:", expression.shape)

gene_cols = [c for c in expression.columns if c != "AOI_ID"]

# Merge for convenience
df = metadata.merge(expression, on="AOI_ID", how="inner")
print("Merged shape:", df.shape)

# =========================
# 2. Group summary
# =========================
group_counts = metadata["disease_group"].value_counts().reset_index()
group_counts.columns = ["disease_group", "n_AOI"]
group_counts.to_csv(RESULTS / "group_counts.csv", index=False)

print("\nGroup counts:")
print(group_counts)

plt.figure(figsize=(6, 4))
plt.bar(group_counts["disease_group"], group_counts["n_AOI"])
plt.xlabel("Disease group")
plt.ylabel("Number of AOIs")
plt.title("AOI count by disease group")
plt.tight_layout()
plt.savefig(FIG / "group_counts.png", dpi=300)
plt.close()

# =========================
# 3. QC boxplots
# =========================
qc_vars = [
    "AOISurfaceArea",
    "AOINucleiCount",
    "RawReads",
    "AlignedReads",
    "DeduplicatedReads",
    "SequencingSaturation",
    "UMIQ30",
    "RTSQ30",
]

qc_vars = [v for v in qc_vars if v in metadata.columns]

qc_summary = metadata.groupby("disease_group")[qc_vars].describe()
qc_summary.to_csv(RESULTS / "qc_summary_by_group.csv")

for var in qc_vars:
    plt.figure(figsize=(6, 4))
    groups = []
    labels = []

    for group_name, sub in metadata.groupby("disease_group"):
        values = pd.to_numeric(sub[var], errors="coerce").dropna()
        if len(values) > 0:
            groups.append(values)
            labels.append(group_name)

    if len(groups) > 0:
        plt.boxplot(groups, labels=labels)
        plt.xlabel("Disease group")
        plt.ylabel(var)
        plt.title(f"{var} by disease group")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.savefig(FIG / f"qc_{var}.png", dpi=300)

    plt.close()

# =========================
# 4. Expression preprocessing
# =========================
X = expression[gene_cols].copy()
X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

# Remove zero-variance genes
gene_var = X.var(axis=0)
keep_genes = gene_var[gene_var > 0].index.tolist()
X = X[keep_genes]

print("\nGenes before filtering:", len(gene_cols))
print("Genes after variance filtering:", X.shape[1])

# log transform
X_log = np.log2(X + 1)

# z-score standardization
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_log)

# Save processed matrix
processed_expr = pd.DataFrame(X_scaled, columns=keep_genes)
processed_expr.insert(0, "AOI_ID", expression["AOI_ID"].values)
processed_expr.to_csv(DATA / "expression_scaled_for_ml.csv", index=False)

# =========================
# 5. PCA
# =========================
pca = PCA(n_components=2, random_state=42)
pca_coords = pca.fit_transform(X_scaled)

pca_df = metadata[["AOI_ID", "disease_group"]].copy()
pca_df["PC1"] = pca_coords[:, 0]
pca_df["PC2"] = pca_coords[:, 1]
pca_df.to_csv(RESULTS / "pca_coordinates.csv", index=False)

print("\nPCA explained variance ratio:")
print(pca.explained_variance_ratio_)

plt.figure(figsize=(6, 5))
for group_name, sub in pca_df.groupby("disease_group"):
    plt.scatter(sub["PC1"], sub["PC2"], label=group_name, s=45, alpha=0.85)

plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)")
plt.title("PCA of GSE209537 AOI expression")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "pca_by_group.png", dpi=300)
plt.close()

# =========================
# 6. UMAP
# =========================
if HAS_UMAP:
    reducer = umap.UMAP(
        n_neighbors=10,
        min_dist=0.3,
        metric="euclidean",
        random_state=42
    )
    umap_coords = reducer.fit_transform(X_scaled)

    umap_df = metadata[["AOI_ID", "disease_group"]].copy()
    umap_df["UMAP1"] = umap_coords[:, 0]
    umap_df["UMAP2"] = umap_coords[:, 1]
    umap_df.to_csv(RESULTS / "umap_coordinates.csv", index=False)

    plt.figure(figsize=(6, 5))
    for group_name, sub in umap_df.groupby("disease_group"):
        plt.scatter(sub["UMAP1"], sub["UMAP2"], label=group_name, s=45, alpha=0.85)

    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    plt.title("UMAP of GSE209537 AOI expression")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "umap_by_group.png", dpi=300)
    plt.close()

    print("\nUMAP finished.")
else:
    print("\nUMAP package not installed. Run: pip install umap-learn")

# =========================
# 7. Top variable gene heatmap
# =========================
top_n = 40
top_genes = X.var(axis=0).sort_values(ascending=False).head(top_n).index.tolist()

heatmap_data = X_log[top_genes].copy()
heatmap_data.index = metadata["AOI_ID"]

# z-score by gene
heatmap_scaled = (heatmap_data - heatmap_data.mean(axis=0)) / heatmap_data.std(axis=0)
heatmap_scaled = heatmap_scaled.fillna(0)

# Sort AOIs by disease group
order = metadata.sort_values("disease_group")["AOI_ID"].tolist()
heatmap_scaled = heatmap_scaled.loc[order]

plt.figure(figsize=(12, 8))
plt.imshow(heatmap_scaled.values, aspect="auto")
plt.colorbar(label="Z-score")
plt.xticks(range(len(top_genes)), top_genes, rotation=90, fontsize=7)
plt.yticks([])
plt.title("Top variable genes across AOIs")
plt.tight_layout()
plt.savefig(FIG / "top_variable_gene_heatmap.png", dpi=300)
plt.close()

# Save top variable genes
pd.DataFrame({"gene": top_genes}).to_csv(RESULTS / "top_variable_genes.csv", index=False)

print("\nSaved outputs:")
print(FIG / "group_counts.png")
print(FIG / "pca_by_group.png")
print(FIG / "umap_by_group.png")
print(FIG / "top_variable_gene_heatmap.png")
print(DATA / "expression_scaled_for_ml.csv")