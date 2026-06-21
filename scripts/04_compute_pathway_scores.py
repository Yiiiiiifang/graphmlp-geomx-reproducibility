import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_processed"
RESULTS = ROOT / "results"
FIG = ROOT / "figures"

RESULTS.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# =========================
# 1. Read data
# =========================
metadata = pd.read_csv(DATA / "metadata_clean.csv")
expression = pd.read_csv(DATA / "expression_clean.csv")

gene_cols = [c for c in expression.columns if c != "AOI_ID"]

X = expression[gene_cols].copy()
X = X.apply(pd.to_numeric, errors="coerce").fillna(0)

# log2 transform
X_log = np.log2(X + 1)

# z-score by gene
scaler = StandardScaler()
X_scaled = pd.DataFrame(
    scaler.fit_transform(X_log),
    columns=gene_cols,
    index=expression["AOI_ID"]
)

metadata = metadata.set_index("AOI_ID").loc[X_scaled.index].reset_index()

# =========================
# 2. Define pathway gene sets
# =========================
pathway_gene_sets = {
    "Type_I_interferon_response": [
        "IFI27", "IFI6", "IFI44", "IFI44L", "IFIT1", "IFIT2", "IFIT3",
        "ISG15", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "OASL",
        "STAT1", "STAT2", "IRF7", "DDX58", "IFIH1"
    ],
    "Inflammation": [
        "IL1B", "IL6", "TNF", "NFKB1", "RELA", "NLRP3", "PTGS2",
        "CXCL8", "CXCL10", "CCL2", "CCL3", "CCL4"
    ],
    "Chemokine_signaling": [
        "CXCL8", "CXCL9", "CXCL10", "CXCL11",
        "CCL2", "CCL3", "CCL4", "CCL5",
        "CCR1", "CCR2", "CXCR3"
    ],
    "Coagulation": [
        "F3", "SERPINE1", "VWF", "THBD", "PROS1", "PROC",
        "FGA", "FGB", "FGG", "PLAT", "PLAU"
    ],
    "Angiogenesis": [
        "VEGFA", "KDR", "FLT1", "ANGPT1", "ANGPT2",
        "PECAM1", "CDH5", "VWF", "NOS3"
    ],
    "Epithelial_injury": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT5", "KRT17",
        "MUC1", "SFTPA1", "SFTPA2", "SFTPB", "SFTPC", "SCGB1A1"
    ],
    "Macrophage_activation": [
        "CD68", "CD14", "FCGR3A", "LST1", "MARCO", "MSR1",
        "ITGAM", "CSF1R", "C1QA", "C1QB", "C1QC"
    ],
    "Antiviral_response": [
        "DDX58", "IFIH1", "MAVS", "IRF3", "IRF7", "TBK1",
        "STAT1", "STAT2", "ISG15", "MX1"
    ],
    "T_cell_activation": [
        "CD3D", "CD3E", "CD4", "CD8A", "CD8B",
        "GZMB", "PRF1", "NKG7", "IL7R", "LCK"
    ],
    "Tissue_remodeling": [
        "COL1A1", "COL1A2", "COL3A1", "FN1",
        "MMP2", "MMP9", "TIMP1", "TGFB1", "ACTA2"
    ]
}

# =========================
# 3. Compute pathway scores
# =========================
pathway_scores = pd.DataFrame(index=X_scaled.index)
coverage_rows = []

available_genes = set(X_scaled.columns)

for pathway, genes in pathway_gene_sets.items():
    present = [g for g in genes if g in available_genes]
    missing = [g for g in genes if g not in available_genes]

    coverage_rows.append({
        "pathway": pathway,
        "n_genes_defined": len(genes),
        "n_genes_present": len(present),
        "present_genes": ";".join(present),
        "missing_genes": ";".join(missing)
    })

    if len(present) == 0:
        pathway_scores[pathway] = np.nan
    else:
        pathway_scores[pathway] = X_scaled[present].mean(axis=1)

coverage = pd.DataFrame(coverage_rows)

# Add metadata
pathway_scores.insert(0, "AOI_ID", pathway_scores.index)
pathway_scores = pathway_scores.reset_index(drop=True)

pathway_scores = metadata[[
    "AOI_ID",
    "disease_group",
    "ScanLabel",
    "ROILabel",
    "SegmentLabel",
    "ROICoordinateX",
    "ROICoordinateY"
]].merge(pathway_scores, on="AOI_ID", how="inner")

# Save
pathway_scores.to_csv(DATA / "pathway_scores.csv", index=False)
coverage.to_csv(RESULTS / "pathway_gene_coverage.csv", index=False)

print("Pathway scores shape:", pathway_scores.shape)
print("\nPathway gene coverage:")
print(coverage[["pathway", "n_genes_defined", "n_genes_present"]])

# =========================
# 4. Summary by group
# =========================
score_cols = [c for c in pathway_scores.columns if c in pathway_gene_sets.keys()]

summary = pathway_scores.groupby("disease_group")[score_cols].agg(["mean", "std", "count"])
summary.to_csv(RESULTS / "pathway_score_summary_by_group.csv")

# =========================
# 5. Boxplots for each pathway
# =========================
group_order = ["COVID", "H1N1", "Normal"]

for pathway in score_cols:
    plt.figure(figsize=(6, 4))

    groups = []
    labels = []

    for g in group_order:
        sub = pathway_scores[pathway_scores["disease_group"] == g]
        vals = pd.to_numeric(sub[pathway], errors="coerce").dropna()
        if len(vals) > 0:
            groups.append(vals)
            labels.append(g)

    plt.boxplot(groups, tick_labels=labels)
    plt.xlabel("Disease group")
    plt.ylabel("Pathway score")
    plt.title(pathway.replace("_", " "))
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(FIG / f"pathway_boxplot_{pathway}.png", dpi=300)
    plt.close()

# =========================
# 6. Pathway heatmap
# =========================
heatmap_df = pathway_scores[["AOI_ID", "disease_group"] + score_cols].copy()
heatmap_df = heatmap_df.sort_values("disease_group")

heatmap_values = heatmap_df[score_cols].copy()
heatmap_values = heatmap_values.fillna(0)

plt.figure(figsize=(10, 8))
plt.imshow(heatmap_values.values, aspect="auto")
plt.colorbar(label="Pathway score")
plt.xticks(range(len(score_cols)), [x.replace("_", " ") for x in score_cols], rotation=90, fontsize=8)
plt.yticks([])
plt.title("Pathway activity scores across AOIs")
plt.tight_layout()
plt.savefig(FIG / "pathway_score_heatmap.png", dpi=300)
plt.close()

# =========================
# 7. Group mean heatmap
# =========================
group_mean = pathway_scores.groupby("disease_group")[score_cols].mean()
group_mean = group_mean.loc[[g for g in group_order if g in group_mean.index]]

plt.figure(figsize=(10, 4))
plt.imshow(group_mean.values, aspect="auto")
plt.colorbar(label="Mean pathway score")
plt.xticks(range(len(score_cols)), [x.replace("_", " ") for x in score_cols], rotation=90, fontsize=8)
plt.yticks(range(len(group_mean.index)), group_mean.index)
plt.title("Mean pathway activity by disease group")
plt.tight_layout()
plt.savefig(FIG / "pathway_group_mean_heatmap.png", dpi=300)
plt.close()

group_mean.to_csv(RESULTS / "pathway_group_mean_scores.csv")

print("\nSaved files:")
print(DATA / "pathway_scores.csv")
print(RESULTS / "pathway_gene_coverage.csv")
print(RESULTS / "pathway_score_summary_by_group.csv")
print(FIG / "pathway_score_heatmap.png")
print(FIG / "pathway_group_mean_heatmap.png")