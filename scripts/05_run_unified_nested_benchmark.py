#!/usr/bin/env python
"""
Unified leakage-controlled nested benchmark for the GSE209537 AOI dataset.

Design
------
* Analytical unit: AOI.
* Outcome: COVID / H1N1 / Normal.
* Outer evaluation: repeated stratified 5-fold cross-validation.
* Inner tuning: stratified 3-fold cross-validation using balanced accuracy.
* Raw expression is log2(x+1), standardized, and reduced by PCA INSIDE each
  training split.
* Optional pathway scores are recomputed from training-standardized genes
  inside each split; the globally precomputed pathway_scores.csv is NOT used.
* GCN graph edges are kNN transcriptomic-similarity edges. During outer-test
  inference, test AOIs receive messages from training AOIs, while training AOIs
  do not receive messages from test AOIs and test AOIs are not connected to one
  another.

Important limitation
--------------------
In the supplied metadata, disease group is perfectly aligned with ScanLabel
(one slide per disease group). Therefore AOI-level random CV estimates
within-dataset discrimination and cannot establish generalization to unseen
patients/slides. The script writes this warning to data_audit.txt.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    ParameterGrid,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

warnings.filterwarnings("ignore", category=ConvergenceWarning)


PATHWAY_GENE_SETS: Dict[str, List[str]] = {
    "Type_I_interferon_response": [
        "IFI27", "IFI6", "IFI44", "IFI44L", "IFIT1", "IFIT2", "IFIT3",
        "ISG15", "MX1", "MX2", "OAS1", "OAS2", "OAS3", "OASL",
        "STAT1", "STAT2", "IRF7", "DDX58", "IFIH1",
    ],
    "Inflammation": [
        "IL1B", "IL6", "TNF", "NFKB1", "RELA", "NLRP3", "PTGS2",
        "CXCL8", "CXCL10", "CCL2", "CCL3", "CCL4",
    ],
    "Chemokine_signaling": [
        "CXCL8", "CXCL9", "CXCL10", "CXCL11", "CCL2", "CCL3", "CCL4",
        "CCL5", "CCR1", "CCR2", "CXCR3",
    ],
    "Coagulation": [
        "F3", "SERPINE1", "VWF", "THBD", "PROS1", "PROC", "FGA", "FGB",
        "FGG", "PLAT", "PLAU",
    ],
    "Angiogenesis": [
        "VEGFA", "KDR", "FLT1", "ANGPT1", "ANGPT2", "PECAM1", "CDH5",
        "VWF", "NOS3",
    ],
    "Epithelial_injury": [
        "EPCAM", "KRT8", "KRT18", "KRT19", "KRT5", "KRT17", "MUC1",
        "SFTPA1", "SFTPA2", "SFTPB", "SFTPC", "SCGB1A1",
    ],
    "Macrophage_activation": [
        "CD68", "CD14", "FCGR3A", "LST1", "MARCO", "MSR1", "ITGAM",
        "CSF1R", "C1QA", "C1QB", "C1QC",
    ],
    "Antiviral_response": [
        "DDX58", "IFIH1", "MAVS", "IRF3", "IRF7", "TBK1", "STAT1",
        "STAT2", "ISG15", "MX1",
    ],
    "T_cell_activation": [
        "CD3D", "CD3E", "CD4", "CD8A", "CD8B", "GZMB", "PRF1", "NKG7",
        "IL7R", "LCK",
    ],
    "Tissue_remodeling": [
        "COL1A1", "COL1A2", "COL3A1", "FN1", "MMP2", "MMP9", "TIMP1",
        "TGFB1", "ACTA2",
    ],
}


class FoldInternalFeatureTransformer(BaseEstimator, TransformerMixin):
    """Create GenePCA, optionally concatenated with fold-internal pathways."""

    def __init__(
        self,
        gene_names: Sequence[str],
        pca_dim: int = 10,
        use_pathway: bool = False,
        random_state: int = 42,
    ) -> None:
        self.gene_names = tuple(gene_names)
        self.pca_dim = pca_dim
        self.use_pathway = use_pathway
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        X = self._validate_array(X)
        X_log = np.log2(np.clip(X, 0, None) + 1.0)

        variance = np.nanvar(X_log, axis=0)
        self.keep_mask_ = np.isfinite(variance) & (variance > 0)
        if not np.any(self.keep_mask_):
            raise ValueError("No non-zero-variance genes remained in this training split.")

        kept_names = np.asarray(self.gene_names, dtype=object)[self.keep_mask_]
        self.kept_gene_names_ = kept_names.tolist()

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_log[:, self.keep_mask_])

        max_dim = min(X_scaled.shape[0] - 1, X_scaled.shape[1])
        self.effective_pca_dim_ = max(1, min(int(self.pca_dim), max_dim))
        self.pca_ = PCA(
            n_components=self.effective_pca_dim_,
            random_state=int(self.random_state),
        )
        self.pca_.fit(X_scaled)

        name_to_index = {g: i for i, g in enumerate(self.kept_gene_names_)}
        self.pathway_indices_: Dict[str, List[int]] = {}
        for pathway, genes in PATHWAY_GENE_SETS.items():
            self.pathway_indices_[pathway] = [name_to_index[g] for g in genes if g in name_to_index]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = self._validate_array(X)
        X_log = np.log2(np.clip(X, 0, None) + 1.0)
        X_scaled = self.scaler_.transform(X_log[:, self.keep_mask_])
        X_pca = self.pca_.transform(X_scaled)

        if not self.use_pathway:
            return X_pca.astype(np.float32)

        pathway_values: List[np.ndarray] = []
        for pathway in PATHWAY_GENE_SETS:
            indices = self.pathway_indices_[pathway]
            if indices:
                score = np.mean(X_scaled[:, indices], axis=1)
            else:
                score = np.zeros(X_scaled.shape[0], dtype=float)
            pathway_values.append(score)
        X_pathway = np.column_stack(pathway_values)
        return np.hstack([X_pca, X_pathway]).astype(np.float32)

    @staticmethod
    def _validate_array(X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim != 2:
            raise ValueError("Expression input must be a two-dimensional matrix.")
        return arr


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def probability_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int,
) -> Dict[str, float]:
    y_prob = np.asarray(y_prob, dtype=float)
    y_prob = np.clip(y_prob, 1e-10, 1.0)
    y_prob = y_prob / y_prob.sum(axis=1, keepdims=True)
    y_bin = label_binarize(y_true, classes=np.arange(n_classes))

    try:
        auroc = roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr")
    except Exception:
        auroc = np.nan
    try:
        auprc = average_precision_score(y_bin, y_prob, average="macro")
    except Exception:
        auprc = np.nan
    try:
        ll = log_loss(y_true, y_prob, labels=np.arange(n_classes))
    except Exception:
        ll = np.nan

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_auroc_ovr": auroc,
        "macro_auprc_ovr": auprc,
        "log_loss": ll,
    }


def resolve_data_dir(script_path: Path, requested: Optional[str]) -> Path:
    if requested:
        path = Path(requested).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Data directory does not exist: {path}")
        return path

    root = script_path.resolve().parent
    candidates = [root / "data_processed", root / "data", root]
    for candidate in candidates:
        if (candidate / "expression_clean.csv").exists() and (candidate / "metadata_clean.csv").exists():
            return candidate
    raise FileNotFoundError(
        "Could not find expression_clean.csv and metadata_clean.csv. "
        "Use --data-dir to provide the folder containing these files."
    )


def load_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, List[str], LabelEncoder]:
    metadata_path = data_dir / "metadata_clean.csv"
    expression_path = data_dir / "expression_clean.csv"
    metadata = pd.read_csv(metadata_path)
    expression = pd.read_csv(expression_path)

    required_meta = {"AOI_ID", "disease_group"}
    missing = required_meta - set(metadata.columns)
    if missing:
        raise ValueError(f"metadata_clean.csv is missing columns: {sorted(missing)}")
    if "AOI_ID" not in expression.columns:
        raise ValueError("expression_clean.csv is missing AOI_ID.")

    gene_names = [c for c in expression.columns if c != "AOI_ID"]
    merged = metadata.merge(expression, on="AOI_ID", how="inner", validate="one_to_one")
    if merged.empty:
        raise ValueError("No AOI_ID overlap between metadata and expression files.")

    X = merged[gene_names].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=float)
    encoder = LabelEncoder()
    y = encoder.fit_transform(merged["disease_group"].astype(str))
    return metadata, merged, X, y, gene_names, encoder


def write_data_audit(metadata: pd.DataFrame, merged: pd.DataFrame, out_dir: Path) -> None:
    lines: List[str] = []
    lines.append("UNIFIED BENCHMARK DATA AUDIT")
    lines.append("=" * 80)
    lines.append(f"AOIs included: {len(merged)}")
    lines.append("Disease-group counts:")
    lines.append(merged["disease_group"].value_counts().to_string())
    lines.append("")

    if "ScanLabel" in merged.columns:
        table = pd.crosstab(merged["disease_group"], merged["ScanLabel"])
        lines.append("Disease group by ScanLabel:")
        lines.append(table.to_string())
        lines.append("")
        unique_slides = merged.groupby("disease_group")["ScanLabel"].nunique()
        perfect_alignment = (
            unique_slides.eq(1).all()
            and merged.groupby("ScanLabel")["disease_group"].nunique().eq(1).all()
        )
        if perfect_alignment:
            lines.extend([
                "CRITICAL LIMITATION:",
                "Disease group is perfectly aligned with ScanLabel in the supplied data.",
                "There is only one observed slide/ScanLabel per disease group. Consequently,",
                "AOI-level stratified cross-validation cannot separate disease effects from",
                "slide/batch effects and cannot establish generalization to unseen slides or",
                "patients. Results must be described as within-dataset AOI discrimination.",
                "Grouped cross-validation by slide is not identifiable with this dataset because",
                "holding out a slide also holds out an entire class.",
            ])
    lines.extend([
        "",
        "Leakage safeguards implemented by this script:",
        "- Uses raw expression_clean.csv rather than globally scaled expression.",
        "- Fits log-expression standardization and PCA inside each training split.",
        "- Recomputes pathway scores from training-standardized genes inside each split.",
        "- Does not use disease_group, SlideName, ScanLabel, coordinates, IDs, QC fields,",
        "  or precomputed pathway_scores.csv as predictors.",
        "- Uses nested CV: outer test folds are not used for hyperparameter selection.",
        "- GCN test AOIs have no test-test edges, and training nodes do not receive messages",
        "  from test nodes during inference.",
    ])
    (out_dir / "data_audit.txt").write_text("\n".join(lines), encoding="utf-8")


def make_model_and_grid(model_name: str, seed: int) -> Tuple[Any, Dict[str, List[Any]]]:
    common_features = {
        "features__pca_dim": [5, 10, 15],
        "features__use_pathway": [False, True],
    }

    if model_name == "LogisticRegression":
        model = LogisticRegression(
            max_iter=5000, class_weight="balanced", solver="lbfgs", random_state=seed
        )
        grid = {**common_features, "model__C": [0.1, 1.0, 10.0]}
    elif model_name == "SVM_Linear":
        model = SVC(
            kernel="linear", probability=True, class_weight="balanced", random_state=seed
        )
        grid = {**common_features, "model__C": [0.1, 1.0, 10.0]}
    elif model_name == "SVM_RBF":
        model = SVC(
            kernel="rbf", probability=True, class_weight="balanced", random_state=seed
        )
        grid = {
            **common_features,
            "model__C": [0.1, 1.0, 10.0],
            "model__gamma": ["scale", 0.01, 0.1],
        }
    elif model_name == "RandomForest":
        model = RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", random_state=seed, n_jobs=1
        )
        grid = {
            **common_features,
            "model__max_depth": [None, 3, 5],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.5],
        }
    elif model_name == "XGBoost":
        if not HAS_XGB:
            raise RuntimeError("xgboost is not installed.")
        model = XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=1,
            tree_method="hist",
        )
        grid = {
            **common_features,
            "model__n_estimators": [100, 200],
            "model__max_depth": [1, 2, 3],
            "model__learning_rate": [0.03, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0],
        }
    elif model_name == "LightGBM":
        if not HAS_LGBM:
            raise RuntimeError("lightgbm is not installed.")
        model = LGBMClassifier(
            objective="multiclass",
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        )
        grid = {
            **common_features,
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.03, 0.1],
            "model__num_leaves": [3, 7, 15],
            "model__max_depth": [-1, 2, 3],
            "model__min_child_samples": [3, 5, 10],
        }
    elif model_name == "MLP":
        from sklearn.neural_network import MLPClassifier
        model = MLPClassifier(
            activation="relu",
            solver="adam",
            early_stopping=True,
            validation_fraction=0.2,
            n_iter_no_change=30,
            max_iter=3000,
            random_state=seed,
        )
        grid = {
            **common_features,
            "model__hidden_layer_sizes": [(4,), (8,), (16,), (16, 8), (32, 16)],
            "model__alpha": [0.001, 0.01, 0.1],
            "model__learning_rate_init": [0.0005, 0.001, 0.005],
        }
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model, grid


def fit_sklearn_nested_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    gene_names: Sequence[str],
    seed: int,
    search_iter: int,
    inner_splits: int,
    n_jobs: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], float]:
    model, grid = make_model_and_grid(model_name, seed)
    pipeline = Pipeline([
        ("features", FoldInternalFeatureTransformer(gene_names=gene_names, random_state=seed)),
        ("model", model),
    ])
    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    n_combinations = len(list(ParameterGrid(grid)))

    if n_combinations <= search_iter:
        search = GridSearchCV(
            pipeline,
            param_grid=grid,
            scoring="balanced_accuracy",
            cv=inner_cv,
            n_jobs=n_jobs,
            refit=True,
            error_score="raise",
        )
    else:
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=grid,
            n_iter=search_iter,
            scoring="balanced_accuracy",
            cv=inner_cv,
            random_state=seed,
            n_jobs=n_jobs,
            refit=True,
            error_score="raise",
        )
    search.fit(X_train, y_train)
    y_pred = search.predict(X_test)
    y_prob = search.predict_proba(X_test)
    best_params = {k: _json_safe(v) for k, v in search.best_params_.items()}
    return y_pred, y_prob, best_params, float(search.best_score_)


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


if HAS_TORCH:
    class DenseGCN(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
            super().__init__()
            self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
            self.fc2 = nn.Linear(hidden_dim, out_dim, bias=True)
            self.dropout = float(dropout)

        def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
            h = adjacency @ x
            h = F.relu(self.fc1(h))
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = adjacency @ h
            return self.fc2(h)


def row_normalize_adjacency(adjacency: np.ndarray) -> np.ndarray:
    row_sum = adjacency.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return adjacency / row_sum


def build_train_adjacency(X_train: np.ndarray, k: int) -> np.ndarray:
    n = len(X_train)
    k_eff = max(1, min(int(k), n - 1))
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean")
    nbrs.fit(X_train)
    indices = nbrs.kneighbors(X_train, return_distance=False)
    A = np.zeros((n, n), dtype=np.float32)
    for i, row in enumerate(indices):
        for j in row:
            if i != j:
                A[i, j] = 1.0
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 1.0)
    return row_normalize_adjacency(A).astype(np.float32)


def build_inductive_adjacency(X_train: np.ndarray, X_test: np.ndarray, k: int) -> np.ndarray:
    n_train = len(X_train)
    n_test = len(X_test)
    A_train = build_train_adjacency(X_train, k)
    A = np.zeros((n_train + n_test, n_train + n_test), dtype=np.float32)
    A[:n_train, :n_train] = A_train

    k_eff = max(1, min(int(k), n_train))
    nbrs = NearestNeighbors(n_neighbors=k_eff, metric="euclidean")
    nbrs.fit(X_train)
    test_neighbors = nbrs.kneighbors(X_test, return_distance=False)
    for test_i, neighbors in enumerate(test_neighbors):
        row = n_train + test_i
        A[row, neighbors] = 1.0
        A[row, row] = 1.0
    # Training rows have zeros in test columns. Test AOIs are not connected to each other.
    return row_normalize_adjacency(A).astype(np.float32)


def train_gcn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
    n_classes: int,
    epochs: int,
) -> Any:
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is not installed; GCN cannot run.")
    set_all_seeds(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    A = torch.tensor(build_train_adjacency(X_train, int(config["k"])), dtype=torch.float32, device=device)
    X_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_train, dtype=torch.long, device=device)

    model = DenseGCN(
        in_dim=X_train.shape[1],
        hidden_dim=int(config["hidden_dim"]),
        out_dim=n_classes,
        dropout=float(config["dropout"]),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 1e-3)),
    )
    classes = np.arange(n_classes)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )

    best_state = None
    best_loss = float("inf")
    patience = 40
    remaining = patience
    for _ in range(int(epochs)):
        model.train()
        optimizer.zero_grad()
        logits = model(X_t, A)
        loss = criterion(logits, y_t)
        if not torch.isfinite(loss):
            break
        loss.backward()
        optimizer.step()

        current = float(loss.detach().cpu())
        if current < best_loss - 1e-5:
            best_loss = current
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            remaining = patience
        else:
            remaining -= 1
            if remaining <= 0:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_gcn(model: Any, X_train: np.ndarray, X_test: np.ndarray, k: int) -> np.ndarray:
    device = next(model.parameters()).device
    A = torch.tensor(build_inductive_adjacency(X_train, X_test, k), dtype=torch.float32, device=device)
    X_all = torch.tensor(np.vstack([X_train, X_test]), dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(X_all, A)[len(X_train):]
        return torch.softmax(logits, dim=1).cpu().numpy()


def candidate_gcn_configs(seed: int, n_trials: int) -> List[Dict[str, Any]]:
    all_configs = [
        {
            "pca_dim": pca_dim,
            "use_pathway": use_pathway,
            "k": k,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "learning_rate": learning_rate,
            "weight_decay": 1e-3,
        }
        for pca_dim, use_pathway, k, hidden_dim, dropout, learning_rate in itertools.product(
            [5, 10, 15], [False, True], [3, 5, 8], [8, 16], [0.1, 0.3], [0.005, 0.01]
        )
    ]
    rng = np.random.default_rng(seed)
    if n_trials >= len(all_configs):
        return all_configs
    chosen = rng.choice(len(all_configs), size=n_trials, replace=False)
    return [all_configs[int(i)] for i in chosen]


def fit_gcn_nested_model(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    gene_names: Sequence[str],
    seed: int,
    n_classes: int,
    inner_splits: int,
    n_trials: int,
    epochs: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], float]:
    inner_cv = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    configs = candidate_gcn_configs(seed, n_trials)
    scored: List[Tuple[float, float, Dict[str, Any]]] = []

    for config_id, config in enumerate(configs):
        bal_scores: List[float] = []
        f1_scores: List[float] = []
        for inner_fold, (tr_idx, va_idx) in enumerate(inner_cv.split(X_train_raw, y_train), start=1):
            transformer = FoldInternalFeatureTransformer(
                gene_names=gene_names,
                pca_dim=int(config["pca_dim"]),
                use_pathway=bool(config["use_pathway"]),
                random_state=seed + config_id + inner_fold,
            )
            X_tr = transformer.fit_transform(X_train_raw[tr_idx], y_train[tr_idx])
            X_va = transformer.transform(X_train_raw[va_idx])
            model = train_gcn(
                X_tr,
                y_train[tr_idx],
                config,
                seed=seed + config_id * 100 + inner_fold,
                n_classes=n_classes,
                epochs=epochs,
            )
            probs = predict_gcn(model, X_tr, X_va, int(config["k"]))
            preds = probs.argmax(axis=1)
            bal_scores.append(balanced_accuracy_score(y_train[va_idx], preds))
            f1_scores.append(f1_score(y_train[va_idx], preds, average="macro", zero_division=0))
        scored.append((float(np.mean(bal_scores)), float(np.mean(f1_scores)), config))

    # Predeclared rule: balanced accuracy first, macro-F1 second.
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    best_bal, best_f1, best_config = scored[0]

    transformer = FoldInternalFeatureTransformer(
        gene_names=gene_names,
        pca_dim=int(best_config["pca_dim"]),
        use_pathway=bool(best_config["use_pathway"]),
        random_state=seed,
    )
    X_train = transformer.fit_transform(X_train_raw, y_train)
    X_test = transformer.transform(X_test_raw)
    model = train_gcn(
        X_train,
        y_train,
        best_config,
        seed=seed + 9999,
        n_classes=n_classes,
        epochs=epochs,
    )
    y_prob = predict_gcn(model, X_train, X_test, int(best_config["k"]))
    y_pred = y_prob.argmax(axis=1)
    params = dict(best_config)
    params["effective_pca_dim"] = int(transformer.effective_pca_dim_)
    params = {k: _json_safe(v) for k, v in params.items()}
    return y_pred, y_prob, params, best_bal


def summarize_outer_results(fold_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
        "macro_f1", "macro_auroc_ovr", "macro_auprc_ovr", "log_loss",
    ]
    rows: List[Dict[str, Any]] = []
    for model_name, sub in fold_df.groupby("model"):
        row: Dict[str, Any] = {"model": model_name, "n_outer_folds": len(sub)}
        for metric in metrics:
            values = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy(float)
            n = len(values)
            mean = float(np.mean(values)) if n else np.nan
            sd = float(np.std(values, ddof=1)) if n > 1 else np.nan
            if n > 1:
                critical = float(stats.t.ppf(0.975, df=n - 1))
                half_width = critical * sd / math.sqrt(n)
                ci_low, ci_high = mean - half_width, mean + half_width
            else:
                ci_low = ci_high = np.nan
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = sd
            row[f"{metric}_ci95_low"] = ci_low
            row[f"{metric}_ci95_high"] = ci_high
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary = summary.sort_values(
        ["balanced_accuracy_mean", "macro_f1_mean", "macro_auroc_ovr_mean", "balanced_accuracy_std"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    summary.insert(0, "selection_rank", np.arange(1, len(summary) + 1))
    return summary


def save_best_model_outputs(
    summary: pd.DataFrame,
    predictions: pd.DataFrame,
    class_names: Sequence[str],
    out_dir: Path,
) -> None:
    best_model = str(summary.iloc[0]["model"])
    best_row = summary.iloc[[0]].copy()
    best_row.to_csv(out_dir / "best_model_by_primary_rule.csv", index=False)

    sub = predictions[predictions["model"] == best_model].copy()
    probability_cols = [f"proba_{name}" for name in class_names]
    aggregation = {col: "mean" for col in probability_cols}
    aggregation["true_label"] = "first"
    aggregated = sub.groupby("AOI_ID", as_index=False).agg(aggregation)
    probs = aggregated[probability_cols].to_numpy(float)
    aggregated["pred_label"] = [class_names[i] for i in probs.argmax(axis=1)]
    aggregated.to_csv(out_dir / "best_model_aggregated_predictions.csv", index=False)

    y_true = aggregated["true_label"].to_numpy()
    y_pred = aggregated["pred_label"].to_numpy()
    cm = confusion_matrix(y_true, y_pred, labels=list(class_names))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        out_dir / "best_model_confusion_matrix.csv", index_label="true_label"
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(class_names), zero_division=0
    )
    per_class = pd.DataFrame({
        "class": class_names,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })
    per_class.to_csv(out_dir / "best_model_per_class_metrics.csv", index=False)


def parse_model_list(value: str) -> List[str]:
    requested = [x.strip() for x in value.split(",") if x.strip()]
    allowed = [
        "LogisticRegression", "SVM_Linear", "SVM_RBF", "RandomForest",
        "XGBoost", "LightGBM", "MLP", "GCN",
    ]
    unknown = sorted(set(requested) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown model names: {unknown}. Allowed: {allowed}")
    return requested


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None, help="Folder containing metadata_clean.csv and expression_clean.csv")
    parser.add_argument("--output-dir", default="results_unified_benchmark", help="Output folder")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--outer-repeats", type=int, default=None)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--search-iter", type=int, default=None)
    parser.add_argument("--gnn-trials", type=int, default=None)
    parser.add_argument("--gcn-epochs", type=int, default=None)
    parser.add_argument("--random-state", type=int, default=20260617)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument(
        "--models",
        default="LogisticRegression,SVM_Linear,SVM_RBF,RandomForest,XGBoost,LightGBM,MLP,GCN",
    )
    args = parser.parse_args()

    if args.mode == "smoke":
        outer_repeats = args.outer_repeats or 1
        search_iter = args.search_iter or 2
        gnn_trials = args.gnn_trials or 2
        gcn_epochs = args.gcn_epochs or 80
    else:
        outer_repeats = args.outer_repeats or 10
        search_iter = args.search_iter or 8
        gnn_trials = args.gnn_trials or 8
        gcn_epochs = args.gcn_epochs or 400

    models = parse_model_list(args.models)
    if "XGBoost" in models and not HAS_XGB:
        print("WARNING: xgboost not installed; XGBoost will be skipped.")
        models.remove("XGBoost")
    if "LightGBM" in models and not HAS_LGBM:
        print("WARNING: lightgbm not installed; LightGBM will be skipped.")
        models.remove("LightGBM")
    if "GCN" in models and not HAS_TORCH:
        print("WARNING: PyTorch not installed; GCN will be skipped.")
        models.remove("GCN")
    if not models:
        raise RuntimeError("No runnable models remain.")

    script_path = Path(__file__)
    data_dir = resolve_data_dir(script_path, args.data_dir)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata, merged, X, y, gene_names, encoder = load_data(data_dir)
    class_names = encoder.classes_.tolist()
    n_classes = len(class_names)
    if n_classes != 3:
        print(f"WARNING: expected three classes but found {n_classes}: {class_names}")
    if np.bincount(y).min() < args.outer_splits:
        raise ValueError(
            f"Smallest class has {np.bincount(y).min()} AOIs, fewer than outer_splits={args.outer_splits}."
        )
    write_data_audit(metadata, merged, out_dir)

    settings = {
        "mode": args.mode,
        "data_dir": str(data_dir),
        "output_dir": str(out_dir),
        "models": models,
        "outer_splits": args.outer_splits,
        "outer_repeats": outer_repeats,
        "inner_splits": args.inner_splits,
        "search_iter": search_iter,
        "gnn_trials": gnn_trials,
        "gcn_epochs": gcn_epochs,
        "random_state": args.random_state,
        "classes": class_names,
        "n_AOI": len(y),
        "n_genes": len(gene_names),
        "primary_metric": "balanced_accuracy",
        "secondary_metric": "macro_f1",
    }
    (out_dir / "run_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")

    outer_cv = RepeatedStratifiedKFold(
        n_splits=args.outer_splits,
        n_repeats=outer_repeats,
        random_state=args.random_state,
    )
    fold_rows: List[Dict[str, Any]] = []
    prediction_rows: List[Dict[str, Any]] = []
    parameter_rows: List[Dict[str, Any]] = []

    total_outer = args.outer_splits * outer_repeats
    start = time.time()
    for outer_index, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        repeat_id = (outer_index - 1) // args.outer_splits + 1
        fold_id = (outer_index - 1) % args.outer_splits + 1
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"\nOuter split {outer_index}/{total_outer} (repeat={repeat_id}, fold={fold_id})")

        for model_position, model_name in enumerate(models):
            seed = args.random_state + outer_index * 1000 + model_position * 37
            print(f"  Running {model_name}...", flush=True)
            model_start = time.time()
            try:
                if model_name == "GCN":
                    y_pred, y_prob, best_params, inner_score = fit_gcn_nested_model(
                        X_train, y_train, X_test, gene_names,
                        seed=seed,
                        n_classes=n_classes,
                        inner_splits=args.inner_splits,
                        n_trials=gnn_trials,
                        epochs=gcn_epochs,
                    )
                else:
                    y_pred, y_prob, best_params, inner_score = fit_sklearn_nested_model(
                        model_name, X_train, y_train, X_test, gene_names,
                        seed=seed,
                        search_iter=search_iter,
                        inner_splits=args.inner_splits,
                        n_jobs=args.n_jobs,
                    )
                metrics = probability_metrics(y_test, y_pred, y_prob, n_classes)
                row: Dict[str, Any] = {
                    "model": model_name,
                    "outer_index": outer_index,
                    "repeat": repeat_id,
                    "fold": fold_id,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "inner_balanced_accuracy": inner_score,
                    "runtime_seconds": time.time() - model_start,
                    "status": "ok",
                }
                row.update(metrics)
                fold_rows.append(row)
                parameter_rows.append({
                    "model": model_name,
                    "outer_index": outer_index,
                    "repeat": repeat_id,
                    "fold": fold_id,
                    "best_params_json": json.dumps(best_params, sort_keys=True),
                    "inner_balanced_accuracy": inner_score,
                })

                for local_i, global_i in enumerate(test_idx):
                    pred_row: Dict[str, Any] = {
                        "AOI_ID": merged.iloc[global_i]["AOI_ID"],
                        "model": model_name,
                        "outer_index": outer_index,
                        "repeat": repeat_id,
                        "fold": fold_id,
                        "true_label": class_names[int(y_test[local_i])],
                        "pred_label": class_names[int(y_pred[local_i])],
                    }
                    for class_i, class_name in enumerate(class_names):
                        pred_row[f"proba_{class_name}"] = float(y_prob[local_i, class_i])
                    prediction_rows.append(pred_row)
            except Exception as exc:
                print(f"    ERROR: {type(exc).__name__}: {exc}")
                fold_rows.append({
                    "model": model_name,
                    "outer_index": outer_index,
                    "repeat": repeat_id,
                    "fold": fold_id,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "runtime_seconds": time.time() - model_start,
                    "status": f"error: {type(exc).__name__}: {exc}",
                })

        pd.DataFrame(fold_rows).to_csv(out_dir / "unified_outer_fold_results_partial.csv", index=False)
        pd.DataFrame(prediction_rows).to_csv(out_dir / "unified_predictions_partial.csv", index=False)
        pd.DataFrame(parameter_rows).to_csv(out_dir / "selected_hyperparameters_partial.csv", index=False)

    fold_df = pd.DataFrame(fold_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    params_df = pd.DataFrame(parameter_rows)

    fold_df.to_csv(out_dir / "unified_outer_fold_results.csv", index=False)
    predictions_df.to_csv(out_dir / "unified_predictions.csv", index=False)
    params_df.to_csv(out_dir / "selected_hyperparameters.csv", index=False)

    ok_df = fold_df[fold_df["status"] == "ok"].copy()
    if ok_df.empty:
        raise RuntimeError("All model runs failed. Inspect unified_outer_fold_results.csv.")
    summary = summarize_outer_results(ok_df)
    summary.to_csv(out_dir / "unified_model_summary.csv", index=False)
    save_best_model_outputs(summary, predictions_df, class_names, out_dir)

    elapsed = time.time() - start
    report_lines = [
        "UNIFIED NESTED BENCHMARK COMPLETE",
        "=" * 80,
        f"Mode: {args.mode}",
        f"AOIs: {len(y)}; genes: {len(gene_names)}; classes: {class_names}",
        f"Outer CV: {args.outer_splits} folds x {outer_repeats} repeats",
        f"Inner CV: {args.inner_splits} folds",
        f"Primary selection metric: balanced accuracy",
        f"Secondary selection metric: macro-F1",
        f"Models: {', '.join(models)}",
        f"Elapsed seconds: {elapsed:.1f}",
        "",
        "Best model under the predeclared rule:",
        summary.iloc[0].to_string(),
        "",
        "Interpretation warning:",
        "Disease group is aligned with ScanLabel in this dataset; results estimate",
        "within-dataset AOI discrimination, not unseen-patient/slide generalization.",
    ]
    (out_dir / "final_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    print("\nCompleted. Key outputs:")
    print(out_dir / "unified_model_summary.csv")
    print(out_dir / "best_model_by_primary_rule.csv")
    print(out_dir / "best_model_confusion_matrix.csv")
    print(out_dir / "data_audit.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
