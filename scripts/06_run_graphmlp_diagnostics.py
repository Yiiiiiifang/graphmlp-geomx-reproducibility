
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
17_resume_graphmlp_diagnostics_fast.py

Resume/accelerate the existing 50-fold GraphMLP diagnostics run.

Key behavior:
- Reads existing partial CSV files from results_graphmlp_diagnostics_full.
- Skips completed fold/variant combinations.
- Uses CUDA automatically when available.
- Computes expensive sklearn metrics only after training.
- Logs only every 10 epochs.
- Preserves the same model settings, 350 max epochs, patience 40.
- Reconstructs missing GraphMLP_full predictions for completed folds so that
  the final confusion matrix can still cover all 50 outer folds.

IMPORTANT:
Stop the old Python process before running this script. Do not run both at once.
"""

import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, roc_auc_score, average_precision_score,
    log_loss, confusion_matrix
)


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_label(s):
    s = str(s).lower()
    if "covid" in s: return "COVID"
    if "h1n1" in s or "influenza" in s: return "H1N1"
    if "normal" in s or "control" in s: return "Normal"
    return str(s)


def find_file(folder, names):
    folder = Path(folder)
    for n in names:
        p = folder / n
        if p.exists():
            return p
    raise FileNotFoundError(f"Cannot find any of {names} in {folder}")


def load_data(data_dir):
    expr = pd.read_csv(find_file(data_dir, ["expression_clean.csv", "expression_matrix.csv"]))
    meta = pd.read_csv(find_file(data_dir, ["metadata_clean.csv", "spot_metadata.csv"]))

    if "AOI_ID" not in expr.columns or "AOI_ID" not in meta.columns:
        raise ValueError("Both expression and metadata files must contain AOI_ID.")
    df = meta.merge(expr, on="AOI_ID", how="inner", validate="one_to_one")

    label_col = next((c for c in ["disease_group","DiseaseGroup","group","label","Label"] if c in df.columns), None)
    if label_col is None:
        raise ValueError("Disease label column not found.")

    y_text = np.array([normalize_label(x) for x in df[label_col]])
    classes = [c for c in ["COVID","H1N1","Normal"] if c in set(y_text)]
    mapping = {c:i for i,c in enumerate(classes)}
    y = np.array([mapping[x] for x in y_text], dtype=int)

    # Predictors are restricted to columns originating in the expression table.
    # This prevents numeric metadata/QC fields from entering the model after merge.
    features = [c for c in expr.columns if c != "AOI_ID"]
    prohibited = {
        "disease_group", "DiseaseGroup", "group", "label", "Label",
        "SlideName", "ScanLabel", "ROI", "ROILabel", "SegmentLabel",
        "Sample_ID", "sample_id", "patient", "Patient",
        "infection_probability", "InfectionProbability",
        "ROICoordinateX", "ROICoordinateY", "AOISurfaceArea",
        "AOINucleiCount", "RawReads", "AlignedReads", "DeduplicatedReads",
        "SequencingSaturation", "UMIQ30", "RTSQ30",
    }
    leaked = prohibited.intersection(features)
    if leaked:
        raise ValueError(f"Prohibited predictors found in expression table: {sorted(leaked)}")
    if len(features) != 1852:
        raise ValueError(f"Expected 1852 expression features, found {len(features)}")
    X = df[features].astype(float).replace([np.inf,-np.inf],np.nan)
    X = X.fillna(X.median(numeric_only=True)).values
    ids = df["AOI_ID"].astype(str).values if "AOI_ID" in df.columns else np.array([f"AOI_{i}" for i in range(len(y))])
    return X,y,classes,ids,features


def preprocess_fold(Xtr_raw, Xte_raw, pca_dim):
    Xtr = np.log2(np.maximum(Xtr_raw,0)+1.0)
    Xte = np.log2(np.maximum(Xte_raw,0)+1.0)
    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xte = sc.transform(Xte)
    n = max(2, min(pca_dim, Xtr.shape[0]-1, Xtr.shape[1]))
    pca = PCA(n_components=n, random_state=0)
    return pca.fit_transform(Xtr).astype(np.float32), pca.transform(Xte).astype(np.float32)


def normalize_adj(A):
    deg = A.sum(axis=1)
    deg[deg==0] = 1
    inv = 1/np.sqrt(deg)
    return inv[:,None]*A*inv[None,:]


def build_train_graph(Z,k,use_graph=True):
    n = len(Z)
    if not use_graph:
        return np.eye(n,dtype=np.float32)
    nnbr = NearestNeighbors(n_neighbors=min(k+1,n)).fit(Z)
    _,ind = nnbr.kneighbors(Z)
    A = np.zeros((n,n),dtype=np.float32)
    for i in range(n):
        for j in ind[i,1:]:
            A[i,j]=1; A[j,i]=1
    np.fill_diagonal(A,1)
    return normalize_adj(A)


def build_joint_graph(Ztr,Zte,k,use_graph=True):
    ntr,nte = len(Ztr),len(Zte)
    if not use_graph:
        return np.eye(ntr+nte,dtype=np.float32)
    A=np.zeros((ntr+nte,ntr+nte),dtype=np.float32)
    nntr=NearestNeighbors(n_neighbors=min(k+1,ntr)).fit(Ztr)
    _,indtr=nntr.kneighbors(Ztr)
    for i in range(ntr):
        for j in indtr[i,1:]:
            A[i,j]=1; A[j,i]=1
    nnte=NearestNeighbors(n_neighbors=min(k,ntr)).fit(Ztr)
    _,indte=nnte.kneighbors(Zte)
    for t in range(nte):
        node=ntr+t
        for j in indte[t]:
            A[node,j]=1
    np.fill_diagonal(A,1)
    return normalize_adj(A)


class GraphMLP(nn.Module):
    def __init__(self,d,h,c,dropout):
        super().__init__()
        self.fc1=nn.Linear(d*2,h)
        self.fc2=nn.Linear(h,c)
        self.dropout=dropout
    def forward(self,X,A):
        N=A@X
        H=torch.cat([X,N],dim=1)
        H=F.relu(self.fc1(H))
        H=F.dropout(H,p=self.dropout,training=self.training)
        return self.fc2(H)


class FocalLoss(nn.Module):
    def __init__(self,weight=None,gamma=2.0):
        super().__init__()
        self.weight=weight; self.gamma=gamma
    def forward(self,logits,target):
        ce=F.cross_entropy(logits,target,weight=self.weight,reduction="none")
        pt=torch.exp(-ce)
        return (((1-pt)**self.gamma)*ce).mean()


def probs(logits):
    return torch.softmax(logits,dim=1).detach().cpu().numpy()


def adjust_probabilities(p,a):
    a=np.asarray(a,dtype=float)
    p=p*a[None,:]
    return p/np.clip(p.sum(axis=1,keepdims=True),1e-12,None)


def calc_metrics(y_true,p,classes):
    pred=p.argmax(axis=1)
    out={
        "accuracy":accuracy_score(y_true,pred),
        "macro_precision":precision_score(y_true,pred,average="macro",zero_division=0),
        "macro_recall":recall_score(y_true,pred,average="macro",zero_division=0),
        "macro_f1":f1_score(y_true,pred,average="macro",zero_division=0),
        "balanced_accuracy":balanced_accuracy_score(y_true,pred),
    }
    ybin=label_binarize(y_true,classes=np.arange(len(classes)))
    try: out["macro_auroc_ovr"]=roc_auc_score(ybin,p,average="macro",multi_class="ovr")
    except Exception: out["macro_auroc_ovr"]=np.nan
    try: out["macro_auprc_ovr"]=average_precision_score(ybin,p,average="macro")
    except Exception: out["macro_auprc_ovr"]=np.nan
    out["log_loss"]=log_loss(y_true,p,labels=np.arange(len(classes)))
    return out


def train_one(Ztr,ytr,Zte,classes,hp,seed,device,
              use_graph=True,use_class_weights=True,
              use_adjustment=True,loss_name="ce"):
    set_seed(seed)
    Atrain_np=build_train_graph(Ztr,hp["k"],use_graph)
    Ajoint_np=build_joint_graph(Ztr,Zte,hp["k"],use_graph)

    Xt=torch.tensor(Ztr,dtype=torch.float32,device=device)
    At=torch.tensor(Atrain_np,dtype=torch.float32,device=device)
    yt=torch.tensor(ytr,dtype=torch.long,device=device)

    model=GraphMLP(Ztr.shape[1],hp["hidden"],len(classes),hp["dropout"]).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=hp["lr"],weight_decay=hp["weight_decay"])

    counts=np.bincount(ytr,minlength=len(classes)).astype(float)
    w=counts.sum()/np.maximum(counts,1)
    w=(w/w.mean())**hp["weight_strength"]
    w=w/w.mean()
    if not use_class_weights: w=np.ones_like(w)
    wt=torch.tensor(w,dtype=torch.float32,device=device)

    loss_fn=FocalLoss(wt,hp["focal_gamma"]) if loss_name=="focal" else nn.CrossEntropyLoss(weight=wt)

    best_state=None; best_loss=float("inf"); wait=0; history=[]
    for epoch in range(1,hp["epochs"]+1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits=model(Xt,At)
        loss=loss_fn(logits,yt)
        loss.backward()
        opt.step()
        lv=float(loss.detach().cpu())

        if epoch==1 or epoch%10==0 or epoch==hp["epochs"]:
            with torch.no_grad():
                trp=probs(model(Xt,At))
            tm=calc_metrics(ytr,trp,classes)
            history.append({
                "epoch":epoch,
                "training_loss":lv,
                "training_accuracy":tm["accuracy"],
                "training_macro_f1":tm["macro_f1"],
                "training_balanced_accuracy":tm["balanced_accuracy"],
                "training_macro_auroc":tm["macro_auroc_ovr"],
            })

        if lv<best_loss-1e-5:
            best_loss=lv
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            wait=0
        else:
            wait+=1
            if wait>=hp["patience"]: break

    if best_state is not None:
        model.load_state_dict({k:v.to(device) for k,v in best_state.items()})

    Xjoint=torch.tensor(np.vstack([Ztr,Zte]),dtype=torch.float32,device=device)
    Ajoint=torch.tensor(Ajoint_np,dtype=torch.float32,device=device)
    model.eval()
    with torch.no_grad():
        jl=model(Xjoint,Ajoint)
    train_p=probs(jl[:len(Ztr)])
    test_p=probs(jl[len(Ztr):])

    if use_adjustment:
        train_p=adjust_probabilities(train_p,hp["class_adjustment"])
        test_p=adjust_probabilities(test_p,hp["class_adjustment"])
    return train_p,test_p,history


def read_csv_or_empty(path):
    if path.exists() and path.stat().st_size>0:
        return pd.read_csv(path)
    return pd.DataFrame()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data-dir",default="..\\data_processed")
    ap.add_argument("--output-dir",default="..\\results_graphmlp_diagnostics_full")
    ap.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    ap.add_argument("--random-state",type=int,default=20260619)
    args=ap.parse_args()

    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    device=torch.device("cuda" if (args.device=="cuda" or (args.device=="auto" and torch.cuda.is_available())) else "cpu")
    print("Using device:",device)
    if device.type=="cuda":
        print("GPU:",torch.cuda.get_device_name(0))

    data_dir=Path(args.data_dir)
    if not data_dir.is_absolute(): data_dir=(Path.cwd()/data_dir).resolve()
    out=Path(args.output_dir)
    if not out.is_absolute(): out=(Path.cwd()/out).resolve()
    out.mkdir(parents=True,exist_ok=True)

    hp={
        "pca_dim":25,"k":8,"hidden":8,"dropout":0.10,"lr":0.010,
        "weight_decay":1e-6,"weight_strength":1.3,"focal_gamma":1.5,
        "epochs":350,"patience":40,"class_adjustment":[1.0,1.0,1.0]
    }
    variants={
        "GraphMLP_full":dict(use_graph=True,use_class_weights=True,use_adjustment=True,loss_name="ce"),
        "No_graph_MLP":dict(use_graph=False,use_class_weights=True,use_adjustment=True,loss_name="ce"),
        "GraphMLP_no_class_weight":dict(use_graph=True,use_class_weights=False,use_adjustment=True,loss_name="ce"),
        "GraphMLP_no_adjustment":dict(use_graph=True,use_class_weights=True,use_adjustment=False,loss_name="ce"),
        "GraphMLP_focal_loss":dict(use_graph=True,use_class_weights=True,use_adjustment=True,loss_name="focal"),
    }

    X,y,classes,ids,features=load_data(data_dir)
    cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=args.random_state)

    hist_path=out/"GraphMLP_training_history_partial.csv"
    tt_path=out/"GraphMLP_train_test_metrics_partial.csv"
    outer_path=out/"GraphMLP_outer_fold_metrics_partial.csv"
    pred_path=out/"GraphMLP_predictions_partial.csv"

    history_df=read_csv_or_empty(hist_path)
    tt_df=read_csv_or_empty(tt_path)
    outer_df=read_csv_or_empty(outer_path)
    pred_df=read_csv_or_empty(pred_path)

    completed=set()
    if len(outer_df):
        completed=set(zip(outer_df["outer_fold_id"].astype(int),outer_df["variant"].astype(str)))

    # Existing old script did not save prediction partials. Reconstruct GraphMLP_full
    # predictions for completed folds only when absent.
    pred_done=set(pred_df["outer_fold_id"].astype(int).unique()) if len(pred_df) else set()

    history_rows=history_df.to_dict("records")
    tt_rows=tt_df.to_dict("records")
    outer_rows=outer_df.to_dict("records")
    pred_rows=pred_df.to_dict("records")

    for fold_id,(tr_idx,te_idx) in enumerate(cv.split(np.zeros(len(y)),y),start=1):
        Ztr,Zte=preprocess_fold(X[tr_idx],X[te_idx],hp["pca_dim"])

        # Reconstruct only missing predictions for already-completed folds.
        if (fold_id,"GraphMLP_full") in completed and fold_id not in pred_done:
            print(f"Reconstruct predictions: fold {fold_id}/50")
            train_p,test_p,_=train_one(
                Ztr,y[tr_idx],Zte,classes,hp,
                seed=args.random_state+fold_id*100,
                device=device,
                **variants["GraphMLP_full"]
            )
            for i,gi in enumerate(te_idx):
                row={
                    "outer_fold_id":fold_id,"AOI_ID":ids[gi],
                    "true_label":classes[y[gi]],
                    "pred_label":classes[int(test_p[i].argmax())]
                }
                for ci,cname in enumerate(classes):
                    row[f"proba_{cname}"]=float(test_p[i,ci])
                pred_rows.append(row)
            pd.DataFrame(pred_rows).to_csv(pred_path,index=False)

        for vi,(variant_name,opts) in enumerate(variants.items()):
            if (fold_id,variant_name) in completed:
                continue
            print(f"Continue fold {fold_id}/50 | {variant_name}")
            seed=args.random_state+fold_id*100+vi
            train_p,test_p,history=train_one(
                Ztr,y[tr_idx],Zte,classes,hp,seed,device,**opts
            )
            train_m=calc_metrics(y[tr_idx],train_p,classes)
            test_m=calc_metrics(y[te_idx],test_p,classes)

            for h in history:
                history_rows.append({"outer_fold_id":fold_id,"variant":variant_name,**h})
            for split,met in [("train",train_m),("outer_test",test_m)]:
                tt_rows.append({"outer_fold_id":fold_id,"variant":variant_name,"split":split,**met})
            outer_rows.append({"outer_fold_id":fold_id,"variant":variant_name,**test_m})

            if variant_name=="GraphMLP_full":
                for i,gi in enumerate(te_idx):
                    row={
                        "outer_fold_id":fold_id,"AOI_ID":ids[gi],
                        "true_label":classes[y[gi]],
                        "pred_label":classes[int(test_p[i].argmax())]
                    }
                    for ci,cname in enumerate(classes):
                        row[f"proba_{cname}"]=float(test_p[i,ci])
                    pred_rows.append(row)

            pd.DataFrame(history_rows).to_csv(hist_path,index=False)
            pd.DataFrame(tt_rows).to_csv(tt_path,index=False)
            pd.DataFrame(outer_rows).to_csv(outer_path,index=False)
            pd.DataFrame(pred_rows).to_csv(pred_path,index=False)

    history_df=pd.DataFrame(history_rows)
    tt_df=pd.DataFrame(tt_rows)
    outer_df=pd.DataFrame(outer_rows)
    pred_df=pd.DataFrame(pred_rows)

    metric_cols=["accuracy","macro_precision","macro_recall","macro_f1",
                 "balanced_accuracy","macro_auroc_ovr","macro_auprc_ovr","log_loss"]
    summary=[]
    for variant,g in outer_df.groupby("variant"):
        row={"variant":variant,"n_outer_folds":len(g)}
        for m in metric_cols:
            row[f"{m}_mean"]=g[m].mean()
            row[f"{m}_std"]=g[m].std(ddof=1)
        summary.append(row)
    ablation=pd.DataFrame(summary).sort_values(
        ["macro_auroc_ovr_mean","macro_f1_mean","balanced_accuracy_mean"],
        ascending=False
    )

    y_true=np.array([classes.index(v) for v in pred_df["true_label"]])
    y_pred=np.array([classes.index(v) for v in pred_df["pred_label"]])
    cm=confusion_matrix(y_true,y_pred,labels=np.arange(len(classes)))

    history_df.to_csv(out/"GraphMLP_training_history.csv",index=False)
    tt_df.to_csv(out/"GraphMLP_train_test_metrics.csv",index=False)
    outer_df.to_csv(out/"GraphMLP_outer_fold_metrics.csv",index=False)
    ablation.to_csv(out/"GraphMLP_ablation_summary.csv",index=False)
    pred_df.to_csv(out/"GraphMLP_predictions.csv",index=False)
    pd.DataFrame(cm,index=[f"True_{c}" for c in classes],
                 columns=[f"Pred_{c}" for c in classes]).to_csv(out/"GraphMLP_confusion_matrix.csv")

    with open(out/"run_settings_resume_fast.json","w",encoding="utf-8") as f:
        json.dump({
            "device":str(device),"outer_cv":"5-fold x 10 repeats",
            "n_AOI":len(y),"n_expression_features":len(features),
            "same_model_hyperparameters":hp,
            "resume_from_existing_partial_files":True,
            "metric_logging_interval_epochs":10,
            "note":"Completed fold/variant results were retained; missing work was continued."
        },f,ensure_ascii=False,indent=2)

    with open(out/"final_report.txt","w",encoding="utf-8") as f:
        f.write("RESUMED FAST GRAPHMLP DIAGNOSTICS COMPLETE\n")
        f.write("="*80+"\n")
        f.write(f"Device: {device}\n")
        f.write("Outer CV: 5-fold x 10 repeats\n\n")
        f.write(ablation.to_string(index=False))
        f.write("\n\nTraining metrics are auxiliary; outer-test metrics remain primary.\n")

    print("Completed all missing fold/variant combinations.")


if __name__=="__main__":
    main()
