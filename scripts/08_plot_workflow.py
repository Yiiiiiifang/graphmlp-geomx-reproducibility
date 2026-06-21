from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "figures" / "figure1_corrected.png"


def box(ax, x, y, w, h, face, edge, radius=.018, lw=1.4):
    p = FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0.008,rounding_size={radius}",
                       facecolor=face,edgecolor=edge,linewidth=lw)
    ax.add_patch(p); return p


def txt(ax, x, y, s, size=10, weight="normal", color="#1d232b", ha="left", va="top", style="normal"):
    ax.text(x,y,s,fontsize=size,fontweight=weight,color=color,ha=ha,va=va,fontstyle=style,
            family="Arial",linespacing=1.18)


def arrow(ax, x1,y1,x2,y2,color="#174f78"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=16,
                                 linewidth=1.7,color=color))


def mini_graph(ax, cx, cy, scale=.035):
    pts=np.array([[-1,-.5],[-.8,.6],[-.2,.15],[.15,.8],[.55,.25],[.95,.65],[.8,-.55],[.2,-.8]])*scale
    edges=[(0,1),(0,2),(0,7),(1,2),(1,3),(2,3),(2,4),(2,7),(3,4),(3,5),(4,5),(4,6),(4,7),(5,6),(6,7)]
    for a,b in edges: ax.plot([cx+pts[a,0],cx+pts[b,0]],[cy+pts[a,1],cy+pts[b,1]],color="#637465",lw=1)
    for px,py in pts: ax.add_patch(Circle((cx+px,cy+py),scale*.14,facecolor="#78936a",edgecolor="#26382b",lw=.8))


def main():
    plt.rcParams["font.family"]="Arial"
    fig=plt.figure(figsize=(16,10.67),dpi=160,facecolor="white")
    ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
    txt(ax,.5,.982,"AOI-Level Human Lung Spatial Transcriptomics Analysis Workflow",24,"bold",ha="center")
    txt(ax,.5,.946,"Leakage-Prevented Features, Repeated Outer Cross-Validation, and Ablation Analysis",15,style="italic",ha="center",color="#30343a")
    cols=[(.015,.055,.305,.855,"#fffaf2","#cb7a21"),(.335,.055,.325,.855,"#f1fbfe","#3e82a7"),(.675,.055,.31,.855,"#fbfcf7","#59734b")]
    for x,y,w,h,f,e in cols: box(ax,x,y,w,h,f,e,.014,1.2)

    # Panel A
    x=.028; txt(ax,x,.895,"A",17,"bold",color="white",ha="center",va="center"); ax.add_patch(Circle((x,.895),.018,facecolor="black"))
    txt(ax,.055,.905,"Dataset & Feature Construction",16,"bold",color="#a52c16")
    txt(ax,.035,.865,"1. Dataset overview",12,"bold",color="#a52c16")
    box(ax,.04,.735,.265,.115,"#fff4e6","#e2ad75",.01,1)
    txt(ax,.055,.835,"GSE209537 human lung GeoMx DSP",11,"bold")
    txt(ax,.055,.807,"60 AOIs: 47 COVID-19 | 8 H1N1 | 5 Normal",10)
    txt(ax,.055,.777,"One AOI = one spatial tissue-region unit",10)
    txt(ax,.055,.749,"1,852 gene-expression features per AOI",10)
    txt(ax,.035,.705,"2. Leakage-prevention filter",12,"bold",color="#a52c16")
    box(ax,.04,.585,.265,.105,"#fff","#d89178",.01,1)
    txt(ax,.055,.675,"Excluded from all model inputs and graphs",10,"bold")
    txt(ax,.055,.648,"SlideName | ScanLabel | infection probability",9.5)
    txt(ax,.055,.622,"disease label | AOI/ROI/segment identifiers",9.5)
    txt(ax,.055,.596,"coordinates and quality-control metadata",9.5)
    txt(ax,.035,.555,"3. Fold-internal predictive features",12,"bold",color="#a52c16")
    box(ax,.04,.445,.265,.095,"#fff","#d89178",.01,1)
    txt(ax,.055,.525,"Training fold only",10,"bold")
    txt(ax,.055,.500,"log2(x+1) -> standardization -> PCA (25 PCs)",9.5)
    txt(ax,.055,.474,"Apply fitted scaler/PCA to held-out AOIs",9.5)
    txt(ax,.035,.415,"4. Pathway analysis",12,"bold",color="#a52c16")
    box(ax,.04,.245,.265,.15,"#fff","#d89178",.01,1)
    txt(ax,.055,.380,"Biological interpretation and auxiliary analyses",10,"bold")
    paths=["Type I interferon  |  Inflammation","Chemokine signaling  |  Antiviral response","Macrophage/T-cell activation  |  Tissue remodeling"]
    for i,s in enumerate(paths): txt(ax,.055,.350-i*.033,s,9.2)
    txt(ax,.055,.264,"Not used to construct the final GraphMLP graph",9.5,"bold",color="#9d2c20")
    box(ax,.04,.085,.265,.13,"#fff1e8","#d89178",.01,1)
    txt(ax,.172,.195,"Leakage control",11,"bold",ha="center",color="#a52c16")
    txt(ax,.172,.165,"Every predictive transformation is fitted",9.5,ha="center")
    txt(ax,.172,.139,"within the outer-training fold only.",9.5,ha="center")
    txt(ax,.172,.112,"Held-out data never select features or graphs.",9.5,ha="center")

    # Panel B
    ax.add_patch(Circle((.353,.895),.018,facecolor="black")); txt(ax,.353,.895,"B",17,"bold",color="white",ha="center",va="center")
    txt(ax,.385,.905,"Modeling & Repeated Outer Cross-Validation",15,"bold",color="#103f67")
    box(ax,.35,.775,.295,.085,"#dff1fa","#4d83a2",.012,1.1)
    txt(ax,.497,.845,"Repeated stratified outer evaluation",13,"bold",ha="center")
    txt(ax,.497,.814,"5 folds x 10 repeats = 50 outer folds",12,"bold",ha="center",color="#103f67")
    txt(ax,.382,.788,"Outer train: 48 AOIs",10,"bold"); txt(ax,.552,.788,"Hold-out test: 12 AOIs",10,"bold")
    arrow(ax,.497,.774,.497,.735)
    box(ax,.35,.515,.295,.205,"#fff","#4d83a2",.012,1.1)
    txt(ax,.497,.700,"Prespecified GraphMLP configuration",13,"bold",ha="center")
    left=["PCA components = 25","k = 8","hidden units = 8","dropout = 0.1"]
    right=["learning rate = 0.01","weight decay = 1e-6","weighted cross-entropy","early stopping patience = 40"]
    for i,s in enumerate(left): txt(ax,.372,.665-i*.034,s,10)
    for i,s in enumerate(right): txt(ax,.515,.665-i*.034,s,10)
    txt(ax,.497,.535,"No inner tuning or adaptive graph-scale claim in the final diagnostic run",9,"bold",ha="center",color="#9d2c20")
    arrow(ax,.497,.510,.497,.472)
    box(ax,.35,.275,.295,.18,"#eef7fb","#4d83a2",.012,1.1)
    txt(ax,.497,.438,"GraphMLP training with fixed k = 8",13,"bold",ha="center")
    mini_graph(ax,.405,.355,.045); txt(ax,.405,.296,"Training graph",10,"bold",ha="center")
    txt(ax,.405,.278,"training AOIs only",9,ha="center")
    arrow(ax,.453,.355,.535,.355)
    for dx,dy in [(0,0),(.025,.028),(.035,-.028),(-.02,-.035)]: ax.add_patch(Circle((.575+dx,.355+dy),.009,facecolor="#c4d5eb",edgecolor="#46596f"))
    txt(ax,.575,.296,"Held-out AOIs",10,"bold",ha="center")
    txt(ax,.575,.278,"connect to training only",9,ha="center")
    txt(ax,.497,.245,"No test-test edges; no held-out information sharing",10,"bold",ha="center",color="#103f67")
    box(ax,.35,.085,.295,.13,"#dff1fa","#4d83a2",.012,1.1)
    txt(ax,.497,.195,"Outer-fold prediction and aggregation",11,"bold",ha="center")
    txt(ax,.497,.163,"Record held-out predictions -> repeat across 10 splits",9.7,ha="center")
    txt(ax,.497,.132,"Aggregate metrics, variability, and confusion counts",9.7,ha="center")
    txt(ax,.497,.101,"Generalization claims use outer-test results only",9.7,"bold",ha="center")

    # Panel C
    ax.add_patch(Circle((.693,.895),.018,facecolor="black")); txt(ax,.693,.895,"C",17,"bold",color="white",ha="center",va="center")
    txt(ax,.725,.905,"GraphMLP Architecture & Evidence",16,"bold",color="#1e5d2c")
    txt(ax,.695,.865,"1. Graph-informed classifier",12,"bold",color="#1e5d2c")
    box(ax,.695,.660,.275,.185,"#fff","#76916c",.012,1.1)
    mini_graph(ax,.735,.760,.032); arrow(ax,.775,.760,.815,.760,"#285e35")
    box(ax,.815,.700,.075,.12,"#edf5e9","#285e35",.008,1)
    txt(ax,.852,.797,"GraphMLP",10,"bold",ha="center")
    txt(ax,.852,.767,"[Z || AZ]",11,"bold",ha="center",color="#285e35")
    txt(ax,.852,.737,"MLP",10,ha="center")
    arrow(ax,.895,.760,.93,.760,"#285e35")
    txt(ax,.947,.797,"COVID-19",9.5,ha="center",color="#b13b1f")
    txt(ax,.947,.765,"H1N1",9.5,ha="center",color="#275a98")
    txt(ax,.947,.733,"Normal",9.5,ha="center",color="#1f6a38")
    txt(ax,.735,.680,"Input: fold-internal GenePCA (25 PCs)",9,"bold",ha="center")
    txt(ax,.695,.630,"2. Outer-test results (mean +/- SD; 50 folds)",12,"bold",color="#1e5d2c")
    box(ax,.695,.455,.275,.155,"#fff","#76916c",.012,1.1)
    metrics=[("Accuracy","0.875 +/- 0.103"),("Macro-AUROC","0.940 +/- 0.086"),("Macro-AUPRC","0.881 +/- 0.150"),("Macro-F1","0.693 +/- 0.224"),("Balanced accuracy","0.725 +/- 0.218")]
    for i,(m,v) in enumerate(metrics): txt(ax,.71,.592-i*.027,m,9.5,"bold"); txt(ax,.955,.592-i*.027,v,9.5,ha="right")
    txt(ax,.695,.425,"3. Aggregated confusion matrix",12,"bold",color="#1e5d2c")
    mat=np.array([[445,17,8],[27,46,7],[7,9,34]])
    x0,y0=.715,.285; cw,ch=.045,.035
    labs=["COVID-19","H1N1","Normal"]
    for j,l in enumerate(labs): txt(ax,x0+j*cw+cw/2,y0+3*ch+.012,l,7.5,"bold",ha="center",va="bottom")
    for i,l in enumerate(labs): txt(ax,x0-.008,y0+(2-i)*ch+ch/2,l,7.5,"bold",ha="right",va="center")
    for i in range(3):
        for j in range(3):
            val=mat[i,j]; shade=.12+.72*val/mat.max(); ax.add_patch(Rectangle((x0+j*cw,y0+(2-i)*ch),cw,ch,facecolor=plt.cm.Greens(shade),edgecolor="#56705c",lw=.7))
            txt(ax,x0+j*cw+cw/2,y0+(2-i)*ch+ch/2,str(val),9,"bold",ha="center",va="center",color="white" if val>200 else "#1e2922")
    box(ax,.87,.270,.10,.14,"#f1f7ed","#76916c",.009,1)
    txt(ax,.92,.392,"Matched ablation",9.5,"bold",ha="center")
    txt(ax,.92,.360,"No-graph MLP",9.2,"bold",ha="center")
    txt(ax,.92,.333,"AUROC 0.955",8.7,ha="center")
    txt(ax,.92,.308,"F1 0.758",8.7,ha="center")
    txt(ax,.92,.283,"BA 0.792",8.7,ha="center")
    box(ax,.695,.085,.275,.145,"#eff7e9","#4d7a48",.012,1.4)
    txt(ax,.832,.210,"REFERENCE GRAPH MODEL: GraphMLP",13,"bold",ha="center",color="#1e5d2c")
    txt(ax,.832,.170,"Strong within-dataset performance.",10.5,"bold",ha="center")
    txt(ax,.832,.140,"Graph aggregation did not improve every metric.",10,ha="center")
    txt(ax,.832,.110,"External validation is required.",10,"bold",ha="center",color="#9d2c20")

    OUT.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT,dpi=220,bbox_inches="tight",pad_inches=.04)
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
