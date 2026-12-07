"""Evaluate mathematical implementations using held-out data and library references."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.preprocessing import StandardScaler,PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error,r2_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
from sklearn.dummy import DummyClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statistical_learning import least_squares,gaussian_map,design,PooledGaussian
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"Diabetes.csv"
FEATURES=["Chol","TG","HDL","LDL"]
def run():
    raw=pd.read_csv(SOURCE)
    # No identifier or BMI target is used as a regression input.
    f=raw[FEATURES+["BMI","Diagnosis"]].apply(pd.to_numeric,errors="coerce").replace([np.inf,-np.inf],np.nan)
    f=f.dropna().drop_duplicates().reset_index(drop=True)
    tr,te=train_test_split(np.arange(len(f)),test_size=.25,random_state=42,stratify=f.Diagnosis)
    x=f[FEATURES].to_numpy();y=f.BMI.to_numpy();labels=f.Diagnosis.to_numpy()
    scaler=StandardScaler().fit(x[tr]);xt=scaler.transform(x[tr]);xe=scaler.transform(x[te])
    poly=PolynomialFeatures(2,include_bias=False).fit(xt);pt=poly.transform(xt);pe=poly.transform(xe)
    pred={"mean":np.full(len(te),y[tr].mean()),"least_squares":design(xe)@least_squares(xt,y[tr]),"quadratic":design(pe)@least_squares(pt,y[tr]),"gaussian_map":design(pe)@gaussian_map(pt,y[tr],10)}
    ref=LinearRegression().fit(xt,y[tr]).predict(xe);rref=Ridge(alpha=10).fit(pt,y[tr]).predict(pe)
    np.testing.assert_allclose(pred["least_squares"],ref,atol=1e-8);np.testing.assert_allclose(pred["gaussian_map"],rref,atol=1e-8)
    reg={k:{"mae":float(mean_absolute_error(y[te],p)),"r2":float(r2_score(y[te],p))} for k,p in pred.items()}
    baseline=DummyClassifier(strategy="most_frequent").fit(xt,labels[tr]);m=PooledGaussian(.1).fit(xt,labels[tr])
    cp=m.predict(xe);classes=sorted(np.unique(labels))
    cls={"majority":classification_report(labels[te],baseline.predict(xe),output_dict=True,zero_division=0),"pooled_gaussian":classification_report(labels[te],cp,output_dict=True,zero_division=0)}
    out=ROOT/"results";out.mkdir(exist_ok=True)
    report={"source_rows":len(raw),"usable_rows":len(f),"train_rows":len(tr),"test_rows":len(te),"regression":reg,"classification":cls,"reference_max_error":{"least_squares":float(abs(pred["least_squares"]-ref).max()),"gaussian_map":float(abs(pred["gaussian_map"]-rref).max())},"covariance_condition_number":float(np.linalg.cond(m.cov)),"source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True);ax.barh(list(reg),[v["mae"] for v in reg.values()],color="#294e7a");ax.set(title="Held-out regression errors",xlabel="MAE in BMI units");fig.savefig(out/"regression_errors.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,5),constrained_layout=True);ConfusionMatrixDisplay(confusion_matrix(labels[te],cp,labels=classes),display_labels=classes).plot(ax=ax,cmap="Blues",colorbar=False);ax.set_title("Numerical class-label evaluation");fig.savefig(out/"classification.png",dpi=160);plt.close(fig)
    print(json.dumps(report,indent=2,allow_nan=False))
    from estimator_stability import run_stability
    run_stability(x,y,labels,tr,te,out)
if __name__=="__main__":run()
