"""Controlled conditioning experiments and training-only regularisation selection."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import mean_absolute_error, f1_score
from sklearn.linear_model import Ridge, LinearRegression
import matplotlib.pyplot as plt
from statistical_learning import design, least_squares, gaussian_map, PooledGaussian

ALPHAS=(0.,.01,.1,1.,10.,100.,1000.)
SHRINKAGES=(0.,.01,.05,.1,.25,.5,.75,1.)
INK="#252422"; PAPER="#f8f6f0"; RED="#a53730"; BLUE="#294e7a"

def conditioning():
    """Compare SVD and normal equations on known near-collinear designs."""
    rng=np.random.default_rng(17)
    u=rng.normal(size=120);v=rng.normal(size=120)
    beta=np.array([.5,2.,-1.])
    rows=[]
    for eps in (1.,.1,.01,1e-3,1e-4,1e-5,1e-6,1e-7,1e-8,1e-9):
        x=np.column_stack([u,u+eps*v]);a=design(x);y=a@beta
        svd=least_squares(x,y)
        try: normal=np.linalg.solve(a.T@a,a.T@y)
        except np.linalg.LinAlgError: normal=None
        rows.append({"epsilon":eps,"condition_design":float(np.linalg.cond(a)),
            "condition_gram":float(np.linalg.cond(a.T@a)),
            "svd_error":float(np.linalg.norm(svd-beta)),
            "normal_error":float(np.linalg.norm(normal-beta)) if normal is not None and np.isfinite(normal).all() else None})
    return rows

def bias_variance(repeats=100):
    """Estimate slope bias and variance across independent training noise draws."""
    rng=np.random.default_rng(52)
    u=rng.normal(size=80);v=rng.normal(size=80)
    x=np.column_stack([u,u+.035*v]);a=design(x);beta=np.array([.5,2.,-1.])
    xt=rng.normal(size=(400,2));xt[:,1]=xt[:,0]+.035*xt[:,1]
    at=design(xt);truth=at@beta
    noise=rng.normal(scale=.5,size=(repeats,len(x)))
    rows=[]
    for alpha in ALPHAS:
        estimates=np.array([gaussian_map(x,a@beta+e,alpha) for e in noise])
        predictions=estimates@at.T
        avg=estimates.mean(axis=0)
        bias2=float(np.sum((avg[1:]-beta[1:])**2))
        variance=float(np.var(estimates[:,1:],axis=0).sum())
        coefficient_mse=float(np.mean(np.sum((estimates[:,1:]-beta[1:])**2,axis=1)))
        pred_bias2=float(np.mean((predictions.mean(axis=0)-truth)**2))
        pred_variance=float(np.var(predictions,axis=0).mean())
        pred_mse=float(np.mean((predictions-truth)**2))
        np.testing.assert_allclose(coefficient_mse,bias2+variance,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(pred_mse,pred_bias2+pred_variance,rtol=1e-10,atol=1e-12)
        rows.append({"alpha":alpha,"slope_bias_squared":bias2,"slope_variance":variance,
            "slope_mse":coefficient_mse,"prediction_bias_squared":pred_bias2,
            "prediction_variance":pred_variance,"prediction_mse":pred_mse})
    return rows

def covariance_experiment():
    """Fixed synthetic train/test designs with class signal in a low-variance direction."""
    rng=np.random.default_rng(91)
    def sample(n):
        labels=np.repeat([0,1],n//2)
        u=rng.normal(size=n)
        v=rng.normal(loc=2*labels-1,scale=.7,size=n)
        return np.column_stack([u,u+.001*v]),labels
    x,y=sample(400);xt,yt=sample(2000)
    rows=[]
    for s in SHRINKAGES:
        m=PooledGaussian(s).fit(x,y)
        rows.append({"shrinkage":s,"condition":float(np.linalg.cond(m.cov)),
            "test_macro_f1":float(f1_score(yt,m.predict(xt),average="macro")),
            "min_eigenvalue":float(np.linalg.eigvalsh(m.cov).min())})
    return rows

def choose_parameters(x,y,labels):
    """Select from fixed grids using only the training partition."""
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    reg={a:[] for a in ALPHAS};cls={s:[] for s in SHRINKAGES}
    for tr,va in cv.split(x,labels):
        scaler=StandardScaler().fit(x[tr]);a=scaler.transform(x[tr]);b=scaler.transform(x[va])
        poly=PolynomialFeatures(2,include_bias=False).fit(a);p=poly.transform(a);q=poly.transform(b)
        for alpha in ALPHAS:
            pred=design(q)@gaussian_map(p,y[tr],alpha)
            reg[alpha].append(float(mean_absolute_error(y[va],pred)))
        for s in SHRINKAGES:
            m=PooledGaussian(s).fit(a,labels[tr])
            cls[s].append(float(f1_score(labels[va],m.predict(b),average="macro",zero_division=0)))
    reg_rows=[{"alpha":a,"fold_mae":v,"mean_mae":float(np.mean(v)),"sd_mae":float(np.std(v,ddof=1))} for a,v in reg.items()]
    cls_rows=[{"shrinkage":s,"fold_f1":v,"mean_f1":float(np.mean(v)),"sd_f1":float(np.std(v,ddof=1))} for s,v in cls.items()]
    return reg_rows,cls_rows,min(reg_rows,key=lambda r:r["mean_mae"])["alpha"],max(cls_rows,key=lambda r:r["mean_f1"])["shrinkage"]

def render(cond,bias,reg,cls,cov,out):
    fig,axs=plt.subplots(1,2,figsize=(13,6.8),facecolor=PAPER)
    fig.subplots_adjust(left=.10,right=.95,top=.72,bottom=.23,wspace=.32)
    fig.text(.07,.94,"ESTIMATOR LAB  /  CONTROLLED EXPERIMENTS",fontsize=11,weight="bold",color=RED)
    fig.text(.07,.86,"When the equations become ill-conditioned",fontsize=25,weight="bold",color=INK)
    fig.text(.07,.81,"Known coefficients, controlled collinearity and repeated noise draws",fontsize=12,color=INK)
    ax=axs[0];ax.set_facecolor(PAPER)
    x=[r["condition_design"] for r in cond]
    ax.plot(x,[max(r["svd_error"],1e-17) for r in cond],marker="o",color=BLUE,label="SVD least squares")
    ax.plot(x,[max(r["normal_error"],1e-17) if r["normal_error"] is not None else np.nan for r in cond],marker="s",color=RED,label="Normal equations")
    ax.set(xscale="log",yscale="log",xlabel="Condition number of design matrix",ylabel="Coefficient error (L2)")
    ax.set_title("01  Numerical error without noise",loc="left",weight="bold",color=INK)
    ax.legend(frameon=False,fontsize=9,loc="upper left")
    ax=axs[1];ax.set_facecolor(PAPER)
    a=np.arange(len(bias))
    for key,label,col,style in [("slope_bias_squared","Squared slope bias",RED,"--"),("slope_variance","Slope variance",BLUE,"-"),("slope_mse","Total slope MSE",INK,"-")]:
        ax.plot(a,[max(r[key],1e-12) for r in bias],marker="o",color=col,ls=style,label=label)
    ax.set(yscale="log",xlabel="Gaussian prior penalty (alpha)",ylabel="Squared coefficient error")
    ax.set_xticks(a,[f'{r["alpha"]:g}' for r in bias])
    ax.set_title("02  Bias and variance under noise",loc="left",weight="bold",color=INK)
    ax.legend(frameon=False,fontsize=9)
    for ax in axs:ax.grid(alpha=.18);ax.spines[["top","right"]].set_visible(False)
    fig.text(.07,.09,"Left: noiseless synthetic design; missing normal-equation points indicate a failed solve.\nRight: 100 independent training-noise draws on a fixed synthetic design; slope errors exclude the intercept.",fontsize=10,color=INK)
    fig.savefig(out/"estimator_conditioning.png",dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(13,6.5),facecolor="white")
    fig.subplots_adjust(left=.10,right=.95,top=.70,bottom=.23,wspace=.32)
    fig.text(.07,.94,"MODEL SELECTION  /  TRAINING PARTITION ONLY",fontsize=11,color=RED,weight="bold")
    fig.text(.07,.86,"Choosing regularisation before the test",fontsize=25,color=INK,weight="bold")
    fig.text(.07,.81,"Five stratified folds; preprocessing fitted separately within each fold",fontsize=12,color=INK)
    ax=axs[0];xs=np.arange(len(reg));mean=[r["mean_mae"] for r in reg];sd=[r["sd_mae"] for r in reg];best=int(np.argmin(mean))
    ax.errorbar(xs,mean,yerr=sd,marker="o",color=BLUE,capsize=3);ax.scatter(best,mean[best],s=120,facecolors="none",edgecolors=RED,lw=2,zorder=4)
    ax.set_xticks(xs,[f'{r["alpha"]:g}' for r in reg]);ax.set(xlabel="Gaussian prior penalty (alpha)",ylabel="Mean validation MAE")
    ax.set_title("03  Quadratic regression",loc="left",color=INK,weight="bold")
    ax=axs[1];xs=np.arange(len(cls));mean=[r["mean_f1"] for r in cls];sd=[r["sd_f1"] for r in cls];best=int(np.argmax(mean))
    ax.errorbar(xs,mean,yerr=sd,marker="o",color=BLUE,capsize=3);ax.scatter(best,mean[best],s=120,facecolors="none",edgecolors=RED,lw=2,zorder=4)
    ax.set_xticks(xs,[f'{r["shrinkage"]:g}' for r in cls]);ax.set(xlabel="Covariance shrinkage",ylabel="Mean validation macro F1")
    ax.set_title("04  Pooled Gaussian classification",loc="left",color=INK,weight="bold")
    for ax in axs:ax.grid(alpha=.18);ax.spines[["top","right"]].set_visible(False)
    fig.text(.07,.09,"Circles indicate the selected grid values. Error bars are fold standard deviations, not confidence intervals.\nThe historical numerical dataset is used for mathematical evaluation, not clinical prediction.",fontsize=10,color=INK)
    fig.savefig(out/"regularisation_selection.png",dpi=160);plt.close(fig)

    fig=plt.figure(figsize=(11.5,5.5),facecolor=PAPER)
    fig.text(.07,.92,"COVARIANCE LAB  /  SYNTHETIC CLASSIFICATION",fontsize=11,weight="bold",color=RED)
    fig.text(.07,.83,"A stable covariance can lose a useful signal",fontsize=23,weight="bold",color=INK)
    fig.text(.07,.77,"Class information is deliberately placed in the low-variance direction of two correlated features.",fontsize=11,color=INK)
    ax=fig.add_axes([.10,.25,.80,.40],facecolor=PAPER)
    ax2=ax.twinx();xs=np.arange(len(cov))
    ax.plot(xs,[r["condition"] for r in cov],color=BLUE,marker="o",lw=2,label="Covariance condition")
    ax2.plot(xs,[r["test_macro_f1"] for r in cov],color=RED,marker="s",lw=2,label="Held-out macro F1")
    ax.set(yscale="log",xlabel="Covariance shrinkage",ylabel="Covariance condition number")
    ax2.set(ylabel="Held-out macro F1",ylim=(0,1.05))
    ax.set_xticks(xs,[f'{r["shrinkage"]:g}' for r in cov])
    ax.tick_params(axis="y",colors=BLUE);ax.yaxis.label.set_color(BLUE)
    ax2.tick_params(axis="y",colors=RED);ax2.yaxis.label.set_color(RED)
    ax.grid(axis="y",alpha=.2);ax.spines["top"].set_visible(False);ax2.spines["top"].set_visible(False)
    fig.text(.07,.08,"400 training and 2,000 independent test observations. Fixed synthetic design, not clinical data.\nZero shrinkage retains the classifier's small numerical diagonal stabiliser.",fontsize=10,color=INK)
    fig.savefig(out/"covariance_tradeoff.png",dpi=160);plt.close(fig)

def run_stability(x,y,labels,tr,te,out):
    cond=conditioning();bias=bias_variance();cov=covariance_experiment()
    reg,cls,alpha,shrinkage=choose_parameters(x[tr],y[tr],labels[tr])
    scaler=StandardScaler().fit(x[tr]);a=scaler.transform(x[tr]);b=scaler.transform(x[te])
    poly=PolynomialFeatures(2,include_bias=False).fit(a);p=poly.transform(a);q=poly.transform(b)
    pred=design(q)@gaussian_map(p,y[tr],alpha)
    ref=Ridge(alpha=alpha).fit(p,y[tr]).predict(q) if alpha>0 else LinearRegression().fit(p,y[tr]).predict(q)
    np.testing.assert_allclose(pred,ref,atol=1e-8)
    m=PooledGaussian(shrinkage).fit(a,labels[tr])
    result={"conditioning":cond,"bias_variance":bias,"covariance_experiment":cov,"regression_cv":reg,"classification_cv":cls,
        "selected_alpha":alpha,"selected_shrinkage":shrinkage,
        "test_mae":float(mean_absolute_error(y[te],pred)),
        "test_macro_f1":float(f1_score(labels[te],m.predict(b),average="macro")),
        "selected_covariance_condition":float(np.linalg.cond(m.cov)),
        "reference_error":float(np.max(np.abs(pred-ref)))}
    for name,rows in [("conditioning",cond),("bias_variance",bias),("covariance_experiment",cov),("regression_cv",reg),("classification_cv",cls)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    (out/"stability_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("STABILITY_SUMMARY "+json.dumps(result,allow_nan=False),flush=True)
    render(cond,bias,reg,cls,cov,out)
