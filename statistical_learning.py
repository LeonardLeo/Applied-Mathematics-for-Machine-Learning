"""Numerical regression, Gaussian-prior MAP and pooled-covariance classification."""
import numpy as np

def design(x):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or len(x)==0 or x.shape[1]==0 or not np.isfinite(x).all():raise ValueError("Expected finite feature matrix")
    return np.column_stack([np.ones(len(x)),x])

def least_squares(x,y):
    a=design(x);y=np.asarray(y,dtype=float)
    if y.ndim!=1 or len(y)!=len(a) or not np.isfinite(y).all():raise ValueError("Invalid target")
    return np.linalg.lstsq(a,y,rcond=None)[0]

def gaussian_map(x,y,alpha=1.0):
    """Zero-mean Gaussian slope prior, unpenalised intercept, alpha = noise/prior variance."""
    a=design(x);y=np.asarray(y,dtype=float)
    if alpha<0 or not np.isfinite(alpha) or y.ndim!=1 or len(y)!=len(a) or not np.isfinite(y).all():raise ValueError("Invalid alpha or target")
    penalty=np.diag([0]+[np.sqrt(alpha)]*(a.shape[1]-1))
    return np.linalg.lstsq(np.vstack([a,penalty]),np.concatenate([y,np.zeros(a.shape[1])]),rcond=None)[0]

class PooledGaussian:
    """Gaussian class centroids with common shrinkage covariance and empirical priors."""
    def __init__(self,shrinkage=.1):
        if not 0<=shrinkage<=1:raise ValueError("Shrinkage must be between zero and one")
        self.shrinkage=shrinkage
    def fit(self,x,y):
        x=design(x)[:,1:];y=np.asarray(y)
        if y.ndim!=1 or len(y)!=len(x) or (y.dtype.kind in "fc" and not np.isfinite(y).all()):raise ValueError("Invalid labels")
        self.classes_,counts=np.unique(y,return_counts=True)
        if len(counts)<2 or min(counts)<2:raise ValueError("At least two samples per class required")
        self.means=np.array([x[y==c].mean(axis=0) for c in self.classes_])
        residual=np.concatenate([x[y==c]-m for c,m in zip(self.classes_,self.means)])
        cov=residual.T@residual/(len(x)-len(counts))
        target=np.trace(cov)/cov.shape[0]*np.eye(cov.shape[0])
        self.cov=(1-self.shrinkage)*cov+self.shrinkage*target
        self.cov+=1e-10*max(1,float(np.trace(cov)/cov.shape[0]))*np.eye(cov.shape[0])
        self.chol=np.linalg.cholesky(self.cov)
        self.log_prior=np.log(counts/len(y))
        return self
    def scores(self,x):
        if not hasattr(self,"chol"):raise ValueError("Fit the classifier before prediction")
        x=design(x)[:,1:]
        if x.shape[1]!=self.means.shape[1]:raise ValueError("Feature mismatch")
        return np.column_stack([-.5*np.sum(np.linalg.solve(self.chol,(x-m).T)**2,axis=0)+p for m,p in zip(self.means,self.log_prior)])
    def predict(self,x):
        scores=self.scores(x)
        return self.classes_[np.argmax(scores,axis=1)]
