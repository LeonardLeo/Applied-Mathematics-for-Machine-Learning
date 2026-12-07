# Applied Mathematics for Machine Learning

Mathematical implementations of ordinary least squares, nonlinear polynomial regression, maximum-a-posteriori estimation under a Gaussian prior and pooled-covariance Gaussian classification.

## Numerical methods

Least squares is solved using the SVD-based NumPy least-squares solver rather than explicitly inverting a normal equation. The Gaussian-prior MAP estimator uses an augmented least-squares system with an unpenalised intercept; the ratio of noise variance to prior variance corresponds to the ridge penalty. The classification experiment uses empirical class priors, pooled within-class covariance, shrinkage towards a scaled identity matrix and Cholesky solves instead of explicit covariance inversion.

The experiments compare regression predictions against scikit-learn references and evaluate the numerical class labels on a stratified held-out partition. Scaling and polynomial expansion are fitted on training data only. The four lipid measurements are used as numerical predictors; BMI is the regression target. The numerical diagnosis labels are used for a separate classification illustration. This is not a clinical model or medical assessment.

## Reproduce

```bash
pip install -r requirements-analysis.txt
python -m unittest -v test_statistical_learning
python numerical_experiments.py
```

Results contain aggregate error measures, class-level metrics, numerical reference discrepancies, covariance conditioning and charts. No individual records are exported. The supplied data's redistribution rights and external generalisability are not established.
