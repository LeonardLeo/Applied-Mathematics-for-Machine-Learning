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

## Verified numerical evaluation

The [validated execution](https://github.com/LeonardLeo/Applied-Mathematics-for-Machine-Learning/actions/runs/47789020081) passed four tests. Of 1,999 supplied records, 1,946 remained after selecting complete, distinct experimental rows; 487 were held out.

| Regression | Held-out MAE | Held-out R² |
| --- | ---: | ---: |
| Mean | 4.277 | −0.0013 |
| Least squares | 3.809 | 0.1003 |
| Quadratic | 3.527 | 0.2043 |
| Gaussian MAP | 3.528 | 0.2049 |

Least-squares predictions agreed with scikit-learn to within 3.55 × 10⁻¹⁴, and Gaussian MAP predictions agreed with ridge regression to within 6.47 × 10⁻¹³. The covariance condition number was 4.79.

| Numerical classification | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Majority baseline | 0.6715 | 0.4017 |
| Pooled Gaussian | 0.7392 | 0.6459 |

The results demonstrate numerical consistency and modest predictive signal; they do not establish clinical usefulness or external validity. The original dataset has no established patient grouping in this evaluation, so distinct rows may still describe related observations.

## Generated figures

![regression errors](docs/figures/regression_errors.jpg)

![classification](docs/figures/classification.jpg)
