# Applied Mathematics for Machine Learning

Two regression methods can produce almost identical predictions and very different estimates of the underlying coefficients. This becomes particularly important when features are strongly correlated. The experiments here examine how numerical solvers, Gaussian priors and covariance estimation affect the reliability of statistical learning methods.

## Least squares and numerical conditioning

![Coefficient recovery errors and the bias-variance trade-off](docs/figures/estimator-conditioning.jpg)

Ordinary least squares minimises the squared residual norm. Forming the normal equations squares the spectral condition number of a full-column-rank design matrix in exact arithmetic. In floating-point arithmetic the Gram matrix can become numerically singular even when the original design is still usable.

To examine this, I generated a noiseless design with two increasingly collinear features and known coefficients. I compared the normal-equation solution with NumPy's SVD-based least-squares solver.

| Design condition number | SVD coefficient error (L2) | Normal-equation error (L2) |
| ---: | ---: | ---: |
| 2.84 | 1.82e-15 | 1.98e-15 |
| 2.25e4 | 7.82e-14 | 2.67e-7 |
| 2.25e6 | 2.71e-11 | 5.04e-3 |
| 2.25e8 | 3.53e-9 | 6.05 |
| 2.25e9 | 4.29e-9 | Solve failed |

These are results from a controlled synthetic experiment. The magnitude of numerical errors depends on the design and floating-point environment.

## Gaussian priors and regularisation

The Gaussian-prior maximum-a-posteriori (MAP) estimator uses the objective

```text
||y - Xb||² + alpha ||b_slopes||²
```

where the intercept is unpenalised and alpha is the ratio of noise variance to slope-prior variance. The implementation solves an augmented least-squares system instead of explicitly inverting a matrix.

Across 100 independent training-noise draws on a fixed synthetic design, I estimated slope bias, slope variance and prediction error against the known noise-free function.

| Penalty | Squared slope bias | Slope variance | Slope MSE | Prediction MSE |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0011 | 4.5618 | 4.5629 | 0.01006 |
| 0.1 | 2.0137 | 0.5182 | 2.5319 | 0.00882 |
| 1 | 4.0856 | 0.0125 | 4.0981 | 0.00992 |
| 10 | 4.4619 | 0.0017 | 4.4636 | 0.01628 |
| 1000 | 4.8934 | 0.0000 | 4.8935 | 0.81654 |

A penalty of 0.1 gives the lowest slope and prediction MSE on this grid. Stronger regularisation reduces variance further but introduces substantial bias. The code verifies the empirical bias-variance decomposition for both coefficient and prediction errors.

## Pooled Gaussian classification

![Covariance conditioning and held-out macro F1 in a controlled synthetic classification task](docs/figures/covariance-tradeoff.jpg)

The classifier estimates empirical class priors and a common within-class covariance. It shrinks that covariance towards a scaled identity matrix and adds a small diagonal numerical stabiliser. Gaussian scores use Cholesky solves rather than an explicit inverse.

The synthetic classification experiment uses 400 training and 2,000 independent test observations. The class signal is placed deliberately in the low-variance direction of two strongly correlated features.

| Shrinkage | Covariance condition number | Test macro F1 |
| ---: | ---: | ---: |
| 0 | 8.362e+6 | 0.9135 |
| 0.01 | 199.0 | 0.5110 |
| 0.1 | 19.00 | 0.5095 |
| 1 | 1.000 | 0.5095 |

Although the covariance becomes much better conditioned, classification performance falls because shrinkage suppresses the direction containing the discriminating information. This is a deliberately constructed example, not a general argument against regularisation.

## Evaluation on the supplied numerical dataset

![Training-fold regularisation comparisons](docs/figures/regularisation-selection.jpg)

The supplied dataset contains 1,999 records. After selecting complete, distinct experimental rows, 1,946 remained, of which 487 were reserved for testing. Four lipid measurements are the numerical inputs; BMI is the regression target and the recorded diagnosis labels are used for a separate mathematical classification illustration. These experiments are not clinical predictions.

Five stratified training folds are used to select the quadratic regression penalty by mean absolute error and the covariance shrinkage by macro F1. Scaling and polynomial expansion are fitted separately within each fold. The test partition is not used to select parameters.

| Quantity | Result |
| --- | ---: |
| Selected regression penalty | 0 |
| Mean training-fold validation MAE | 3.5562 |
| Held-out regression MAE | 3.5265 |
| Selected covariance shrinkage | 0 |
| Mean training-fold macro F1 | 0.6328 |
| Held-out classification macro F1 | 0.6497 |
| Selected covariance condition number | 6.283 |

Zero and 0.01 shrinkage have identical mean fold scores; the smaller grid value is chosen. Regression penalties from zero to ten produce very similar validation errors. There is no meaningful evidence here that adding regularisation improves these particular models.

The selected regression predictions agree with scikit-learn's linear regression on the same quadratic features to within 5.33e-13. The tests also compare positive-penalty MAP predictions with ridge regression and Gaussian scores with a direct inverse-covariance reference.

## Reproduce the experiments

Using Python 3.11:

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest -v test_statistical_learning
python numerical_experiments.py
```

| File | Purpose |
| --- | --- |
| `statistical_learning.py` | Least squares, Gaussian MAP and pooled Gaussian classifier |
| `estimator_stability.py` | Controlled numerical experiments and training-fold selection |
| `numerical_experiments.py` | Evaluation and output generation |
| `test_statistical_learning.py` | Numerical reference checks and input validation |
| [Recorded stability summary](docs/stability-summary.json) | Full numerical results |

The scripts produce aggregate JSON and CSV results and figures under `results/`. The controlled experiments use fixed random seeds. No individual source records are exported by the evaluation. The historical dataset's redistribution rights and patient grouping are not established, so distinct experimental rows do not guarantee independent patients or external validity.

The original coursework scripts and mathematical solutions are retained in the repository.
