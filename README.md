# Mathematics and Statistics for Data Analysis – Coursework 2

An applied modelling exercise from the MSc Applied Data Science programme at the University of Buckingham. The project implements regression, distance-based classification and clustering methods, with explicit calculations of model parameters and error measures.

## Regression

The original [coursework script](coursework2.py) uses cholesterol-related measurements (Chol, TG, HDL and LDL) to model BMI in the supplied `Diabetes.csv`. It compares linear least squares with a nonlinear feature map, examines empirical risk and evaluates predictions on a held-out portion. A further exercise investigates a maximum-a-posteriori parameter estimate under a Gaussian prior.

## Classification and distance calculations

The second part uses the original numerical diagnosis labels in a mathematical classification exercise. It identifies distant reference points, partitions samples by distance, estimates empirical means and covariance matrices, and examines Mahalanobis distances. A regression-based classifier is also compared using classification metrics. The retained coursework includes large generated pairwise-distance matrices.

## Structure

- `coursework2.py` and `coursework_2.py`: historical solution variants.
- `coursework_functions.py`, `functions_coursework.py`, `useful_functions.py`: original supporting functions.
- `Diabetes.csv`: supplied exercise dataset.
- `generated_data/`: stored distance calculations.
- Reports, diagrams and the original generated-data archive: submitted academic material.

## Reproduction

The scripts use NumPy, pandas and scikit-learn. They were written as a sequential coursework solution, rather than an installable package. A maintained implementation should separate the experiments, validate covariance conditioning, avoid materialising large matrices unnecessarily, and verify mathematical results against numerical library reference implementations. The historical outputs have not been freshly reproduced here.

The dataset and diagnosis task are used for mathematical teaching and evaluation; the code is not a medical diagnosis system.
