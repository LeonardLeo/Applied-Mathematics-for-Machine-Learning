# -*- coding: utf-8 -*-
"""
Mathematics and Statistics for Data Analysis course work. This is the second 
course work project where we work on creating regression, classification and 
clustering models. 
"""

# Import Libraries
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, 
                             classification_report, 
                             confusion_matrix, 
                             precision_score, 
                             f1_score, 
                             recall_score,
                             mean_squared_error)
from coursework_functions import (emperical_mean,
                                  emperical_covariance,
                                  distance_label_points,
                                  distance_between_two_vectors,
                                  binary_distance_cluster,
                                  distance_between_vectors,
                                  linear_regression,
                                  linear_regression_from_mapped_features,
                                  get_emperical_risk,
                                  eda)

# Get Dataset
dataset = pd.read_csv("Diabetes.csv")

# Data Cleaning
dataset = dataset.drop("Unnamed: 0", axis = 1)

# Exploratory Data Analysis (EDA)
data_eda = eda(dataset, graphs = False)





# ---> PART A (REGRESSION)
# (A) Let the BMI (body mass index) in the data set be dependent on
# Chol, TG, HDL and LDL.

# ---> SOLUTION
X = dataset[["Chol", "TG", "HDL", "LDL"]]
y = dataset.BMI

    # (i) Consider the first 1600 rows and find parameters for the linear
# regression where we the loss function is the square of residuals.
# Provide the regression function with the computed parameters
# in the pdf file. Compute the empirical risk Rempf for the
# linear regression and provide the final value in the pdf file.

# ---> SOLUTION
# - Split the data into 1600 rows for training and the rest for testing
X_train = X[:1600]
y_train = y[:1600]
X_test = X[1600:]
y_test = y[1600:]

# - Get coefficients for the features
# NOTE: THIS GOES INTO THE PDF FILE
parameters, train_prediction, test_prediction = linear_regression(X_train, 
                                                                  X_test, 
                                                                  y_train)

# - Calculate the emperical risk (MEAN SQUARED ERROR)
# NOTE: THIS GOES INTO THE PDF FILE
train_mse, test_mse = get_emperical_risk(y_train, 
                                         y_test, 
                                         X_train, 
                                         X_test, 
                                         train_prediction, 
                                         test_prediction)

"""
For the regression function, our parameter coefficients are:
    24.5502 ---> Constant
    0.229951 ---> Chol
    1.18256 ---> TG
    -0.371406 ---> HDL
    -0.394378 ---> LDL

The linear regression function is given as:
    f(x) = 0.229951(Chol) + 1.18256(TG) - 0.371406(HDL) - 0.394378(LDL) + 24.5502
    
The functions emperical risk for the training data is 24.49357055435548 while the 
functions emperical risk for the test data is 16.90958026549742.
"""

    # (ii) Similarly, consider the first 1600 rows and find parameters for
# the following non-linear regression with the described feature map, where we 
# consider the loss function to be the square of residuals...
# Compute the empirical risk. Provide the parameters and the empirical risk in the pdf file.

# ---> SOLUTION
# - Map the features in X to a new set of features [1 x1 sqr(x1) x2 x3 x4 x3x4]
# - Get coefficients for the non-linear regression with the described feature map
# NOTE: THIS GOES INTO THE PDF FILE
X_train_new, X_test_new, param, train_pred, test_pred = linear_regression_from_mapped_features(X_train, 
                                                                                               X_test, 
                                                                                               y_train,
                                                                                               return_Xtrain_Xtest = True)

# - Calculate the emperical risk (MEAN SQUARED ERROR)
# NOTE: THIS GOES INTO THE PDF FILE
train_mse_new, test_mse_new = get_emperical_risk(y_train, y_test, X_train_new, X_test_new, train_pred, test_pred)

"""
For the non-linear regression function, our parameter coefficients are:
    25.6937 ---> Constant
    -0.997341 ---> Chol
    0.114598 ---> Sqrt(Chol) ---> sqr(x1)
    1.16157 ---> TG
    1.09219 ---> HDL
    0.393851 ---> LDL
    -0.584783 ---> (HDL * LDL) ---> x3x4

The regression function is given as:
    f(x) = -0.997341(Chol) + 0.114598(Sqrt(Chol)) + 1.16157(TG) + 1.09219(HDL) + 0.393851(LDL) - 0.584783(HDL * LDL) + 24.5502
    
The functions emperical risk for the training data is 24.285614270523254 while the 
functions emperical risk for the test data is 16.440185893177066.
"""

    # (iii) Use the remaining rows as your test data and discuss your models in 
# items i and ii. Which model do you recommend? Provide your justification in the pdf file.
"""
The model (i) has an emperical risk of 24.494 in training while model (ii) has an emperical risk
of 24.286 in training. Model (ii) minimizes the error in prediction better than model (i) when 
training the model.

However, the best model isn't determined by how the models perform in training, rather, we pay 
more attention to how well the model generalizes while testing. Evaluating both models test performance,
we see, model (i) has an emperical risk of 16.91, while model (ii) has an emperical risk of 16.44. Using
this values as evidence, model (ii) would be the recommended model as it has the least emperical risk 
associated with its' test predictions.
"""

    # (iv) Assume there is noise in the prediction function that follows the normal distribution N (0, σ2) 
# where σ2 is equal to the empirical risk of the regression in i. Now, consider the training data to be the 
# last 1600 rows and set the prior distribution for the parameters to follow the normal distribution N (θi, (1/100)I)
# where θi are the parameters computed in part i. Compute θMAP parameters and provide the final answer in the pdf
# file. By comparing the average error on the whole data set, compare the models in i, ii and θMAP.

# ---> SOLUTION
new_X_train = X.iloc[-1600:]
new_y_train = y.iloc[-1600:]
new_X_test = X.iloc[:-1600]
new_y_test = y.iloc[:-1600]

# Fit linear regression with last 1600 rows
new_param, new_train_pred, new_test_pred = linear_regression(new_X_train, 
                                                             new_X_test, 
                                                             new_y_train)

# Empirical risk for last 1600 rows
new_train_mse, new_test_mse = get_emperical_risk(new_y_train, 
                                                 new_y_test, 
                                                 new_X_train, 
                                                 new_X_test, 
                                                 new_train_pred, 
                                                 new_test_pred)

# MAP
mapθ = np.linalg.inv(new_X_train.T @ new_X_train + 1/100 * np.eye(new_X_train.shape[1])) @ (new_X_train.T @ new_y_train)
new_y_pred = np.matmul(new_X_test, mapθ)
new_test_error = mean_squared_error(new_y_test, new_y_pred)
"""
Linear Regression Model:
    Training Analysis ---> Emperical Risk = 24.49357055435548
    Test Analysis ---> Emperical Risk = 16.90958026549742

Non-Linear Regression Model:
    Training Analysis ---> Emperical Risk = 24.285614270523254
    Test Analysis ---> Emperical Risk = 16.440185893177066
    
MAP Model:
    Training Analysis ---> Emperical Risk = 19.921463000652512
    Test Analysis ---> Emperical Risk = 71.0249827668397
    
The non-linear regression model performs best as it is the model that mininmizes the emperical risk better than
the linear regression model and the MAP model. It is also interesting to note the performance of the MAP model.
The MAP model performed best while training with an emperical risk of 19.9, however, it doesn't perform too well
in testing. This could be due to the algorithm overfitting to the training data    
"""








# ---> PART B (CLASSIFICATION & CLUSTERING)
# The diagnosis of fish are recorded with numerical values 0 and 1. 
# We want to create models based on the first 1600 rows that predicts the diagnosis 
# accurately:
X_1 = dataset

# - Split the data into 1600 rows for training and the rest for testing
X_train_1 = X_1[:1600]
X_test_1 = X_1[1600:]

# (i) The first model M1 is based on the Mahalanobis distances of the data points 
# using the following steps:
# (A) Find two data points xa and xb with the maximum Euclidean distances from each other. 
# Provide the row numbers of xa and xb in your pdf file and generate the csv file of all 
# the Euclidean distances.

# ---> SOLUTION
# NOTE: Results from "max_distances_patients" should go in the PDF file
# NOTE: Save all CSV's
max_distances_patients = distance_between_vectors(X_train_1, return_max_distance_only = True)
all_distances_patients = distance_between_vectors(X_train_1, return_max_distance_only = False, filename = "all_euclidean_distances_5i_B")

xa, xb = max_distances_patients.iloc[0, :][0]

"""
The points with the maximum distance from each other are points 63 and points 689. These patients
have the highest Euclidean distnaces from each other. Patient 63 which is the furthest distance from 
patient 689 has the lowest Creatinine (Cr) among patients while patient 689 has the the highest Creatine
(Cr). This distance metric is therefore largely influenced by the number of Creatinine found in each of 
the patients. 
"""


# (B) Classify the remaining data points (within the first 1600 rows) according to 
# their Euclidean distance from xa and xb: 
# Create two lists La and Lb where the Euclidean distance of each data point in list La 
# from xa is smaller than its distances from xb. 
# Similarly, the distance of each data point in Lb to xb is smaller than its distance 
# to xa. Provide the list La and Lb in your pdf file.
# NOTE: La, Lb for the 1600 rows needs to be in your PDF File

# ---> SOLUTION
X_train_1 = X_train_1.drop("Diagnosis", axis = 1)
X_test_1 = X_test_1.drop("Diagnosis", axis = 1)
La, Lb, y_pred, distances = binary_distance_cluster(max_distance_table = max_distances_patients, 
                                                    X_train = X_train_1, 
                                                    X_test = None,
                                                    include_data_points = True)


# (C) Ignore the last column and compute the empirical mean and empirical covariance; 
# respectively using the following notation: for list La the empirical mean µa and 
# empirical covariance matrix Σa and for list Lb similarly µb and Σb). 
# Provide your final solutions in the pdf file.

# ---> SOLUTION
    # La patient data
get_patients_data_La = La.iloc[:, :-1]
µa = emperical_mean(matrix_x = get_patients_data_La) 
Σa = emperical_covariance(matrix_x = get_patients_data_La)

    # Lb patient data
get_patients_data_Lb = Lb.iloc[:, :-1]
µb = emperical_mean(matrix_x = get_patients_data_Lb) 
Σb = emperical_covariance(matrix_x = get_patients_data_Lb)


# (D) Verify whether the empirical covariances Σa and Σb computed in the previous 
# item are positive definite. 
# Provide your reasoning in the pdf file

# ---> SOLUTION
Σa_eigenvalues = np.linalg.eigvals(Σa)
Σb_eigenvalues = np.linalg.eigvals(Σb)

det_Σa = round(np.linalg.det(Σa), 3)
det_Σb = round(np.linalg.det(Σb), 3)

trace_Σa = np.trace(Σa)
trace_Σb = np.trace(Σb)

"""
When checking if a covariance matrix is positive definite, 3 major things could be considered. The trace of
the covariance matrix, the determinants, and the eigenvalues.

For this, we make use of the determinant and eigenvalues. We say that, for all positive definite covariance matrix, 
the determinants must be greater than zero and all eigenvalues must be positive.

For LA:
    eigenvalues - All positive
    determinant - Greater than Zero
    
For LB:
    eigenvalue - Complex number
    determinant - Zero
    
Therefore, we can see that the covariance matrix for points in LA is positive definite, while the covariance matrix
for the points in LB is not positive definite
"""


# (E) Create two Mahalanobis distances based on two empirical covariances Σa and Σb. 
# Generate two separate csv files that store all the Mahalanobis distances elements in 
# the lists La and Lb. In other words you generate two matrices that store the corresponding 
# Mahalanabis distance to Σi in list Li where i ∈ {a, b}.
# NOTE: Save the two distances as csv files

# ---> SOLUTION
mahalanobis_La = distance_between_vectors(get_patients_data_La,
                                          distance_metric = "mahalanobis",
                                          covariance_matrix = Σa,
                                          mahalanobis_squared_distance = True,
                                          filename = "mahalanobis_la")

mahalanobis_Lb = distance_between_vectors(get_patients_data_Lb,
                                          distance_metric = "mahalanobis",
                                          covariance_matrix = Σb,
                                          mahalanobis_squared_distance = True,
                                          filename = "mahalanobis_lb")


# (F) The suggested model M1 is the following: Given a new data point x∗, first the corresponding 
# Mahalanobis distances of x∗ from xa and xb is computed. Then M1 labels x∗ according to the label 
# of the smaller value of the corresponding Mahalonobis distances from xa and xb. Using model M1, 
# find a label for [76 32 4.39 1.78 4.860753 4.860753 4.860753 7.35]

# ---> SOLUTION
data_point = np.array([76, 32, 4.39, 1.78, 4.860753, 4.860753, 4.860753, 7.35])
classifier_label = distance_label_points(matrix = X_train_1, 
                                        new_point = data_point, 
                                        point_to_compare = X_train_1.iloc[[xa, xb], :],
                                        allow_labels = True,
                                        labels_for_points_to_compare = {f"{xa}": 0, f"{xb}": 1},
                                        return_label_nearest_point_only = True)


# (ii.) The second model M2 is a linear regression model where the last column is dependent on the 
# remaining columns. Provide the function and the parameters for the regression function in the pdf 
# file and explain carefully how do your approach this. Using M2, provide a label for
# [63, 27, 6.21, 1.79, 4.860753, 4.860753, 4.860753, 4.860753]

# ---> SOLUTION
y_train_1 = dataset.Diagnosis[:1600]
y_test_1 = dataset.Diagnosis[1600:]
data_point1 = pd.DataFrame([[63, 27, 6.21, 1.79, 4.860753, 4.860753, 4.860753, 4.860753]], columns = list(X_train_1.columns))
parameters_1, train_prediction_1, test_prediction_1 = linear_regression(X_train_1, 
                                                                        data_point1, 
                                                                        y_train_1)
train_prediction_1, test_prediction_1 = np.around(train_prediction_1), np.around(test_prediction_1)
train_prediction_1[train_prediction_1 == -0] = 0

"""
The label assigned to the point [63, 27, 6.21, 1.79, 4.860753, 4.860753, 4.860753, 4.860753] using a regression
function is 0. Indicating this person has been diagnosed as not having any risk of heart disease and diabetes.

The parameters of the linear regression function are given as for coefficients age, Body Mass Index(BMI), 
Chol: total cholesterol level in the blood, TG (Triglycerides), HDL (High-Density Lipoprotein), 
LDL (Low-Density Lipoprotein), Cr (Creatinine), and BUN (Blood Urea Nitrogen) respectively:
    -1.42015 ---> Constant
    0.00861169 ---> Age
    0.052925 ---> BMI
    0.0301242 ---> Chol
    0.0254308 ---> TG
    -0.0338985 ---> HDL
    -0.0490826 ---> LDL
    -0.000963945 ---> Cr
    0.0168276 ---> BUN

The function is given as f(x) = -1.42015 + 0.00861169(Age) + 0.052925(BMI) + 0.0301242(Chol) + 0.0254308(TG) - 0.0338985(HDL) 
                                - 0.0490826(LDL) - 0.000963945(Cr) + 0.0168276(BUN)
                                
Every supervised learning problem is broadly categorised between regression and classification tasks. While these two group
serve their respective purposes, it is possible to turn a regression problem to a classification problem and a classification
problem can be solved using regression algorithms.
Here, predicting diagnosis is a classification task however, we have constructed a solution to this problem using regression
analysis which we earlier mentioned is a possible conversion given both regression problems and classification problems are supervised
learning tasks. 
To solve this classification problem using regression analysis, we followed these steps:
    1) Created a regression function that solves for the regression parameters and to get predictions: 
                This process returned continious variables as floated numbers for all predictions.
    2) Round up all numbers to whole numbers:
                Since all our predictions are either 0 or 1, this step is necessary to ensure proper evaluation process for our model 
                can be attained.
    3) Turn all negative zero values to zero:
                After step 2, we had some values given as -0. In mathematics, we say -0 is equivalent to 0, hence, we had to correct
                this as well. Completing this step leaves us with the desired values between 0 and 1.

It is interesting to note that while we converted the values to be representative of the y label with values either 0 and 1, the result
gotten from the regression analysis which is a continious variable on a floated number scale, is considered the probability the function 
attaches to the diagnosis.
"""


# (iii.) For each model M1 and M2 compute the relevant error measures. Furthermore, use the remaining data 
# as your test data to discuss the two models. Which one do you recommend?
# Provide your answer in the pdf file.

# ---> SOLUTION
X_train_1 = X_train_1
X_test_1 = X_test_1
y_train_1 = y_train_1
y_test_1 = y_test_1

# MODEL 2
parameters_2, train_prediction_2, test_prediction_2 = linear_regression(X_train_1, 
                                                                        X_test_1, 
                                                                        y_train_1)
train_prediction_2, test_prediction_2 = np.around(train_prediction_2), np.around(test_prediction_2)
train_prediction_2[train_prediction_2 == -0] = 0
test_prediction_2[test_prediction_2 == -0] = 0

    # Training Metrics
model2_training_confusion_matrix = confusion_matrix(y_true = y_train_1, y_pred = train_prediction_2)
model2_training_classification_report = classification_report(y_true = y_train_1, y_pred = train_prediction_2, zero_division = 0)
model2_training_accuracy_score = accuracy_score(y_true = y_train_1, y_pred = train_prediction_2)
model2_training_precision_score = precision_score(y_true = y_train_1, y_pred = train_prediction_2, zero_division = 0)
model2_training_recall_score = recall_score(y_true = y_train_1, y_pred = train_prediction_2, zero_division = 0)
model2_training_f1_score = f1_score(y_true = y_train_1, y_pred = train_prediction_2, zero_division = 0)

    # Test Metrics
model2_test_confusion_matrix = confusion_matrix(y_true = y_test_1, y_pred = test_prediction_2)
model2_test_classification_report = classification_report(y_true = y_test_1, y_pred = test_prediction_2, zero_division = 0)
model2_test_accuracy_score = accuracy_score(y_true = y_test_1, y_pred = test_prediction_2)
model2_test_precision_score = precision_score(y_true = y_test_1, y_pred = test_prediction_2, zero_division = 0)
model2_test_recall_score = recall_score(y_true = y_test_1, y_pred = test_prediction_2, zero_division = 0)
model2_test_f1_score = f1_score(y_true = y_test_1, y_pred = test_prediction_2, zero_division = 0)


# MODEL 1
train_prediction_3, test_prediction_3 = binary_distance_cluster(X_train = X_train_1,
                                                                X_test = X_test_1,
                                                                distance_metric = "mahalanobis",
                                                                mahalanobis_squared_distance = True,
                                                                return_only_cluster_prediction = True)

    # Training Metrics
model1_training_confusion_matrix = confusion_matrix(y_true = y_train_1, y_pred = train_prediction_3)
model1_training_classification_report = classification_report(y_true = y_train_1, y_pred = train_prediction_3, zero_division = 0)
model1_training_accuracy_score = accuracy_score(y_true = y_train_1, y_pred = train_prediction_3)
model1_training_precision_score = precision_score(y_true = y_train_1, y_pred = train_prediction_3, zero_division = 0)
model1_training_recall_score = recall_score(y_true = y_train_1, y_pred = train_prediction_3, zero_division = 0)
model1_training_f1_score = f1_score(y_true = y_train_1, y_pred = train_prediction_3, zero_division = 0)

    # Test Metrics
model1_test_confusion_matrix = confusion_matrix(y_true = y_test_1, y_pred = test_prediction_3)
model1_test_classification_report = classification_report(y_true = y_test_1, y_pred = test_prediction_3, zero_division = 0)
model1_test_accuracy_score = accuracy_score(y_true = y_test_1, y_pred = test_prediction_3)
model1_test_precision_score = precision_score(y_true = y_test_1, y_pred = test_prediction_3, zero_division = 0)
model1_test_recall_score = recall_score(y_true = y_test_1, y_pred = test_prediction_3, zero_division = 0)
model1_test_f1_score = f1_score(y_true = y_test_1, y_pred = test_prediction_3, zero_division = 0)

"""
When evaluating a classification problem, different metrics can be employed to gain insights on how well our algorithm is 
able to make predictions. For this specified classification problem where we are tasked with comparing two algorithms that
are aimed at diagnosing patients as having risk of heart disease and diabetes (1) or not (0).

For us to achieve this, we make use of the following metrics:
    1) Confusion matrix
    2) Classification report
    3) Accuracy score
    4) Precision score
    5) Recall score
    6) F1 score
These metrics are analyzed on both our training data and test data. This is to allow is gauge how our model performs in 
both phases of model building and check for potential overfitting of our algorithm. 

We created two algorithms to which we mapped our training and test data for analysis. Model one (M1) is a computed using
the mahalanobis distance for classifying points between the two furtherest points (Patients) from each other - Patient 63 and Patient 689
while model two (M2) employs a linear regression model algorithm to fit a line that bests predicts the relationship between the independent
variables - Age, Body Mass Index(BMI), Chol: total cholesterol level in the blood, TG (Triglycerides), HDL (High-Density Lipoprotein), 
LDL (Low-Density Lipoprotein), Cr (Creatinine), BUN (Blood Urea Nitrogen), and the dependent variable Diagnosis.

---> TRAINING ANALYSIS
- MODEL 1:
    The mahalanobis distance algorithm didn't perform so well in the training phases of our model building stage, recording an accuracy of
    0.57. While predicting class 0, it obtained a precision of 0.57 and a recall of 1.0. For class 1, it has a precision score of 1.00 and 
    recall of 0. If the goal for creating this algorithm is to accuartely diagnose people as having risk of heart disease or diabetes, then
    this model does a poor job as it assumes that many are not at risk of heart disease or diabetes given a recall for predicting class one
    is 0.
    
- MODEL 2:
    The linear regression algorithm proves to be doing a very good job in distinguishing between the two classes of our diagnosis. With an 
    accuracy score of 0.8825, the model accurately diagnosis patients as being in risk of heart diseases or diabetes, 88.25% of the time
    correctly. In predicting class 0, the model records a precision of 0.89 and a recall of 0.90, while in predicting class one, the models
    scores 0.87 and 0.86 for precision and recall respectively. 

- TRAINING REMARKS:
If the basis for picking the best algorithms is subject to how it performs while training, then without any doubt, MODEL 2 proves to be the 
best algorithm for this classification problem. However, we understand  the basis for judging the best algorithm is centered on how well 
the model generalizes to unseen data, hence, we consider the best algorithm from the performances of model one and model two on the test data.


---> TEST ANALYSIS
- MODEL 1:
    Our test data consists of just zeros. This means all patients who are used to judge the effectiveness of our two algorithms are not at
    risk of any heart disease or diabetes. The model (M1) which is our mahalanobis distance algorithm, perfectly classifies all points.
    With an accuracy of 1.0, equivalent to 100%, the model records no false positives (Patients who are not at risk but have been categorized
    as being at risk). All metrics - Precision, Recall, and F1-Score, have a score of 1.0 or 100% in predicting class 0. We have no evaluation
    metrics for class 1 in the test analysis and this is because the test dataset used for generalization has no class 1. This model therefore,
    can be considered perfect, given it has errors and generalizes well with a 100% accuracy.
    
- MODEL 2:
    Model two has an acccuracy score, precision score, recall score, and f1-score, of 0.91, 1.0, 0.91, and 0.95 respectfully. The model two 
    which is our linear regression analysis model has 35 false positives out of the 399 test data points with no false negatives recorded
    given the test dataset is made up of all zeros. While this model does well, it doesn't do better than the mahalanobis distance algorithm 
    in making predictions on the test dataset.
    
- TEST REMARKS:
From our test analysis, it is clear that model one, our mahalanobis distance algorithm has better metrics when being evaluated against our
linear regression model. This is seen by the values when compared against each other with the mahalanobis distance recording a 100% across
all metrics and the linear regression algorithm averaging 0.94 across all metrics.


- CRITICAL THINKING, RECOMMENDATION, AND SELECTING AN ALGORITHM:
When following laid down industry principles which state that generally, the best algorithm is that which generalizes well to unseen data, we
are led to believe that the mahalanobis algorithm (M1) which has a score of 1.0 (100%) across all metrics - accuracy, precision, recall, and f1-score 
while compared to the linear regression algorithm which has an acccuracy score, precision score, recall score, and f1-score, of 0.91, 1.0, 0.91, 
and 0.95 respectfully. However, upon critical evaluation of the algorithms, the test data, and the training results, we might take a different
stance on which model truly is the best model or which we would end up selecting. We would tackle each of these view points below.

    - The Test Data
Our test data which comprises of patients who do not have risk of heart diseases or diabetes only, may not be the best data for judging how good 
an algorithm generalizes given we can only test it against one class without knowing how the model performs on the other class. This also posses
a huge risk, as algorithm which are biased towards one class might rank above other algorithms which generalize well, creating bias in deciding
amongst algorithms

    -  The Training Data
Taking into account how the model behaves during training should be considered paramount in analysis and evaluation of models performances. We 
learn from our models how well they are able to recognize the various classes while training. For this, we would consider the TP (True Positive), 
TN (True Negative), FP (False Positives) and FN (False Negatives) for our analysis. 

Model one has 0 false positives, 687 false negatives, 3 true positives and 910 true negatives. The large amount of false negatives with zero false 
positives allows us see the mahalanobis distance algorithm as a zero-prediction algorithm as it considers more than 99.5% of the training data points 
to belong to class zero. Judging from this training results, we say that for every new point the mahalanobis distance algorithm is given, there is a 
99.5% chance it classifies it as 0. Hence, it makes complete sense why the algorithm does so well when given the test data to make predictions as all 
data points belong to class 0. When we apply the mahalanobis distance algorithm (Zero-predicting algorithm) to this sort of test data, the model does 
an amazing job of classifying the data points. We can confidently say that the mahalanobis distance algorithm didn't learn properly the distinguishing
features in prediction while training the model hence the reason it is biased to just one class. This problem could be due to outliers in the data or
lack of multicolinearity in the data, as these are the two major factors that affect the mahalanobis distance algorithms predictions.

Model two has 88 false positives, 100 false negatives, 590 true positives, and 822 true negatives. The linear regression algorithm learns properly the 
distinguishing features of both classes and accurately predicts both classes 88% of the time. While we see an almost equal amount of both false positives 
and false negatives, there is no clear indication of the model being biased towards any class while training, allowing for the model to draw a line that
does a great job seperating both classes. This is evident in how well the model performs across all metrics.

    - Critical Evaluation / Recommendation
Given the earlier explanations and insights derived, the best model will be the linear regression model (M2). This goes against the mahalanobis distance 
algorithm which has a 100% across all metrics, however, the linear regression model generalizes best across both classes and hence will be considered the 
best algorithm for this problem. It's also interesting to note that the linear regression model performs better on the test data than it did in training 
with an accuracy of 91% in testing and 88% in training. Also, the linear regression model has a precision of 100% and recall of 91% in predicting class
0. The recall of 91% or false positives of 35 patients out of 399 patients predicted, can be considered helpful as a warning sign for patients and can be 
used to further direct medical attention to those patients. With a precision of 100%, it means all patients predicted by the model not to be at risk of
heart diseases or diabetes were not at risk, however, a recall of 91% indicates we have some patients who are not at risk but the model beleives they are 
at risk. Once again, given this number is small, and can be used to flag patients who aren't at risk but are showing tendencies to be at risk. 

Therefore, I would recommend model two - LINEAR REGRESSION 
"""