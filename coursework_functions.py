# -*- coding: utf-8 -*-
"""
Mathematics and Statistics for Data Analysis course work. This is the second 
course work project where we work on creating regression, classification and 
clustering models. 
"""


# Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Defining Functions
def emperical_mean(matrix_x: np.array) -> np.array:
    """
    Creating the emperical mean using the matrix of features X.
    
    n = number of rows in matrix of features
    Jn = vector of ones of length n e.g. if n = 3; Jn = [1, 1, 1]
    X = matrix of features
    
    Formula = 1/n * matrix_multiplication(Jn, X)

    Parameters
    ----------
    matrix_x : np.array
        Matrix of features x. Typically the dataset you wish to find the emperical mean.

    Returns
    -------
    np.array
        Array of numbers representing the means.

    """
    n_rows = len(matrix_x)
    if isinstance(matrix_x, pd.DataFrame):
        matrix_x = matrix_x.values
    Jn = np.array([1] * n_rows)
    return (1/n_rows) * (np.transpose(matrix_x) @ np.transpose(Jn))  

def emperical_covariance(matrix_x: np.array) -> np.array:
    """
    Creating the emperical covariance matrix using the matrix of features X.
    
    n = number of rows in matrix of features
    J = matrix of ones of size (n x n) e.g. if n = 3; J = [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    I = Identity matrix of size (n x n) e.g. if n = 3; I = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    X = matrix of features
    
    Formula = matrix_multiplication( (1/n * transpose(X)), matrix_multiplication((I - (1/n * J)), X) )

    Parameters
    ----------
    matrix_x : np.array
        Matrix of features x. Typically the dataset you wish to find the emperical covariance.

    Returns
    -------
    np.array
        Array of numbers representing the covariance matirx.

    """
    n_rows = len(matrix_x)
    if isinstance(matrix_x, pd.DataFrame):
        matrix_x = matrix_x.values
    identity_n = np.identity(n = n_rows)
    J = np.ones(shape = (n_rows, n_rows))
    return ((1/n_rows) * np.transpose(matrix_x)) @ ((identity_n - ((1/n_rows) * J)) @ matrix_x)
    

def distance_label_points(matrix: pd.DataFrame, 
             new_point: pd.Series,
             point_to_compare: pd.Series or pd.DataFrame,
             allow_labels: bool = False,
             labels_for_points_to_compare: dict = None,
             distance_metric: str = "euclidean",
             mahalanobis_squared_distance: bool = False,
             return_label_furthest_point_only: bool = False,
             return_label_nearest_point_only: bool = False):
    """
    Computes distances between points and optionally assigns labels based on closest or furthest points.

    Parameters:
        matrix (pd.DataFrame): 
            The matrix containing the dataset.
        new_point (pd.Series): 
            The point from which distances are measured.
        point_to_compare (pd.Series or pd.DataFrame): 
            Point(s) to compare distances with.
        allow_labels (bool, optional): 
            Whether to allow labeling of compared points. Defaults to False.
        labels_for_points_to_compare (dict, optional): 
            Labels for compared points. Defaults to None.
        distance_metric (str, optional): 
            The distance metric to use (either "euclidean" or "mahalanobis"). Defaults to "euclidean".
        mahalanobis_squared_distance (bool, optional): 
            Whether to compute Mahalanobis squared distance. Defaults to False.
        return_label_furthest_point_only (bool, optional): 
            Whether to return label of the furthest point only. Defaults to False.
        return_label_nearest_point_only (bool, optional): 
            Whether to return label of the nearest point only. Defaults to False.

    Returns:
        float, pd.DataFrame: If no labeling is requested, returns the computed distance(s). 
                             If labeling is requested, returns DataFrame with distances and labels.

    """
    if isinstance(point_to_compare, pd.DataFrame):
        distance_store = []
        index_store = []
        labels = []
        for index, eachpoint in zip(point_to_compare.index, point_to_compare.to_numpy()):
            diff_vectors = new_point - eachpoint
            if distance_metric.lower() == "euclidean":
                norm_squared = np.transpose(diff_vectors) @ diff_vectors
                distance = np.sqrt(norm_squared)
                distance = np.around(distance, 3)
                distance_store.append(distance)
                index_store.append(index)
            elif distance_metric.lower() == "mahalanobis":
                # Get the emperical covariance
                covariance = emperical_covariance(matrix)
                inv_cov = np.linalg.inv(covariance)
                if mahalanobis_squared_distance == True:
                    distance = np.dot(np.dot(diff_vectors.T, inv_cov), diff_vectors)
                    distance = np.around(distance, 3)
                else:
                    distance = np.sqrt(np.dot(np.dot(diff_vectors.T, inv_cov), diff_vectors))
                    distance = np.around(distance, 3)
                distance_store.append(distance)
                index_store.append(index)
            
        # Defining the labels
        if (allow_labels == True) and (labels is not None):
            def apply_label(row):
                data = labels_for_points_to_compare
                if str(row) in data.keys():
                    return data.get(str(row))
                else:
                    return np.nan
            distance_dataframe = pd.DataFrame({"Index": index_store, "Distances": distance_store}).sort_values("Distances", ascending = True)
            distance_dataframe["Labels"] = distance_dataframe["Index"].apply(apply_label)
        
        if return_label_nearest_point_only == True:
            get_label = distance_dataframe.loc[0, "Labels"]
            return get_label
        
        if return_label_furthest_point_only == True:
            get_label = distance_dataframe.iloc[-1, -1]
            return get_label
        
        return distance_dataframe
    
    # If no labelling is required, compute distance between two vectors
    diff_vectors = new_point - point_to_compare
    if distance_metric.lower() == "euclidean":
        norm_squared = np.transpose(diff_vectors) @ diff_vectors
        distance = np.sqrt(norm_squared)
        distance = np.around(distance, 3)
    elif distance_metric.lower() == "mahalanobis":
        # Get the emperical covariance
        covariance = emperical_covariance(matrix)
        inv_cov = np.linalg.inv(covariance)
        if mahalanobis_squared_distance == True:
            distance = np.dot(np.dot(diff_vectors.T, inv_cov), diff_vectors)
            distance = np.around(distance, 3)
        else:
            distance = np.sqrt(np.dot(np.dot(diff_vectors.T, inv_cov), diff_vectors))
            distance = np.around(distance, 3)
    
    return distance
    


def distance_between_two_vectors(vector1, 
                                 vector2, 
                                 distance_metric: str = "euclidean",
                                 covariance_matrix: pd.DataFrame = None,
                                 mahalanobis_squared_distance: bool = False):
    if (covariance_matrix is None) and (distance_metric == "mahalanobis"):
        raise ValueError("Mahalanobis distance must be computed with covariance matrix.")
    diff_vectors = vector2 - vector1
    if distance_metric.lower() == "euclidean":
        norm_squared = np.transpose(diff_vectors) @ diff_vectors
        distance = np.sqrt(norm_squared)
    elif distance_metric.lower() == "mahalanobis":
        inv_cov = np.linalg.inv(covariance_matrix)
        if mahalanobis_squared_distance == True:
            distance = np.dot(np.dot(diff_vectors.T, inv_cov), diff_vectors)
            distance = np.around(distance, 3)
        else:
            distance = np.sqrt(np.dot(np.dot(diff_vectors.T, inv_cov), diff_vectors))
            distance = np.around(distance, 3)
            
        
    distance = np.around(distance, 3)
    return distance
    

def binary_distance_cluster(X_train: pd.DataFrame, 
                            X_test: pd.DataFrame = None,
                            max_distance_table: pd.DataFrame = None, 
                            return_only_nearest_distances: bool = False,
                            distance_metric: str = "euclidean",
                            covariance_matrix: pd.DataFrame = None,
                            mahalanobis_squared_distance: bool = False,
                            return_only_cluster_prediction: bool = False,
                            include_data_points: bool = False):
    if max_distance_table is None:
        max_distance_table = distance_between_vectors(X_train, return_max_distance_only = True)
        
    if (covariance_matrix is None) and (distance_metric.lower() == "mahalanobis"):
        covariance_matrix = emperical_covariance(X_train)
    
    # Getting the maximum distances associated with data points
    max_distance_points = max_distance_table.iloc[0][0]
    max_patient1, max_patient2 = max_distance_points
    
    # Getting the data values for the maximum points
    vector_patient1 = X_train.iloc[max_patient1]
    vector_patient2 = X_train.iloc[max_patient2]
    print(vector_patient1.shape)
    print(vector_patient1)
    
    la = []; lb = []; y_pred = []
    
    Xtrain_index = X_train.index
    X_train_numpy = X_train.to_numpy()
    distances_from_patients_train = []
    
    # Training data
    for index, value in zip(Xtrain_index, X_train_numpy):
        if (index != max_patient1) or (index != max_patient2):
            distance_vector_patient1 = distance_between_two_vectors(vector_patient1.values, 
                                                                    value,
                                                                    distance_metric = distance_metric,
                                                                    covariance_matrix = covariance_matrix,
                                                                    mahalanobis_squared_distance = mahalanobis_squared_distance)
            distance_vector_patient2 = distance_between_two_vectors(vector_patient2.values, 
                                                                    value,
                                                                    distance_metric = distance_metric,
                                                                    covariance_matrix = covariance_matrix,
                                                                    mahalanobis_squared_distance = mahalanobis_squared_distance)
        
        distances_from_patients_train.append([index, distance_vector_patient1, distance_vector_patient2])
        print(index, " ", distance_vector_patient1, " ", distance_vector_patient2)
        
        # Let's label the closer points to patient1 (1) and the closer points to patient2 (0)
        if distance_vector_patient1 < distance_vector_patient2:
            la.append([index, distance_vector_patient1])
            y_pred.append(0)
        if distance_vector_patient1 > distance_vector_patient2:
            lb.append([index, distance_vector_patient2])
            y_pred.append(1)
            
    # Creating a pandas dataframe for la, lb
    distance_store = pd.DataFrame(distances_from_patients_train, columns = ["Patient_Index", f"Distance to Patient {max_patient1}", f"Distance to Patient {max_patient2}"])
    la = pd.DataFrame(la, columns = ["Patient_Index", f"Distance to Patient {max_patient1}"])
    lb = pd.DataFrame(lb, columns = ["Patient_Index", f"Distance to Patient {max_patient2}"])
    
    # Creating pandas series for y_pred
    y_pred = pd.Series(y_pred, name = "Cluster")
            
    print(f"Clusters labelled 0 refer to points closest to {max_patient1} while clusters labelled 1 refer to data points closest to {max_patient2}") 
      
    if X_test is not None:
        la_1 = []; lb_1 = []; y_pred1 = []
        Xtest_index = X_test.index
        X_test_numpy = X_test.to_numpy()
        distances_from_patients_test = []
        
        # Test data
        for index1, value1 in zip(Xtest_index, X_test_numpy):
            vector_patient1_distance = distance_between_two_vectors(vector_patient1.values, 
                                                                    value1,
                                                                    distance_metric = distance_metric,
                                                                    covariance_matrix = covariance_matrix,
                                                                    mahalanobis_squared_distance = mahalanobis_squared_distance)
            vector_patient2_distance = distance_between_two_vectors(vector_patient2.values, 
                                                                    value1,
                                                                    distance_metric = distance_metric,
                                                                    covariance_matrix = covariance_matrix,
                                                                    mahalanobis_squared_distance = mahalanobis_squared_distance)
            
            distances_from_patients_test.append([index1, vector_patient1_distance, vector_patient2_distance])
            
            # Let's label the closer points to patient1 (1) and the closer points to patient2 (0)
            if vector_patient1_distance < vector_patient2_distance:
                la_1.append([index1, vector_patient1_distance])
                y_pred1.append(0)
            if vector_patient1_distance > vector_patient2_distance:
                lb_1.append([index1, vector_patient2_distance])
                y_pred1.append(1)
        
        # Creating a pandas dataframe for la_1, lb_1
        distance_store1 = pd.DataFrame(distances_from_patients_test, columns = ["Patient_Index", f"Distance to Patient {max_patient1}", f"Distance to Patient {max_patient2}"])
        la_1 = pd.DataFrame(la_1, columns = ["Patient_Index", f"Distance to Patient {max_patient1}"])
        lb_1 = pd.DataFrame(lb_1, columns = ["Patient_Index", f"Distance to Patient {max_patient2}"])
        
        # Creating pandas series for y_pred1
        y_pred1 = pd.Series(y_pred1, name = "Cluster")
        
        # Specifying conditions for output returned
        if include_data_points == True:
            X_train_la_filtered = X_train.iloc[la.iloc[:, 0]]
            X_train_lb_filtered = X_train.iloc[lb.iloc[:, 0]]
            X_test_la_filtered = X_test.iloc[la_1.iloc[:, 0]]
            X_test_lb_filtered = X_test.iloc[lb_1.iloc[:, 0]]
            la = pd.merge(left = X_train_la_filtered, 
                          right = la, 
                          left_index = True, 
                          right_on = "Patient_Index").set_index("Patient_Index")
            lb = pd.merge(left = X_train_lb_filtered, 
                          right = lb, 
                          left_index = True, 
                          right_on = "Patient_Index").set_index("Patient_Index")
            la_1 = pd.merge(left = X_test_la_filtered, 
                            right = la_1, 
                            left_index = True, 
                            right_on = "Patient_Index").set_index("Patient_Index")
            lb_1 = pd.merge(left = X_test_lb_filtered, 
                            right = lb_1, 
                            left_index = True, 
                            right_on = "Patient_Index").set_index("Patient_Index")
            
        if return_only_cluster_prediction == True:
            return y_pred, y_pred1
        
        if return_only_nearest_distances == True:
            return la, lb, la_1, lb_1
        
        return la, lb, la_1, lb_1, y_pred, y_pred1, distance_store, distance_store1
        
    # Specifying conditions for output returned
    if include_data_points == True:
        X_train_la_filtered = X_train.iloc[la.iloc[:, 0]]
        X_train_lb_filtered = X_train.iloc[lb.iloc[:, 0]]
        la = pd.merge(left = X_train_la_filtered, 
                      right = la, 
                      left_index = True, 
                      right_on = "Patient_Index").set_index("Patient_Index")
        lb = pd.merge(left = X_train_lb_filtered, 
                      right = lb, 
                      left_index = True, 
                      right_on = "Patient_Index").set_index("Patient_Index")
        
    if return_only_cluster_prediction == True:
        return y_pred
    
    if return_only_nearest_distances == True:
        return la, lb
    
    return la, lb, y_pred, distance_store


def distance_between_vectors(matrix_x: pd.DataFrame, 
                          filename: str = None, 
                          transpose: bool = False,
                          distance_metric: str = "euclidean",
                          covariance_matrix: pd.DataFrame = None,
                          return_max_distance_only: bool = False,
                          return_min_distance_only: bool = False,
                          mahalanobis_squared_distance: bool = False,
                          stop_row_j: int = None): 
    
    # Calculate emperical covariance if not given
    if (covariance_matrix is None) and (distance_metric.lower() == "mahalanobis"):
        covariance_matrix = emperical_covariance(matrix_x)
    
    # Store distances to create distance matrix
    distance_store = []
    # Store patient distances from one another
    patients_distances = []
    max_distance = 0
    min_distance = 1.0e+100
    patient_max_distance = None
    patient_min_distance = None
    
    store_max_distance = []
    store_min_distance = []

    patients_store = []
    
    matrix_index = matrix_x.index
    matrix_numpy = matrix_x.to_numpy()
    
    # Transpose the matrix if needed where the columns become rows and rows become columns
    if transpose == True:
        matrix_x = np.transpose(matrix_x)
    for index, row_i in zip(matrix_index, matrix_numpy):
        store = []
        for index1, row_j in zip(matrix_index, matrix_numpy):
            if index == index1:
            # When distance is measured against the same vector return ZERO
                store.append(0)
            else:  
                # Collect infor on patients we are measuring and store it
                patients = (index, index1) 
                patients_store.append(patients)
                
                # STEP 1: Subtract row_j from row_i
                subtract_vectors = row_j - row_i
                # STEP 2:  Transpose the subtracted vector and multiply it by the subtracted vector
                # Same as ||x - Y|| = SQRT(DotProduct(Transpose(x - Y) and (x - Y)))
                if distance_metric.lower() == "mahalanobis":
                    inv_cov = np.linalg.inv(covariance_matrix)
                    if mahalanobis_squared_distance == True:
                        distance = np.dot(np.dot(subtract_vectors.T, inv_cov), subtract_vectors)
                        distance = np.around(distance, 3)
                    else:
                        distance = np.sqrt(np.dot(np.dot(subtract_vectors.T, inv_cov), subtract_vectors))
                        distance = np.around(distance, 3)
                
                elif distance_metric.lower() == "euclidean":
                    distance = np.sqrt(np.transpose(subtract_vectors) @ subtract_vectors)
                    distance = np.around(distance, 3)
                
                # Store values
                store.append(distance)
                patients_distances.append([patients, distance])
                # Check and update variables until the minimum and maximum distances have been obtained for each patient
                if distance > max_distance:
                    max_distance = distance
                    patient_max_distance = patients
                if distance < min_distance:
                    min_distance = distance
                    patient_min_distance = patients
        # Store distances
        distance_store.append(store)
        store_max_distance.append([patient_max_distance, max_distance])   
        store_min_distance.append([patient_min_distance, min_distance]) 
        # Initialize variables to default state
        max_distance = 0
        min_distance = 1.0e+20
        patient_max_distance = None
        patient_min_distance = None  
        
    # Create distance matrix array for all distances between each patient
    data = np.array(distance_store)
    if stop_row_j is not None:
        data = data[:stop_row_j, :stop_row_j]
        
    if return_max_distance_only == True:
        dataframe = pd.DataFrame(store_max_distance, columns = ["Patients", "Max_Distance"])
        dataframe = dataframe.sort_values("Max_Distance", ascending = False)
        
        # Save data
        if filename is not None:
            dataframe.to_csv(f"generated_data/{filename}.csv", index = False) 
        return dataframe
    
    elif return_min_distance_only == True:
        dataframe = pd.DataFrame(store_min_distance, columns = ["Patients", "Min_Distance"])
        dataframe = dataframe.sort_values("Min_Distance", ascending = True)
        
        # Save data
        if filename is not None:
            dataframe.to_csv(f"generated_data/{filename}.csv", index = False) 
        return dataframe
        
    # Save data
    if filename is not None:
        np.savetxt(fname = f"generated_data/{filename}.csv", X = data)
    return data


def linear_regression(X_train: pd.DataFrame, 
                      X_test: pd.DataFrame, 
                      y_train: pd.Series) -> tuple:
    # ---> Extract the values from X_train, y_train as a numpy array
    if isinstance(X_train, pd.DataFrame):
        X_train = X_train.values
    if isinstance(X_test, pd.DataFrame):
        X_test = X_test.values
    if isinstance(y_train, pd.Series):
        y_train = y_train.values
    
    # ---> Add constant 1 to the features X
    ones = np.ones((X_train.shape[0], 1))
    ones_test = np.ones((X_test.shape[0], 1))
    X_train = np.concatenate((ones, X_train), axis = 1)
    X_test = np.concatenate((ones_test, X_test), axis = 1)
    
    # ---> Apply formula for finding global maximum or global minimum using
    # HESSIAN MATRIX method
    first_part_equation = np.linalg.inv(np.matmul(np.transpose(X_train), X_train))
    second_part_equation = np.matmul(np.transpose(X_train), y_train)
    model_parameters = np.matmul(first_part_equation, second_part_equation)
    
    # ---> Get models predictions
    training_predictions = np.matmul(X_train, model_parameters)
    test_predictions = np.matmul(X_test, model_parameters)    
    
    return (model_parameters, training_predictions, test_predictions)


def linear_regression_from_mapped_features(X_train: pd.DataFrame, 
                                           X_test: pd.DataFrame, 
                                           y_train: pd.Series,
                                           return_Xtrain_Xtest: bool = False) -> tuple:
    # ---> define new features [1 x1 sqr(x1) x2 x3 x4 x3x4]
    # Get column names and assign to x1, x2, x3, x4
    columns = X_train.columns
    x1, x2, x3, x4 = columns
    
    # Get the data in each column
    data_x1, data_x2, data_x3, data_x4 = X_train[x1], X_train[x2], X_train[x3], X_train[x4]
    x1_data, x2_data, x3_data, x4_data = X_test[x1], X_test[x2], X_test[x3], X_test[x4]
    
    # Add new features
    # - Train
    data_x1_squared = data_x1 ** 2
    data_x3_x4 = data_x3 * data_x4
    # - Test
    x1_data_squared = x1_data ** 2
    x3_x4_data = x3_data * x4_data
    
    # Create dataframe capturing the new feature mapping
    X_train = pd.DataFrame({"x1": data_x1, 
                            "x1_squared": data_x1_squared,
                            "x2": data_x2,
                            "x3": data_x3,
                            "x4": data_x4,
                            "x3x4": data_x3_x4})
    
    X_test = pd.DataFrame({"x1": x1_data, 
                            "x1_squared": x1_data_squared,
                            "x2": x2_data,
                            "x3": x3_data,
                            "x4": x4_data,
                            "x3x4": x3_x4_data})
    
    # Model training - Get coefficients and intercept from linear regression
    param, train_pred, test_pred = linear_regression(X_train, X_test, y_train)
    
    if return_Xtrain_Xtest == True:
        return (X_train, X_test, param, train_pred, test_pred)
    
    return (param, train_pred, test_pred)


def get_emperical_risk(y_train: pd.Series, 
                       y_test: pd.Series,
                       X_train: pd.DataFrame,
                       X_test: pd.DataFrame,
                       train_prediction: pd.DataFrame, 
                       test_prediction: pd.DataFrame) -> tuple:
    # Get the number of rows in the train and test set
    num_row_train = X_train.shape[0]
    num_row_test = X_test.shape[0]
    
    # Calculate the loss/error in each prediction
    train_error = y_train - train_prediction
    test_error = y_test - test_prediction
    
    # Calculate the squared error 
    train_squared_error = np.sum(train_error ** 2)
    test_squared_error = np.sum(test_error ** 2)
    
    # Calculate the mean of the squared error by dividing by number of rows
    train_mse = train_squared_error/num_row_train
    test_mse = test_squared_error/num_row_test

    return (train_mse, test_mse)
    
    
def eda(dataset: pd.DataFrame, graphs: bool = False) -> dict:
    """
    Perform exploratory data analysis on the dataset.

    Parameters
    ----------
    dataset : pd.DataFrame
        Dataset to perform EDA.
    graphs : bool, optional
        Choose to display exploratory data analysis visuals. The default is False.

    Returns
    -------
    dict
        A dictionary containing different evaluation metrics for exploring the 
        columns and understanding how values in the dataset are distributed.

    """
    data_unique = {}
    data_category_count = {}
    dataset.info()
    data_head = dataset.head()
    data_tail = dataset.tail()
    data_mode = dataset.mode().iloc[0]
    data_descriptive_stats = dataset.describe()
    data_more_descriptive_stats = dataset.describe(include = "all", 
                                                   datetime_is_numeric=True)
    data_correlation_matrix = dataset.corr(numeric_only = True)
    data_distinct_count = dataset.nunique()
    data_count_duplicates = dataset.duplicated().sum()
    data_count_null = dataset.isnull().sum()
    data_total_null = dataset.isnull().sum().sum()
    for each_column in dataset.columns: # Loop through each column and get the unique values
        data_unique[each_column] = dataset[each_column].unique()
    for each_column in dataset.select_dtypes(object).columns: 
        # Loop through the categorical columns and count how many values are in each category
        data_category_count[each_column] = dataset[each_column].value_counts()
        
    if graphs == True:
        # Visuals
        dataset.hist(figsize = (25, 20), bins = 10)
        plt.figure(figsize = (15, 10))
        sns.heatmap(data_correlation_matrix, annot = True, cmap = 'coolwarm')
        plt.show()
        plt.figure(figsize = (50, 30))
        sns.pairplot(dataset) # Graph of correlation across each numerical feature
        plt.show()
    
    result = {"data_head": data_head,
              "data_tail": data_tail,
              "data_mode": data_mode,
              "data_descriptive_stats": data_descriptive_stats,
              "data_more_descriptive_stats": data_more_descriptive_stats,
              "data_correlation_matrix": data_correlation_matrix,
              "data_distinct_count": data_distinct_count,
              "data_count_duplicates": data_count_duplicates,
              "data_count_null": data_count_null,
              "data_total_null": data_total_null,
              "data_unique": data_unique,
              "data_category_count": data_category_count,
              }
    return result