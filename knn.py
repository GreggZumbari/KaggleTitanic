import numpy as np
import pandas as pd
import time

def main():
    # Load training and test data as numpy matrices 
    train_X, train_y, test_X = load_data()

    # Search over possible settings of k
    print("Performing 4-fold cross validation")
    for k in [1,3,5,7,9,49,99,999,4999]:
        print("Testing k = " + str(k))
        t0 = time.time()

        #######################################
        # Compute train accuracy using whole set
        #######################################
        pred_y = predict(train_X, train_y, train_X, k)
        train_acc = compute_accuracy(train_y, pred_y)

        #######################################
        # Compute 4-fold cross validation accuracy
        #######################################
        val_acc, val_acc_var = cross_validation(train_X, train_y, num_folds=4, k=k)
        
        t1 = time.time()
        print("k = {:5d} -- train acc = {:.2f}%  val acc = {:.2f}% ({:.4f})\t\t[exe_time = {:.2f}]".format(k, train_acc*100, val_acc*100, val_acc_var*100, t1-t0))
    
    #######################################


    # set your best k value and then run on the test set
    best_k = 5

    # Make predictions on test set
    pred_test_y = predict(train_X, train_y, test_X, best_k)    
    
    # add index and header then save to file
    test = pd.read_csv("test.csv")

    submission = pd.DataFrame({
        "PassengerId": test["PassengerId"],
        "Survived": pred_test_y.flatten()
    })

    submission.to_csv("submission.csv", index=False)

######################################################################
# get_nearest_neighbors 
######################################################################
# Finds and returns the index of the k examples nearest to
# the query point. Here, nearest is defined as having the 
# lowest Euclidean distance. This function does the bulk of the
# computation in kNN. As described in the homework, you'll want
# to use efficient computation to get this done. Check out 
# the documentaiton for np.linalg.norm (with axis=1) and broadcasting
# in numpy. 
#
# Input: 
#   example_set --  a n-by-d matrix of examples where each row
#                   corresponds to a single d-dimensional example
#
#   query --    a 1-by-d vector representing a single example
#
#   k --        the number of neighbors to return
#
# Output:
#   idx_of_nearest --   a k-by- list of indices for the nearest k
#                       neighbors of the query point
######################################################################

def get_nearest_neighbors(example_set, query, k):
    # Calculate Euclidian Distances
    euclidian_distances = np.linalg.norm(example_set - query, axis=1)
    
    # Get the k nearest neighbors by index & return them
    idx_of_nearest = (np.argsort(euclidian_distances)[:k]).tolist() # Converted from numpy array to list
    return idx_of_nearest

######################################################################
# knn_classify_point 
######################################################################
# Runs a kNN classifier on the query point
#
# Input: 
#   examples_X --  a n-by-d matrix of examples where each row
#                   corresponds to a single d-dimensional example
#
#   examples_Y --  a n-by-1 vector of example class labels
#
#   query --    a 1-by-d vector representing a single example
#
#   k --        the number of neighbors to return
#
# Output:
#   predicted_label --   either 0 or 1 corresponding to the predicted
#                        class of the query based on the neighbors
######################################################################

def knn_classify_point(examples_X, examples_Y, query, k):
    knn = get_nearest_neighbors(examples_X, query, k)   # k Nearest Neighbors
    knn_labels = examples_Y[knn].flatten()              # k Nearest Neighbors (labels)
    class_count = np.bincount(knn_labels.astype(int))   # Count occurrences of each class
    predicted_label = np.argmax(class_count)            # The class with the highest count (return this)

    return predicted_label

######################################################################
# cross_validation 
######################################################################
# Runs K-fold cross validation on our training data.
#
# Input: 
#   train_X --  a n-by-d matrix of examples where each row
#                   corresponds to a single d-dimensional example
#
#   train_y --  a n-by-1 vector of example class labels
#
# Output:
#   avg_val_acc --      the average validation accuracy across the folds
#   var_val_acc --      the variance of validation accuracy across the folds
######################################################################

def cross_validation(train_X, train_y, num_folds=4, k=1):
    n = len(train_X)                                    # Length of the training data
    fold_size = n // num_folds                          # num of samples per fold

    # Create a list of indices that's shuffled (Line of code adapted from this tutorial: https://www.geeksforgeeks.org/numpy-random-shuffle-in-python/)
    data_index_list = np.arange(n)
    np.random.shuffle(data_index_list)

    accuracy_list = []

    # Perform cross validation, where the data is randomly selected for each fold (each fold's data is 1/4 partitions of the indices in data_index_list)
    for fold in range(num_folds):
        l = fold * fold_size            # Left bound of the current fold
        r = (fold + 1) * fold_size      # Right bound of the current fold

        val = data_index_list[l:r]                                          # Validation indices (everything in the fold)
        train = np.concatenate((data_index_list[:l], data_index_list[r:]))  # Training indices (everything NOT in the fold)

        pred_y = predict(train_X[train], train_y[train], train_X[val], k)
        accuracy = compute_accuracy(train_y[val], pred_y)
        accuracy_list.append(accuracy)

    # Parse and return results
    avg_val_acc = np.mean(accuracy_list)
    var_val_acc = np.var(accuracy_list)
    return avg_val_acc, var_val_acc

##################################################################
# Instructor Provided Code, Don't need to modify but should read
##################################################################


######################################################################
# compute_accuracy 
######################################################################
# Runs a kNN classifier on the query point
#
# Input: 
#   true_y --  a n-by-1 vector where each value corresponds to 
#              the true label of an example
#
#   predicted_y --  a n-by-1 vector where each value corresponds
#                to the predicted label of an example
#
# Output:
#   predicted_label --   the fraction of predicted labels that match 
#                        the true labels
######################################################################

def compute_accuracy(true_y, predicted_y):
    accuracy = np.mean(true_y == predicted_y)
    return accuracy

######################################################################
# Runs a kNN classifier on every query in a matrix of queries
#
# Input: 
#   examples_X --  a n-by-d matrix of examples where each row
#                   corresponds to a single d-dimensional example
#
#   examples_Y --  a n-by-1 vector of example class labels
#
#   queries_X --    a m-by-d matrix representing a set of queries 
#
#   k --        the number of neighbors to return
#
# Output:
#   predicted_y --   a m-by-1 vector of predicted class labels
######################################################################

def predict(examples_X, examples_y, queries_X, k): 
    # For each query, run a knn classifier
    predicted_y = [knn_classify_point(examples_X, examples_y, query, k) for query in queries_X]

    return np.array(predicted_y,dtype=int)[:,np.newaxis]

# Load data
def load_data():
    # Get the raw data
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

    ######################################################
    # Parse the data into all-numerical values
    ######################################################
    # Convert each Name to a numerical value based on alphabetical order
    train["Name"] = train["Name"].map(name_to_number)
    test["Name"] = test["Name"].map(name_to_number)

    # Convert each Sex to a boolean value (male = 0, female = 1)
    train["Sex"] = train["Sex"].map({
        "male": 0,
        "female": 1
    })
    test["Sex"] = test["Sex"].map({
        "male": 0,
        "female": 1
    })

    # Convert Embarked to numerical values
    train["Embarked"] = train["Embarked"].map({
        "S": 0,
        "C": 1,
        "Q": 2
    })
    test["Embarked"] = test["Embarked"].map({
        "S": 0,
        "C": 1,
        "Q": 2
    })

    # Separate the Cabin column into Cabin floor and Cabin number
    train[["Cabin_Floor", "Cabin_Number"]] = train["Cabin"].str.extract(r"([A-Z])(\d+)", expand=True)
    test[["Cabin_Floor", "Cabin_Number"]] = test["Cabin"].str.extract(r"([A-Z])(\d+)", expand=True)

    # Convert Cabin_Floor to numerical values
    train["Cabin_Floor"] = train["Cabin_Floor"].map({
        "A": 0,
        "B": 1,
        "C": 2,
        "D": 3,
        "E": 4,
        "F": 5,
        "G": 6,
        "H": 7
    })
    test["Cabin_Floor"] = test["Cabin_Floor"].map({
        "A": 0,
        "B": 1,
        "C": 2,
        "D": 3,
        "E": 4,
        "F": 5,
        "G": 6,
        "H": 7
    })

    # Convert Cabin_Number from strings to numbers
    train["Cabin_Number"] = pd.to_numeric(train["Cabin_Number"])
    test["Cabin_Number"] = pd.to_numeric(test["Cabin_Number"])

    # Set Cabin column to be a boolean for if that person has a cabin
    train["Cabin"] = train["Cabin"].notnull()
    test["Cabin"] = test["Cabin"].notnull()

    # Drop ticket number because I don't think it's useful
    train = train.drop(columns=["Ticket"])
    test = test.drop(columns=["Ticket"])

    # Any missing values in any column are filled with the median for that column
    train = train.fillna(train.median())
    test = test.fillna(test.median())

    train_y = train["Survived"].to_numpy()
    train_y = train_y[:, np.newaxis]
    train_X = train.drop(columns=["Survived", "PassengerId"]).to_numpy()
    test_X = test.drop(columns=["PassengerId"]).to_numpy()

    print(f"train_X: \n{train_X[3]}")
    print(f"train_y: \n{train_y[3]}")
    print(f"test_X: \n{test_X[3]}")
    return train_X.astype(float), train_y.astype(int), test_X.astype(float)

# Converts a name to a numerical value based on alphabetical order
def name_to_number(name):
    first = ord(name[0].lower()) - ord('a')
    second = ord(name[1].lower()) - ord('a')
    return first * second


    
if __name__ == "__main__":
    main()