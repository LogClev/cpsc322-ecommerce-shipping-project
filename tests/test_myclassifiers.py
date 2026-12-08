
import mysklearn.myutils as utils
import mysklearn.myclassifiers as classifiers
import numpy as np

def test_random_attribute_subset():
    # F is less than available attributes
    attr_lst = ["att0", "att1", "att3", "att4"]
    F = 2
    subset = utils.random_attribute_subset(attr_lst, F)

    assert len(subset) == F
    assert len(set(subset)) == F

    for attr in subset:
        assert attr in attr_lst

    assert attr_lst == ["att0", "att1", "att3", "att4"]

    # F is greater than available attributes
    attr_lst = ["att0", "att1", "att3", "att4"]
    F = 5
    subset = utils.random_attribute_subset(attr_lst, F)

    assert len(subset) == len(attr_lst)
    assert len(set(subset)) == len(attr_lst)

    for attr in subset:
        assert attr in attr_lst

    assert attr_lst == ["att0", "att1", "att3", "att4"]

def test_select_best_trees():
    trees = ["tree1", "tree2", "tree3", "tree4", "tree5"]
    accuracies = [0.5, 0.98, 0.983, 0.7, 0.1]
    M = 3

    best_trees = utils.select_best_trees(trees, accuracies, M)

    assert len(best_trees) == M

    assert best_trees == ["tree3", "tree2", "tree4"]

    assert trees == ["tree1", "tree2", "tree3", "tree4", "tree5"]
    assert accuracies == [0.5, 0.98, 0.983, 0.7, 0.1]

def test_random_forest_fit():

    X_train_interview = [
        ["Senior", "Java", "no", "no"],
        ["Senior", "Java", "no", "yes"],
        ["Mid", "Python", "no", "no"],
        ["Junior", "Python", "no", "no"],
        ["Junior", "R", "yes", "no"],
        ["Junior", "R", "yes", "yes"],
        ["Mid", "R", "yes", "yes"],
        ["Senior", "Python", "no", "no"],
        ["Senior", "R", "yes", "no"],
        ["Junior", "Python", "yes", "no"],
        ["Senior", "Python", "yes", "yes"],
        ["Mid", "Python", "no", "yes"],
        ["Mid", "Java", "yes", "no"],
        ["Junior", "Python", "no", "yes"]
    ]
    y_train_interview = ["False", "False", "True", "True", "True", "False", "True", "False", "True", "True", "True", "True", "True", "False"]

    forest = classifiers.MyRandomForestClassifier()
    forest.fit(X_train_interview, y_train_interview, N=5, M=3, F=2, random_state=0)
    assert len(forest.trees) == 3
    assert forest.header == ["att0", "att1", "att2", "att3"]
    assert forest.X_remainder == X_train_interview
    assert forest.y_remainder == y_train_interview


def test_random_forest_predict():
    tree1 = [
    "Attribute", "att0",
    ["Value", "Junior", ["Leaf", "True", 5, 14]],
    ["Value", "Mid", ["Leaf", "True", 4, 14]],
    ["Value", "Senior", ["Leaf", "False", 5, 14]]
    ]

    tree2 = [
        "Attribute", "att2",
        ["Value", "no", ["Leaf", "False", 7, 14]],
        ["Value", "yes", ["Leaf", "True", 7, 14]]
    ]

    tree3 = [
        "Attribute", "att3",
        ["Value", "no", ["Leaf", "True", 8, 14]],
        ["Value", "yes", ["Leaf", "False", 6, 14]]
    ]

    forest = classifiers.MyRandomForestClassifier()
    forest.header = ["att0", "att1", "att2", "att3"]
    forest.trees = [tree1, tree2, tree3]

    X_test = [["Mid", "R", "no", "yes"], # True, False, False - FALSE
                ["Senior", "Python", "yes", "yes"], # False, True, False - FALSE
                ["Junior", "Java", "no", "no"]] # True, False, True - TRUE

    predictions = forest.predict(X_test)
    assert predictions == ["False", "False", "True"]

def test_kneighbors_classifier_kneighbors():
    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    knn_clf = classifiers.MyKNeighborsClassifier(n_neighbors=3)
    knn_clf.fit(X_train_class_example1,y_train_class_example1)
    idxs, dists = knn_clf.kneighbors([[0,1]])
    assert idxs == [[0,2,3]]

    X_train_class_example2 = [
        [3, 2],
        [6, 6],
        [4, 1],
        [4, 4],
        [1, 2],
        [2, 0],
        [0, 3],
        [1, 6]]

    y_train_class_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]

    knn_clf2 = classifiers.MyKNeighborsClassifier(n_neighbors=3)
    knn_clf.fit(X_train_class_example2,y_train_class_example2)
    idxs, dists = knn_clf.kneighbors([[3,5]])

    assert idxs == [[0,3,7]]

    X_train_bramer_example = [
    [0.8, 6.3],
    [1.4, 8.1],
    [2.1, 7.4],
    [2.6, 14.3],
    [6.8, 12.6],
    [8.8, 9.8],
    [9.2, 11.6],
    [10.8, 9.6],
    [11.8, 9.9],
    [12.4, 6.5],
    [12.8, 1.1],
    [14.0, 19.9],
    [14.2, 18.5],
    [15.6, 17.4],
    [15.8, 12.2],
    [16.6, 6.7],
    [17.4, 4.5],
    [18.2, 6.9],
    [19.0, 3.4],
    [19.6, 11.1]]

    y_train_bramer_example = ["-", "-", "-", "+", "-", "+", "-", "+", "+", "+", "-", "-", "-",\
           "-", "-", "+", "+", "+", "-", "+"]

    knn_clf3 = classifiers.MyKNeighborsClassifier(n_neighbors=5)
    knn_clf3.fit(X_train_bramer_example,y_train_bramer_example)
    idxs, dists = knn_clf3.kneighbors([[9.1,11.0]])

    assert idxs == [[4,5,6,7,8]]


def test_kneighbors_classifier_predict():
    X_train_class_example1 = [[1, 1], [1, 0], [0.33, 0], [0, 0]]
    y_train_class_example1 = ["bad", "bad", "good", "good"]

    knn_clf = classifiers.MyKNeighborsClassifier(n_neighbors=3)
    knn_clf.fit(X_train_class_example1,y_train_class_example1)
    preds = knn_clf.predict([[0,1]])
    assert preds == ['good']

    X_train_class_example2 = [
        [3, 2],
        [6, 6],
        [4, 1],
        [4, 4],
        [1, 2],
        [2, 0],
        [0, 3],
        [1, 6]]

    y_train_class_example2 = ["no", "yes", "no", "no", "yes", "no", "yes", "yes"]

    knn_clf2 = classifiers.MyKNeighborsClassifier(n_neighbors=3)
    knn_clf2.fit(X_train_class_example2,y_train_class_example2)
    preds = knn_clf2.predict([[3,5]])

    assert preds == ['no']

    X_train_bramer_example = [
    [0.8, 6.3],
    [1.4, 8.1],
    [2.1, 7.4],
    [2.6, 14.3],
    [6.8, 12.6],
    [8.8, 9.8],
    [9.2, 11.6],
    [10.8, 9.6],
    [11.8, 9.9],
    [12.4, 6.5],
    [12.8, 1.1],
    [14.0, 19.9],
    [14.2, 18.5],
    [15.6, 17.4],
    [15.8, 12.2],
    [16.6, 6.7],
    [17.4, 4.5],
    [18.2, 6.9],
    [19.0, 3.4],
    [19.6, 11.1]]

    y_train_bramer_example = ["-", "-", "-", "+", "-", "+", "-", "+", "+", "+", "-", "-", "-",\
            "-", "-", "+", "+", "+", "-", "+"]

    knn_clf3 = classifiers.MyKNeighborsClassifier(n_neighbors=5)
    knn_clf3.fit(X_train_bramer_example,y_train_bramer_example)
    preds = knn_clf3.predict([[9.1,11.0]])
    
    assert preds == ['+']



    