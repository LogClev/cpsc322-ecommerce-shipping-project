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



    