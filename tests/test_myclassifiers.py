import mysklearn.myutils as utils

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


    