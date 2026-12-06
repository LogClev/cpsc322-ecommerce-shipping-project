"Provides reusable utility functions"
import math
from typing import Any
import mysklearn.myevaluation as eval
import mysklearn.myclassifiers as classifiers
import numpy as np
import copy

def get_value_counts(values: list) -> dict:
    """
    Count the frequency of each unique value in a list.

    Args:
        values (list): List of attribute values.

    Returns:
        dict: Dictionary mapping each unique value to its frequency.
    """
    value_count_dict = {}

    for value in values:
        if value in value_count_dict:
            value_count_dict[value] += 1
        else:
            value_count_dict[value] = 1

    return value_count_dict

def get_discretized_bounds(values: list, num_buckets: int = 3) -> list[float]:
    """Computes equal-width boundaries for discretizing numerical values.

    Args:
        values(list of int or float): The numerical values used to calculate
            the discretization boundaries.
        num_buckets(int): The number of buckets to divide the values into.
            Defaults to 3.

    Returns:
        bounds(list of float): The sorted boundaries separating the buckets.
            The number of boundaries is num_buckets - 1.
    """

    bounds = []
    mx = max(values)
    mn = min(values)

    rnge = mx - mn
    bucket_width = rnge / num_buckets

    curr = mn
    while len(bounds) != num_buckets - 1:
        curr += bucket_width
        bounds.append(curr)

    return bounds

def give_discretized_value(value: float, bounds: list, labels: list) -> str:
    """Assigns a categorical label to a numerical value using given boundaries.

    Args:
        value(float): The numerical value to discretize.
        bounds(list of float): The sorted boundaries separating the buckets.
        labels(list of str): The category labels corresponding to the buckets.
            Must contain one more label than the number of boundaries.

    Returns:
        label(str): The categorical label assigned to the numerical value
    """
    
    for i, bound in enumerate(bounds):
        if value < bound:
            return labels[i]

    return labels[-1]

def y_n_pie_chart(y,idx_list):
    """
    Splits one vector into two, one for the positive class and one for the negative class. 
    """
    on_time = [] 
    delayed = []

    for i in idx_list:
        if y[i] == 1:
            delayed.append(i)
        elif y[i] == 0:
            on_time.append(i)


    return delayed,on_time

def encode_warehouses(X):
    """
    Encodes the warehouse column of the dataset using One-Hot Encoding
    """
    warehouse_dict = {'A':[],'B':[],'C':[],'D':[],'F':[]}

    for instance in range(len(X)):
       for key in warehouse_dict.keys():
            if key == X[instance][0]:
                warehouse_dict[key].append(1)
            else:
                warehouse_dict[key].append(0)
    return warehouse_dict

def encode_shipping_method(X):
    """
    Encodes the shipping method column of the dataset using One-Hot Encoding.
    """
    shipping_method_dict = {'Flight':[],'Ship':[],'Road':[]}
    for instance in range(len(X)):
        for key in shipping_method_dict.keys():
            if key == X[instance][1]:
                shipping_method_dict[key].append(1)
            else:
                shipping_method_dict[key].append(0)
    return shipping_method_dict

def encode_importance(X):
    """
    Encodes the importance column of the dataset using ordinal encoding.
    """
    encoded_importance = []

    for instance in range(len(X)):
        if X[instance][4] == 'low':
            encoded_importance.append(0)
        elif X[instance][4] == 'medium':
            encoded_importance.append(1)
        else:
            encoded_importance.append(2)

    return encoded_importance

def encode_m_f(X):
    """
    Encodes the M/F column of the dataset, with 1 indicating Male and 0 indicating Female.
    """
    encoded_m_f =[]
    for instance in range(len(X)):
        if X[instance][5] == 'M':
            encoded_m_f.append(1)
        else:
            encoded_m_f.append(0)

    return encoded_m_f
        
def normalize(values:list):
    """
    Normalizes a vector using Min-Max Scaling
    """
    normalized_values = []
    maximum = max(values)
    minimum = min(values)
    range = maximum-minimum

    for val in values:
        normalized_values.append((val-minimum)/range)

    return normalized_values

def get_attribute_unique_values(X_train, header) -> dict:
    """
    Finds unique values of each attribute
    Returns a dict with attribute name as the key
    and sorted unique values (list) as value
    """
    unique_vals = {}
    for i, col_name in enumerate(header):
        values = []
        for j in range(len(X_train)):
            curr_value = X_train[j][i]
            if curr_value not in values:
                values.append(curr_value)

        values.sort()
        unique_vals[col_name] = values

    return unique_vals

def compute_entropy(class_labels) -> float:
    """
    Calculates entropy of a partition given the
    current class labels
    """
    entropy = 0
    labels_occurence_dict = {}
    total = len(class_labels)
    for label in class_labels:
        if label not in labels_occurence_dict:
            labels_occurence_dict[label] = 1
        else:
            labels_occurence_dict[label] += 1

    for clss in labels_occurence_dict:
        clss_prob = labels_occurence_dict[clss] / total
        entropy += clss_prob * math.log2(clss_prob)

    entropy *= -1

    return entropy

def partition_instances(instances, split_attribute, header, attribute_values) -> dict:
    """
    Creates a dict of attribute values (keys)
    with corresponding instances (values)
    based on a split attribute
    """
    split_index = header.index(split_attribute)

    partititons = {}
    for val in attribute_values[split_attribute]:
        partititons[val] = []

    for instance in instances:
        partititons[instance[split_index]].append(instance)

    return partititons

def select_attribute(instances, available_attributes, header, attribute_values) -> Any:
    """
    Select the attribute that leads to the lowest
    resulting entropy after partitioning
    """
    curr_min = [None, float("inf")]
    total_instances = len(instances)

    for attr in available_attributes:
        new_entropy = 0
        partitions = partition_instances(instances, attr, header, attribute_values)
        for _, partitioned_instances in partitions.items():
            clss_labels = []
            for instance in partitioned_instances:
                clss_labels.append(instance[-1])
            pre_weighted_entropy = compute_entropy(clss_labels)
            weight = len(partitioned_instances) / total_instances
            weighted_entropy = weight * pre_weighted_entropy
            new_entropy += weighted_entropy

        if new_entropy < curr_min[1]:
            curr_min = [attr, new_entropy]

    return curr_min[0]

def all_same_class(instances) -> bool:
    """
    Checks if all provided instances share the
    same class
    """
    if len(instances) == 0:
        return False
    
    first_class = instances[0][-1]
    for i in range(1, len(instances)):
        if instances[i][-1] != first_class:
            return False

    return True


def majority_vote(instances):
    """
    Returns the majority vote of the instances classes
    """
    majority = [None, 0]
    clss_occurrences = {}
    for instance in instances:
        if instance[-1] not in clss_occurrences:
            clss_occurrences[instance[-1]] = 1
        else:
            clss_occurrences[instance[-1]] += 1

    for clss, count in clss_occurrences.items():
        if count == majority[1] and clss < majority[0]:
            majority = [clss, count]

        elif count > majority[1]:
            majority = [clss, count]

    return majority[0]


# Returns a nested list using recursion
def tdidt(instances, available_attributes, header, attribute_values, parent_size, F=None) -> list:
    """
    Recursive builds decision tree in tdidt format
    """
    if F is None:
        best_attr = select_attribute(instances, available_attributes, header, attribute_values)
        available_attributes.remove(best_attr)

    else:
        attr_subset = random_attribute_subset(available_attributes, F)
        best_attr = select_attribute(instances, attr_subset, header, attribute_values)
        available_attributes.remove(best_attr)

    tree = ["Attribute", best_attr]
    partitions = partition_instances(instances, best_attr, header, attribute_values)

    for value, partitioned_instances in partitions.items():
        subtree = ["Value", value]

        # check case 1 (all same class)
        if all_same_class(partitioned_instances):
            leaf = ["Leaf",
                    partitioned_instances[0][-1],
                    len(partitioned_instances),
                    len(instances)
                    ]
            subtree.append(leaf)

        # check case 2 (no more availlable attributes
        # to split on)
        elif (len(partitioned_instances) > 0 and
              len(available_attributes) == 0):
            majority_clss = majority_vote(partitioned_instances)
            leaf = ["Leaf", 
                    majority_clss,
                    len(partitioned_instances),
                    len(instances)
                    ]
            subtree.append(leaf)

        # check case 3 (an empty partition)
        # need to backtrack and create a leaf
        elif len(partitioned_instances) == 0:
            majority_clss = majority_vote(instances)
            leaf = ["Leaf",
                    majority_clss,
                    len(instances),
                    parent_size
                    ]
            return leaf

        # we need to continue building subtrees
        else:
            subsubtree = tdidt(partitioned_instances,
                            available_attributes.copy(),
                            header,
                            attribute_values,
                            len(instances),
                            F
                            )
            subtree.append(subsubtree)

        tree.append(subtree)

    return tree

def tdidt_predict(tree, instance, header) -> Any:
    """
    Makes a prediction of an instance's class
    given a tree
    """
    # reached a leaf
    if tree[0] == "Leaf":
        return tree[1]

    # splitting on an attribute
    split_attr = tree[1]
    split_attr_ind = header.index(split_attr)
    instance_value = instance[split_attr_ind]

    # loop through following branches
    for branch in tree[2:]:
        if branch[1] == instance_value:
            return tdidt_predict(branch[2], instance, header)


def tdidt_print_rules(tree, conditions, header, attribute_names, class_name):
    """
    Prints the decision tree rules as the tree is
    recursively navigated
    """
    if tree[0] == "Leaf":
        rule = " AND ".join(conditions)
        print(f"IF {rule} THEN {class_name} = {tree[1]}")
        return

    # splitting on an attribute
    split_attr = tree[1]
    if attribute_names is None:
        display_name = split_attr
    else:
        split_attr_index = header.index(split_attr)
        display_name = attribute_names[split_attr_index]

    # Loop through all branches
    for branch in tree[2:]:
        condition = f"{display_name} == {branch[1]}"
        new_conditions = conditions + [condition]
        tdidt_print_rules(branch[2], new_conditions, header, attribute_names, class_name)


def get_input_subset(X, needed_attributes, header) -> list:
    """
    Creates an input subset given a list of subset attributes
    """
    needed_indexes = []
    for needed in needed_attributes:
        ind = header.index(needed)
        needed_indexes.append(ind)

    X_subset = []
    for instance in X:
        instance_sub = []
        for ind in needed_indexes:
            instance_sub.append(instance[ind])
        X_subset.append(instance_sub)

    return X_subset

# F is the attribute subset size
def random_attribute_subset(available_attributes, F):
    """
    Gives a subset of available attributes based 
    on hyperparamter F (if smaller than the num
    of available attributes)
    """
    F = min(len(available_attributes), F)
    return np.random.choice(available_attributes, 
                            F, 
                            replace=False).tolist()

# M is the number of best trees selected
def select_best_trees(trees, accuracies, M):
    """
    Chooses best trees from list based on hyperparameter M
    and corresponding tree accuracies
    """
    best_trees = []
    trees_cpy = trees.copy()
    accuracies_cpy = accuracies.copy()
    
    for _ in range(M):
        mx = max(accuracies_cpy)
        mx_index = accuracies_cpy.index(mx)
        accuracies_cpy.pop(mx_index)
        curr_best = trees_cpy.pop(mx_index)
        best_trees.append(curr_best)
    
    return best_trees


def evaluate_random_forest(X, y, attributes, N, M, F, runs=5,):
    """
    Repeatedly runs random forest model at specific
    hyperparameter tunings. Returns the average model
    accuracies and a list of confusion matrices.
    Ensures stratified subsample and fit per run
    utilize the same random state for equal testing.
    """
    accuracy_total = 0
    confusion_matrices = []


    for run in range(runs):
        forest = classifiers.MyRandomForestClassifier()
        remainder_ind, test_ind = eval.random_stratified_subsample(X, y, 1/3, run + 1)
        X_remainder = []
        y_remainder = []
        X_test = []
        y_test = []

        for ind_r in remainder_ind:
            X_remainder.append(X[ind_r])
            y_remainder.append(y[ind_r])

        for ind_t in test_ind:
            X_test.append(X[ind_t])
            y_test.append(y[ind_t])

        X_remainder_discrete, X_test_discrete = discretize_data(X_remainder, 
                                                                X_test, 
                                                                attributes)

        forest.fit(X_remainder_discrete, y_remainder, N, M, F, run + 1)
        predictions = forest.predict(X_test_discrete)

        accuracy = eval.accuracy_score(y_test, predictions)
        accuracy_total += accuracy

        confusion_matrix = eval.confusion_matrix(y_test, predictions, [0, 1])
        confusion_matrices.append(confusion_matrix)

    average_accuracy = accuracy_total / runs

    return average_accuracy, confusion_matrices


def discretize_data(X_train, X_test, attributes):
    X_train_discrete = copy.deepcopy(X_train)
    X_test_discrete = copy.deepcopy(X_test)

    for index, labels in attributes:
        values = [row[index] for row in X_train]
        bounds = get_discretized_bounds(values, len(labels))

        for row in X_train_discrete:
            row[index] = give_discretized_value(
                row[index], bounds, labels
            )

        for row in X_test_discrete:
            row[index] = give_discretized_value(
                row[index], bounds, labels
            )

    return X_train_discrete, X_test_discrete

    