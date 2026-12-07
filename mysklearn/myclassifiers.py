from . import myutils
from . import myevaluation
import numpy as np

class MyNaiveBayesClassifier:
    """Represents a Naive Bayes classifier.

    Attributes:
        priors(YOU CHOOSE THE MOST APPROPRIATE TYPE): The prior probabilities computed for each
            label in the training set.
        conditionals(YOU CHOOSE THE MOST APPROPRIATE TYPE): The conditional probabilities computed for each
            attribute value/label pair in the training set.

    Notes:
        Loosely based on sklearn's Naive Bayes classifiers: https://scikit-learn.org/stable/modules/naive_bayes.html
        You may add additional instance attributes if you would like, just be sure to update this docstring
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyNaiveBayesClassifier.
        """
        self.priors = None
        self.conditionals = None

    def fit(self, X_train, y_train):
        """Fits a Naive Bayes classifier to X_train and y_train.

        Args:
            X_train(list of list of obj): The list of training instances (samples)
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since Naive Bayes is an eager learning algorithm, this method computes the prior probabilities
                and the conditional probabilities for the training data.
            You are free to choose the most appropriate data structures for storing the priors
                and conditionals.
        """
        # Store prior probabilities of classes in dictionary
        # Store conditionals in a nested dict

        # stores the number of instances in each class
        class_occurences = {}
        for value in y_train:
            if value in class_occurences:
                class_occurences[value] += 1
            else:
                class_occurences[value] = 1

        # Creating priors dictionary
        self.priors = class_occurences.copy()
        for key, value in self.priors.items():
            self.priors[key] = self.priors[key] / len(y_train)

        # Creating conditionals nested dict (empty to start)
        self.conditionals = {}
        for clss in class_occurences:
            self.conditionals[clss] = {}

            for i in range(len(X_train[0])):
                self.conditionals[clss][i] = {}

                for row in X_train:
                    value = row[i]
                    self.conditionals[clss][i][value] = 0

        # Update the conditionals dict with the whole counts
        for i, row in enumerate(X_train):
            curr_class = y_train[i]

            for j, attr in enumerate(row):
                self.conditionals[curr_class][j][attr] += 1

        # Change the whole counts to probs
        for clss in self.conditionals:
            clss_total = class_occurences[clss]
            for attr in self.conditionals[clss]:
                for value in self.conditionals[clss][attr]:
                    self.conditionals[clss][attr][value] = self.conditionals[clss][attr][value] / clss_total

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        y_predicted = []

        for instance in X_test:
            # Stores the probabilities of each class for instance
            probs = []

            # key is the class, value is the actual prior prob
            for key, value in self.priors.items():
                prob = value

                # go through each instance's attributes
                for i, attr in enumerate(instance):
                    prob *= self.conditionals[key][i].get(attr, 0)

                probs.append(prob)

            mx_prob = max(probs)
            ind_mx = probs.index(mx_prob)
            predicted_key = list(self.priors.keys())[ind_mx]
            y_predicted.append(predicted_key)

        return y_predicted


class MyDecisionTreeClassifier:
    """Represents a decision tree classifier.

    Attributes:
        X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples
        tree(nested list): The extracted tree model.

    Notes:
        Loosely based on sklearn's DecisionTreeClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
    """
    def __init__(self):
        """Initializer for MyDecisionTreeClassifier.
        """
        self.X_train = None
        self.y_train = None
        self.tree = None
        self.header = None

    def fit(self, X_train, y_train):
        """Fits a decision tree classifier to X_train and y_train using the TDIDT
        (top down induction of decision tree) algorithm.

        Args:
            X_train(list of list of obj): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since TDIDT is an eager learning algorithm, this method builds a decision tree model
                from the training data.
            Build a decision tree using the nested list representation described in class.
            On a majority vote tie, choose first attribute value based on attribute domain ordering.
            Store the tree in the tree attribute.
            Use attribute indexes to construct default attribute names (e.g. "att0", "att1", ...).
        """
        self.X_train = X_train
        self.y_train = y_train

        self.header = ["att" + str(i) for i in range(len(X_train[0]))]

        # want class labels to travel with instances
        # combine y and X into train

        train = []
        for i, instance in enumerate(X_train):
            combined_instance = instance + [y_train[i]]
            train.append(combined_instance)

        attribute_values = myutils.get_attribute_unique_values(X_train, self.header)

        self.tree = myutils.tdidt(train,
                                  self.header.copy(),
                                  self.header,
                                  attribute_values,
                                  len(train)
                                  )

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of obj): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        predictions = []

        for instance in X_test:
            prediction = myutils.tdidt_predict(self.tree, instance, self.header)
            predictions.append(prediction)

        return predictions

    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Prints the decision rules from the tree in the format
        "IF att == val AND ... THEN class = label", one rule on each line.

        Args:
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).
            class_name(str): A string to use for the class name in the decision rules
                ("class" if a string is not provided and the default name "class" should be used).
        """
        myutils.tdidt_print_rules(self.tree, [], self.header, attribute_names, class_name)


class MyRandomForestClassifier:
    """Represents a random forest classifier that uses an ensemble of
    randomized decision trees to classify instances.

    Generates N decision trees using bootstrap samples of the remainder
    set, considering F randomly selected available attributes at each
    split. The M trees with the highest validation accuracies are
    retained in the final forest. Predictions are made through majority
    voting across the retained decision trees.

    Attributes:
        X_remainder (list of list of obj): The instances used to
            generate bootstrap samples.
        y_remainder (list of obj): The corresponding class labels
            for the remainder set.
        trees (list): The M highest-performing decision trees,
            stored in nested list format.
        header (list of str): The generic attribute names
            (e.g. "att0", "att1", ...).
    """
    
    def __init__(self):
        """Initializer for MyRandomForestClassifier.
        """
        self.X_remainder = None
        self.y_remainder = None
        self.trees = None
        self.header = None

    # N is the overall number of trees generated
    # M is the number of best trees chosen
    # F is the size of attribute subsets
    def fit(self, X_remainder, y_remainder, N, M, F, random_state=None):
        
        if random_state is not None:
            np.random.seed(random_state)

        self.X_remainder = X_remainder
        self.y_remainder = y_remainder

        self.header = ["att" + str(i) for i in range(len(X_remainder[0]))]

        attribute_values = myutils.get_attribute_unique_values(X_remainder, self.header)

        trees = []
        accuracies = []

        for _ in range(N):
            train = []
            
            X_train, X_validation, y_train, y_validation = myevaluation.bootstrap_sample(X_remainder, y_remainder)
            
            while len(X_validation) == 0:
                X_train, X_validation, y_train, y_validation = myevaluation.bootstrap_sample(X_remainder, y_remainder)
            
            for i, instance in enumerate(X_train):
                combined_instance = instance + [y_train[i]]
                train.append(combined_instance)

            tree = myutils.tdidt(train, 
                                 self.header.copy(), 
                                 self.header, 
                                 attribute_values, 
                                 len(train), 
                                 F)
            trees.append(tree)
            
            predictions = []
            for instance in X_validation:
                prediction = myutils.tdidt_predict(tree, instance, self.header)
                predictions.append(prediction)
                
            accuracy = myevaluation.accuracy_score(y_validation, predictions)
            accuracies.append(accuracy)
            
        self.trees = myutils.select_best_trees(trees, accuracies, M)

    def predict(self, X_test):
        final_predictions = []

        for instance in X_test:
            predictions = []
            for tree in self.trees:
                prediction = myutils.tdidt_predict(tree, instance, self.header)
                predictions.append(prediction)
            overall_prediction = max(predictions, key=predictions.count)
            final_predictions.append(overall_prediction)        

        return final_predictions

    def print_decision_rules(self, attribute_names=None, class_name="class"):
        """Prints the decision rules from the tree in the format
        "IF att == val AND ... THEN class = label", one rule on each line.

        Args:
            attribute_names(list of str or None): A list of attribute names to use in the decision rules
                (None if a list is not provided and the default attribute names based on indexes
                (e.g. "att0", "att1", ...) should be used).
            class_name(str): A string to use for the class name in the decision rules
                ("class" if a string is not provided and the default name "class" should be used).
        """
        for i, tree in enumerate(self.trees):
            print(f"Tree {i} Rules:")
            myutils.tdidt_print_rules(tree, [], self.header, attribute_names, class_name)
            print("")

class MyKNeighborsClassifier:
    """Represents a simple k nearest neighbors classifier.

    Attributes:
        n_neighbors(int): number of k neighbors
        X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
        y_train(list of obj): The target y values (parallel to X_train).
            The shape of y_train is n_samples

    Notes:
        Loosely based on sklearn's KNeighborsClassifier:
            https://scikit-learn.org/stable/modules/generated/sklearn.neighbors.KNeighborsClassifier.html
        Terminology: instance = sample = row and attribute = feature = column
        Assumes data has been properly normalized before use.
    """
    def __init__(self, n_neighbors=3):
        """Initializer for MyKNeighborsClassifier.

        Args:
            n_neighbors(int): number of k neighbors
        """
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """Fits a kNN classifier to X_train and y_train.

        Args:
            X_train(list of list of numeric vals): The list of training instances (samples).
                The shape of X_train is (n_train_samples, n_features)
            y_train(list of obj): The target y values (parallel to X_train)
                The shape of y_train is n_train_samples

        Notes:
            Since kNN is a lazy learning algorithm, this method just stores X_train and y_train
        """
        self.X_train = X_train
        self.y_train = y_train

        
    def kneighbors(self, X_test):
        """Determines the k closes neighbors of each test instance.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            distances(list of list of float): 2D list of k nearest neighbor distances
                for each instance in X_test
            neighbor_indices(list of list of int): 2D list of k nearest neighbor
                indices in X_train (parallel to distances)
        """
        big_dist_list = []
        # compute list of distances for each instance. Each attribute
        # in X_test compared to each attribute in X_train

        for test in range(len(X_test)):
            instance_distances = []
            for attr in range(len(X_test[test])):
                attr_distances = []
                for inst in range(len(self.X_train)):
                    squared_dist = (abs(X_test[test][attr]-self.X_train[inst][attr]))**2
                    attr_distances.append(squared_dist)
                instance_distances.append(attr_distances)
            big_dist_list.append(instance_distances)

        regrouped_distances = []
        # transpose the last two rows
        for instance_distances in big_dist_list:
            regrouped = [list(train_inst) for train_inst in zip(*instance_distances)]
            regrouped_distances.append(regrouped)

        total_dist_list =[]
        # computing euclidian distance for each attribute and instance

        for x_test in range(len(regrouped_distances)):
            medium_dist_list=[]
            for attr in range(len(regrouped_distances[x_test])):
                total_dist = np.sqrt(sum(regrouped_distances[x_test][attr]))
                medium_dist_list.append(total_dist)
            total_dist_list.append(medium_dist_list)

        # finding the k closest neighbors 
        large_dist_list = []
        large_index_list = []
        for x_test in range(len(total_dist_list)):
            index_list = []
            dist_list = []
            for i in range(len(total_dist_list[x_test])):
                if len(total_dist_list[x_test]) < self.n_neighbors:
                    print('Invalid Dimensions for kNN...')
                else:
                    if len(index_list) == self.n_neighbors:
                        if total_dist_list[x_test][i] < max(dist_list):
                            maximum = max(dist_list)
                            idx = dist_list.index(maximum)
                            dist_list.pop(idx)
                            index_list.pop(idx)
                            dist_list.append(total_dist_list[x_test][i])
                            index_list.append(i)

                    else:
                        index_list.append(i)
                        dist_list.append(total_dist_list[x_test][i])
            large_dist_list.append(dist_list)
            large_index_list.append(index_list)

        return large_index_list,large_dist_list

    def predict(self, X_test):
        """Makes predictions for test instances in X_test.

        Args:
            X_test(list of list of numeric vals): The list of testing samples
                The shape of X_test is (n_test_samples, n_features)

        Returns:
            y_predicted(list of obj): The predicted target y values (parallel to X_test)
        """
        idxs, dists = self.kneighbors(X_test)
        all_y_vals = []
        for x_test in range(len(idxs)):
            y_vals = []
            for idx in (idxs[x_test]):
                y_vals.append(self.y_train[idx])
            all_y_vals.append(y_vals)

        preds_list = []
        for val in range(len(all_y_vals)):
            value_dict = {}
            for i in all_y_vals[val]:
                if i in value_dict.keys():
                    value_dict[i] = value_dict[i]+1
                else:
                    value_dict.setdefault(i,1)
            pred = max(value_dict,key=value_dict.get)
            preds_list.append(pred)



        return preds_list
