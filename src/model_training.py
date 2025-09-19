def train_decision_tree_classifier(X_train, y_train):
    from sklearn.tree import DecisionTreeClassifier

    # Initialize the Decision Tree Classifier
    model = DecisionTreeClassifier()

    # Fit the model on the training data
    model.fit(X_train, y_train)

    return model