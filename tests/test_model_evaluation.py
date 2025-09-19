import unittest
from src.model_evaluation import evaluate_model
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

class TestModelEvaluation(unittest.TestCase):

    def setUp(self):
        # Load the Iris dataset
        iris = load_iris()
        self.X = iris.data
        self.y = iris.target
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
        
        # Train a DecisionTreeClassifier
        self.model = DecisionTreeClassifier()
        self.model.fit(self.X_train, self.y_train)

    def test_evaluate_model_accuracy(self):
        accuracy = evaluate_model(self.model, (self.X_test, self.y_test))
        self.assertGreaterEqual(accuracy, 0.0)
        self.assertLessEqual(accuracy, 1.0)

if __name__ == '__main__':
    unittest.main()