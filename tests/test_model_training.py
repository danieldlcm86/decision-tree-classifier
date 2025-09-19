import unittest
from src.model_training import train_model
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

class TestModelTraining(unittest.TestCase):

    def setUp(self):
        # Load the Iris dataset
        iris = load_iris()
        self.X = iris.data
        self.y = iris.target
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)

    def test_train_model(self):
        model = train_model(self.X_train, self.y_train)
        self.assertIsNotNone(model)
        self.assertEqual(model.__class__.__name__, 'DecisionTreeClassifier')

    def test_model_training_accuracy(self):
        model = train_model(self.X_train, self.y_train)
        accuracy = model.score(self.X_test, self.y_test)
        self.assertGreaterEqual(accuracy, 0.7)  # Assuming we expect at least 70% accuracy

if __name__ == '__main__':
    unittest.main()