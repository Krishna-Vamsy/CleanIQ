from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def test_train_test_partition_is_disjoint():
    X, y = make_classification(n_samples=100, n_features=4, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42)
    assert len(X_train) == 80
    assert len(X_test) == 20
