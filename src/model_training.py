from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


def get_model(name: str, problem_type: str, random_state: int = 42):
    if problem_type == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=5000, solver="liblinear", random_state=random_state),
            "Decision Tree": DecisionTreeClassifier(random_state=random_state),
            "Random Forest": RandomForestClassifier(n_estimators=150, random_state=random_state, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
            "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5),
        }
    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=random_state),
            "Random Forest": RandomForestRegressor(n_estimators=150, random_state=random_state, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
            "K-Nearest Neighbours": KNeighborsRegressor(n_neighbors=5),
        }
    if name not in models:
        raise ValueError(f"Unknown model: {name}")
    return models[name]
