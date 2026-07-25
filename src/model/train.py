# MLOPS Stage-1: Data Preparation & Training

"""Training a Decision Tree on the Iris dataset with GridSearchCV,
then exporting the best model as a compressed pickle (joblib)."""

import json
from datetime import datetime
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier



MODELS_DIR = Path("src/data")


def get_dataframe():
    """Load Iris as a DataFrame (X) and the target array (Y) from the SAME
    source, so there's no risk of X/Y coming from two different datasets
    with mismatched row order."""
    iris = load_iris(as_frame=True)
    X = iris.data          # DataFrame of 4 numeric features
    Y = iris.target        # Series of encoded labels (0,1,2)
    class_names = list(iris.target_names)
    return X, Y, class_names



# Splitting the Dataset and the performing the cross validation
def train_test_split_dataset():
    X, Y, class_names = get_dataframe()

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y,
        test_size=0.2,
        random_state=42,
        stratify=Y,  # keep class balance across train/test
    )

    param_grid = {
        "max_depth": [3, 5, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "criterion": ["gini", "entropy"],
    }

    dt = DecisionTreeClassifier(random_state=42)

    grid = GridSearchCV(
        estimator=dt,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid.fit(X_train, Y_train)

    print("Best Params:", grid.best_params_)
    print("Best CV Score:", grid.best_score_)

    best_model = grid.best_estimator_
    y_pred = best_model.predict(X_test)

    acc = accuracy_score(Y_test, y_pred)
    print(f"Test Accuracy: {acc:.4f}")
    print(classification_report(Y_test, y_pred, target_names=class_names))

    return best_model, acc, grid.best_params_, class_names, list(X.columns)


# Saves the model in the compressed format and droping the metadat performance and the trained model
def save_model(model, accuracy, best_params, class_names, feature_names):
    MODELS_DIR.mkdir(exist_ok=True)

    # compress=3 uses zlib level 3 -- a good size/speed tradeoff for small
    # sklearn models. For a shallow Decision Tree this typically shrinks
    # the pickle by 60-80% vs an uncompressed dump.
    model_path = MODELS_DIR / "model_v1.joblib"
    joblib.dump(model, model_path, compress=3)

    metadata = {
        "accuracy": accuracy,
        "best_params": best_params,
        "feature_names": feature_names,
        "class_names": class_names,
        "trained_at": datetime.now().isoformat(),
    }
    with open(MODELS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    size_kb = model_path.stat().st_size / 1024
    print(f"Saved model to {model_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    model, acc, best_params, class_names, feature_names = train_test_split_dataset()
    save_model(model, acc, best_params, class_names, feature_names)