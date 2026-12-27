## =============================================================
## decision_tree.py
## Step 4 : Train a basic Decision Tree (default parameters)
##          This is the baseline model before fine tuning
## Can run alone : python decision_tree.py
## =============================================================

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, f1_score

from load_data import BASE_DIR, CSV_DIR, MITBIH_CLASSES
from preprocess import load_train_test, FEATURES, RANDOM_STATE
from plot_style import COLORS, save

MODEL_DIR = os.path.join(BASE_DIR, "model")
BASE_MODEL_FILE = os.path.join(MODEL_DIR, "dt_base.pkl")


def train_decision_tree(X_train, y_train, params=None):
    ## create and train the decision tree
    ## params = dict of parameters (None = use default)
    if params is None:
        params = {}
    model = DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
    model.fit(X_train, y_train)
    return model


def evaluate(model, X, y):
    ## return accuracy and macro f1-score
    ## macro F1 = average F1 of the 5 classes, so small classes count the same
    ## as the big "N" class (accuracy alone hides mistakes on small classes)
    y_pred = model.predict(X)
    return accuracy_score(y, y_pred), f1_score(y, y_pred, average="macro")


def plot_feature_importance(model, file_name, title, top=15):
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values().tail(top)
    plt.figure(figsize=(8, 5.5))
    plt.barh(imp.index, imp.values, color=COLORS[0])
    for i, v in enumerate(imp.values):
        plt.text(v + 0.003, i, "%.3f" % v, va="center", fontsize=8)
    plt.title(title)
    plt.xlabel("Importance")
    save(file_name)
    return pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)


def plot_tree_top(model, file_name, title, depth=3):
    ## the full tree is too big, so show only the top levels
    plt.figure(figsize=(24, 10))
    plot_tree(model, feature_names=FEATURES, class_names=MITBIH_CLASSES,
              filled=True, rounded=True, max_depth=depth, fontsize=9, impurity=False,
              proportion=True)
    plt.title(title, fontsize=14)
    save(file_name)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test = load_train_test()

    ## train baseline model
    model = train_decision_tree(X_train, y_train)

    train_acc, train_f1 = evaluate(model, X_train, y_train)
    test_acc, test_f1 = evaluate(model, X_test, y_test)

    print("--- Baseline Decision Tree ---")
    print("Tree depth      :", model.get_depth())
    print("Number of leaves:", model.get_n_leaves())
    print("Train accuracy  : %.4f" % train_acc)
    print("Test accuracy   : %.4f" % test_acc)
    print("Test F1 (macro) : %.4f" % test_f1)
    ## train accuracy = 1.000 but test is lower -> the tree memorized the training data

    result = pd.DataFrame([{"model": "baseline", "depth": model.get_depth(),
                            "n_leaves": model.get_n_leaves(),
                            "train_accuracy": round(train_acc, 4), "train_f1": round(train_f1, 4),
                            "test_accuracy": round(test_acc, 4), "test_f1": round(test_f1, 4)}])
    result.to_csv(os.path.join(CSV_DIR, "04_baseline_result.csv"), index=False)

    imp = plot_feature_importance(model, "04_baseline_feature_importance.png",
                                  "Feature importance (baseline tree)")
    imp.to_csv(os.path.join(CSV_DIR, "04_baseline_feature_importance.csv"), header=["importance"])
    plot_tree_top(model, "04_baseline_tree.png", "Baseline Decision Tree (top 3 levels)")

    joblib.dump(model, BASE_MODEL_FILE)
    print("\nSaved model to model/dt_base.pkl")


if __name__ == "__main__":
    main()
