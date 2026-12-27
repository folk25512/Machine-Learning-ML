## =============================================================
## fine_tune.py
## Step 5 : Find the best parameters for the Decision Tree
##   5.1 GridSearchCV with 3-fold stratified cross validation
##       scoring = macro F1 (NOT accuracy): with 83% normal beats, a model that
##       ignores the small classes still gets high accuracy
##   5.2 Depth curve  : change max_depth only -> see underfitting / overfitting
##   5.3 Pruning curve: cost-complexity pruning (ccp_alpha) -> another way to
##       make the tree smaller (cut branches that do not help much)
## Can run alone : python fine_tune.py
## =============================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from load_data import CSV_DIR
from preprocess import load_train_test, RANDOM_STATE
from decision_tree import MODEL_DIR, train_decision_tree, plot_feature_importance, plot_tree_top
from plot_style import COLORS, save

BEST_MODEL_FILE = os.path.join(MODEL_DIR, "dt_best.pkl")

## ----- parameters to search (2 x 7 x 4 x 2 = 112 models x 3 folds) -----
PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [8, 12, 16, 20, 25, 30, None],
    "min_samples_leaf": [1, 2, 5, 10],
    "class_weight": [None, "balanced"],
}
CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
SCORING = "f1_macro"


def grid_search(X_train, y_train):
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    grid = GridSearchCV(dt, PARAM_GRID, cv=CV, scoring=SCORING,
                        n_jobs=-1, return_train_score=True, verbose=1)
    grid.fit(X_train, y_train)
    return grid


def depth_curve(X_train, y_train, best_params):
    ## change only max_depth, keep the other best parameters
    rows = []
    for d in [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 40]:
        params = dict(best_params)
        params["max_depth"] = d
        dt = DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
        cv = cross_validate(dt, X_train, y_train, cv=CV, scoring=SCORING,
                            return_train_score=True, n_jobs=-1)
        rows.append({"max_depth": d, "train_f1": cv["train_score"].mean(),
                     "val_f1": cv["test_score"].mean()})
        print("  depth %2d  train F1 %.4f  val F1 %.4f" % (d, rows[-1]["train_f1"], rows[-1]["val_f1"]))
    return pd.DataFrame(rows)


def pruning_curve(X_train, y_train, best_params):
    ## ccp_alpha = cost of every extra leaf. Bigger alpha -> smaller tree.
    ## We try alphas on a log scale and measure validation F1 and tree size.
    rows = []
    for alpha in [0, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3]:
        params = dict(best_params)
        params["ccp_alpha"] = alpha
        dt = DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
        cv = cross_validate(dt, X_train, y_train, cv=CV, scoring=SCORING,
                            return_estimator=True, n_jobs=-1)
        leaves = np.mean([m.get_n_leaves() for m in cv["estimator"]])
        rows.append({"ccp_alpha": alpha, "val_f1": cv["test_score"].mean(), "n_leaves": leaves})
        print("  alpha %.0e  val F1 %.4f  leaves %.0f" % (alpha, rows[-1]["val_f1"], leaves))
    return pd.DataFrame(rows)


def plot_curves(depth, prune):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(depth["max_depth"], depth["train_f1"], "o-", color=COLORS[0], ms=5, label="Train")
    axes[0].plot(depth["max_depth"], depth["val_f1"], "o-", color=COLORS[1], ms=5, label="Validation (3-fold)")
    best = depth.loc[depth["val_f1"].idxmax()]
    axes[0].annotate("best depth = %d" % best["max_depth"], (best["max_depth"], best["val_f1"]),
                     xytext=(10, -25), textcoords="offset points",
                     arrowprops={"arrowstyle": "-", "color": "#999999"})
    axes[0].set_title("Macro F1 vs max_depth")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("Macro F1")
    axes[0].legend(frameon=False)

    x = np.arange(len(prune))
    axes[1].plot(x, prune["val_f1"], "o-", color=COLORS[1], ms=5)
    for i, r in prune.iterrows():
        axes[1].annotate("%d leaves" % r["n_leaves"], (i, r["val_f1"]), xytext=(0, 8),
                         textcoords="offset points", ha="center", fontsize=7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["0" if a == 0 else "%.0e" % a for a in prune["ccp_alpha"]], rotation=30)
    axes[1].set_title("Cost-complexity pruning: validation F1 and tree size")
    axes[1].set_xlabel("ccp_alpha (bigger = more pruning)")
    axes[1].set_ylabel("Validation macro F1")
    save("05_depth_and_pruning_curve.png")


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test = load_train_test()

    print("Start grid search ...")
    grid = grid_search(X_train, y_train)
    print("\n--- Best parameters ---")
    print(grid.best_params_)
    print("Best CV macro F1 : %.4f" % grid.best_score_)

    cv_result = pd.DataFrame(grid.cv_results_)
    keep = ["params", "param_criterion", "param_max_depth", "param_min_samples_leaf",
            "param_class_weight", "mean_train_score", "mean_test_score",
            "std_test_score", "rank_test_score", "mean_fit_time"]
    cv_result[keep].sort_values("rank_test_score").round(4).to_csv(
        os.path.join(CSV_DIR, "05_grid_search_result.csv"), index=False)

    best = dict(grid.best_params_)
    best["best_cv_f1"] = round(grid.best_score_, 4)
    pd.DataFrame([best]).to_csv(os.path.join(CSV_DIR, "05_best_params.csv"), index=False)

    print("\nMake depth curve ...")
    depth = depth_curve(X_train, y_train, grid.best_params_)
    depth.round(4).to_csv(os.path.join(CSV_DIR, "05_depth_curve.csv"), index=False)
    print("\nMake pruning curve ...")
    prune = pruning_curve(X_train, y_train, grid.best_params_)
    prune.round(5).to_csv(os.path.join(CSV_DIR, "05_pruning_curve.csv"), index=False)
    plot_curves(depth, prune)

    ## train the final model with the best parameters on all training data
    model = train_decision_tree(X_train, y_train, grid.best_params_)
    print("\nTuned tree : depth", model.get_depth(), "| leaves", model.get_n_leaves())
    imp = plot_feature_importance(model, "05_best_feature_importance.png",
                                  "Feature importance (tuned tree)")
    imp.to_csv(os.path.join(CSV_DIR, "05_best_feature_importance.csv"), header=["importance"])
    plot_tree_top(model, "05_best_tree.png", "Tuned Decision Tree (top 3 levels)")
    joblib.dump(model, BEST_MODEL_FILE)
    print("Saved model to model/dt_best.pkl")


if __name__ == "__main__":
    main()
