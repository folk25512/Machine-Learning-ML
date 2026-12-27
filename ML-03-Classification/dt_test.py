## =============================================================
## dt_test.py
## Step 6 : Test the models on the test set and compare them
##          - "Always N" : a model that always answers Normal
##                         (shows why accuracy alone is not enough)
##          - Baseline   : Decision Tree with default parameters
##          - Tuned      : Decision Tree with the best parameters
## Can run alone : python dt_test.py
## =============================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, classification_report)

from load_data import CSV_DIR, MITBIH_CLASSES
from preprocess import load_train_test
from decision_tree import BASE_MODEL_FILE
from fine_tune import BEST_MODEL_FILE
import decision_tree
import fine_tune
from plot_style import COLORS, GRAY, save, plot_confusion


def load_model(file_name, train_step):
    ## if the model file is not found, run the training step first
    if not os.path.exists(file_name):
        print(file_name, "not found -> run training step first")
        train_step()
    return joblib.load(file_name)


def scores(name, y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"model": name, "accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": p, "recall_macro": r, "f1_macro": f}


def plot_compare(table):
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    labels = ["Accuracy", "Precision\n(macro)", "Recall\n(macro)", "F1\n(macro)"]
    colors = [GRAY, COLORS[0], COLORS[1]]
    x = np.arange(len(metrics))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, (_, r) in enumerate(table.iterrows()):
        vals = [r[m] for m in metrics]
        bars = ax.bar(x + (i - 1) * w, vals, width=w * 0.92, color=colors[i], label=r["model"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, "%.3f" % v, ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Test set: 'Always N' has 83% accuracy but finds no abnormal beat")
    ax.legend(frameon=False, loc="upper right", ncol=3)
    save("06_compare_models.png")


def plot_per_class_recall(reports):
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (name, rep) in enumerate(reports.items()):
        vals = rep.loc[MITBIH_CLASSES, "recall"].values
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, width=0.36, color=COLORS[i], label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, "%.2f" % v, ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(MITBIH_CLASSES)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Recall (share of the class found)")
    ax.set_title("Recall per class on the test set")
    ax.legend(frameon=False, loc="lower right")
    save("06_recall_per_class.png")


def main():
    X_train, X_test, y_train, y_test = load_train_test()
    base = load_model(BASE_MODEL_FILE, decision_tree.main)
    best = load_model(BEST_MODEL_FILE, fine_tune.main)
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    preds = {"Always N": dummy.predict(X_test),
             "Baseline": base.predict(X_test),
             "Tuned": best.predict(X_test)}

    table = pd.DataFrame([scores(name, y_test, p) for name, p in preds.items()])
    table["depth"] = [0, base.get_depth(), best.get_depth()]
    table["n_leaves"] = [1, base.get_n_leaves(), best.get_n_leaves()]
    table.round(4).to_csv(os.path.join(CSV_DIR, "06_compare_models.csv"), index=False)
    print("--- Test result ---")
    print(table.round(4).to_string(index=False))

    reports = {}
    for name in ["Baseline", "Tuned"]:
        rep = pd.DataFrame(classification_report(y_test, preds[name], target_names=MITBIH_CLASSES,
                                                 output_dict=True, zero_division=0)).T
        rep.round(4).to_csv(os.path.join(CSV_DIR, "06_report_%s.csv" % name.lower()))
        reports[name] = rep
        pd.DataFrame({"true": y_test.values, "pred": preds[name]}).to_csv(
            os.path.join(CSV_DIR, "06_prediction_%s.csv" % name.lower()), index=False)
    print("\n--- Per class (tuned) ---")
    print(reports["Tuned"].round(3))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, name in zip(axes, ["Baseline", "Tuned"]):
        cm = confusion_matrix(y_test, preds[name])
        plot_confusion(ax, cm, MITBIH_CLASSES, "Confusion matrix: %s (row %% = recall)" % name)
    save("06_confusion_matrix.png")

    plot_compare(table)
    plot_per_class_recall(reports)
    print("\nSaved 06_*.csv in result_csv/ and 06_*.png in result_plot/")


if __name__ == "__main__":
    main()
