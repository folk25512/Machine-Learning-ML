## =============================================================
## analysis.py
## Step 7 : Extra experiments (beyond the basic Decision Tree)
##   A. Raw signal vs medical features : is feature engineering worth it?
##      (same tuned parameters, compare F1, training time, tree size)
##   B. Class imbalance : class_weight=None vs "balanced"
##      (does giving small classes more weight find more abnormal beats?)
##   C. Noise robustness : add random noise to the test beats
##      (real ECG from a wearable is noisier than a hospital recording)
##   D. Simple rules : a small tree (depth 4) that a doctor can read
##   E. Binary vs multi-class : the same method on PTB (Normal / Abnormal)
## Can run alone : python analysis.py
## =============================================================

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             confusion_matrix, roc_auc_score)

from load_data import load_mitbih, CSV_DIR, MITBIH_CLASSES, PTB_CLASSES
from preprocess import load_train_test, make_features, FEATURES, RANDOM_STATE
from plot_style import COLORS, save, plot_confusion

NOISE_LEVELS = [0, 0.01, 0.02, 0.03, 0.05, 0.08]


def best_params():
    ## read the best parameters found in fine_tune.py
    file_name = os.path.join(CSV_DIR, "05_best_params.csv")
    if not os.path.exists(file_name):
        import fine_tune
        fine_tune.main()
    p = pd.read_csv(file_name).iloc[0].to_dict()
    p.pop("best_cv_f1")
    p["max_depth"] = None if pd.isna(p["max_depth"]) else int(p["max_depth"])
    p["min_samples_leaf"] = int(p["min_samples_leaf"])
    p["class_weight"] = None if pd.isna(p["class_weight"]) else p["class_weight"]
    return p


def fit_and_score(X_train, y_train, X_test, y_test, params):
    start = time.time()
    model = DecisionTreeClassifier(random_state=RANDOM_STATE, **params).fit(X_train, y_train)
    fit_time = time.time() - start
    pred = model.predict(X_test)
    return model, {"accuracy": accuracy_score(y_test, pred),
                   "f1_macro": f1_score(y_test, pred, average="macro"),
                   "fit_time_s": fit_time, "n_leaves": model.get_n_leaves(),
                   "depth": model.get_depth()}


## ---------------- A. raw vs features ----------------
def exp_raw_vs_features(raw, params):
    Xr_train, Xr_test, y_train, y_test = raw
    F_train, F_test, _, _ = load_train_test()
    inputs = {
        "Raw signal (187 samples)": (Xr_train, Xr_test),
        "Medical features (21)": (F_train.values, F_test.values),
        "Both (208)": (np.hstack([Xr_train, F_train.values]), np.hstack([Xr_test, F_test.values])),
    }
    rows, models = [], {}
    for name, (A, B) in inputs.items():
        model, s = fit_and_score(A, y_train, B, y_test, params)
        rows.append({"input": name, **s})
        models[name] = model
        print("  %-26s acc %.4f  F1 %.4f  time %.1fs  leaves %d"
              % (name, s["accuracy"], s["f1_macro"], s["fit_time_s"], s["n_leaves"]))
    return pd.DataFrame(rows), models


## ---------------- B. class imbalance ----------------
def exp_class_weight(params):
    X_train, X_test, y_train, y_test = load_train_test()
    rows = []
    for cw in [None, "balanced"]:
        p = dict(params)
        p["class_weight"] = cw
        model = DecisionTreeClassifier(random_state=RANDOM_STATE, **p).fit(X_train, y_train)
        pred = model.predict(X_test)
        rec = recall_score(y_test, pred, average=None)
        row = {"class_weight": str(cw), "accuracy": accuracy_score(y_test, pred),
               "f1_macro": f1_score(y_test, pred, average="macro")}
        row.update({"recall_" + c: r for c, r in zip(MITBIH_CLASSES, rec)})
        rows.append(row)
        print("  class_weight=%-9s acc %.4f  F1 %.4f  recall S %.3f F %.3f"
              % (cw, row["accuracy"], row["f1_macro"], row["recall_S"], row["recall_F"]))
    return pd.DataFrame(rows)


## ---------------- C. noise robustness ----------------
def add_noise(X, sigma, rng):
    ## add Gaussian noise only to the real beat, keep the zero padding
    noisy = X + rng.normal(0, sigma, X.shape).astype(np.float32)
    noisy[X == 0] = 0
    return np.clip(noisy, 0, 1)


def exp_noise(raw, models):
    Xr_train, Xr_test, y_train, y_test = raw
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for sigma in NOISE_LEVELS:
        Xn = add_noise(Xr_test, sigma, rng) if sigma > 0 else Xr_test
        Fn = make_features(Xn).values
        for name, X_in in [("Raw signal (187 samples)", Xn), ("Medical features (21)", Fn)]:
            pred = models[name].predict(X_in)
            rows.append({"noise_std": sigma, "input": name,
                         "accuracy": accuracy_score(y_test, pred),
                         "f1_macro": f1_score(y_test, pred, average="macro")})
        print("  noise %.2f  raw F1 %.4f  features F1 %.4f"
              % (sigma, rows[-2]["f1_macro"], rows[-1]["f1_macro"]))
    return pd.DataFrame(rows)


## ---------------- D. simple rules ----------------
def exp_simple_rules():
    X_train, X_test, y_train, y_test = load_train_test()
    model = DecisionTreeClassifier(max_depth=4, criterion="entropy",
                                   random_state=RANDOM_STATE).fit(X_train, y_train)
    pred = model.predict(X_test)
    rules = export_text(model, feature_names=FEATURES, decimals=3,
                        class_names=MITBIH_CLASSES)
    with open(os.path.join(CSV_DIR, "07_simple_rules.txt"), "w") as f:
        f.write("Decision Tree max_depth = 4 (%d leaves)\n" % model.get_n_leaves())
        f.write("Test accuracy = %.4f | macro F1 = %.4f\n\n"
                % (accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")))
        f.write(rules)
    plt.figure(figsize=(26, 10))
    plot_tree(model, feature_names=FEATURES, class_names=MITBIH_CLASSES, filled=True,
              rounded=True, fontsize=8, impurity=False, proportion=True)
    plt.title("Small tree (depth 4) that a person can read: test accuracy %.3f, macro F1 %.3f"
              % (accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro")), fontsize=14)
    save("07_simple_tree.png")
    print("  depth 4 tree : acc %.4f  F1 %.4f  leaves %d"
          % (accuracy_score(y_test, pred), f1_score(y_test, pred, average="macro"), model.get_n_leaves()))
    return {"model": "Simple tree (depth 4)", "accuracy": accuracy_score(y_test, pred),
            "f1_macro": f1_score(y_test, pred, average="macro"), "n_leaves": model.get_n_leaves()}


## ---------------- E. binary task (PTB) ----------------
def exp_binary():
    X_train, X_test, y_train, y_test = load_train_test("ptb")
    rows, preds = [], {}
    base = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_train, y_train)
    grid = GridSearchCV(DecisionTreeClassifier(random_state=RANDOM_STATE),
                        {"criterion": ["gini", "entropy"], "max_depth": [6, 10, 14, 18, None],
                         "min_samples_leaf": [1, 2, 5, 10], "class_weight": [None, "balanced"]},
                        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                        scoring="f1_macro", n_jobs=-1).fit(X_train, y_train)
    for name, model in [("Baseline", base), ("Tuned", grid.best_estimator_)]:
        pred = model.predict(X_test)
        prob = model.predict_proba(X_test)[:, 1]
        preds[name] = pred
        rows.append({"model": name, "accuracy": accuracy_score(y_test, pred),
                     "f1_macro": f1_score(y_test, pred, average="macro"),
                     "recall_normal": recall_score(y_test, pred, pos_label=0),
                     "recall_abnormal": recall_score(y_test, pred, pos_label=1),
                     "roc_auc": roc_auc_score(y_test, prob),
                     "depth": model.get_depth(), "n_leaves": model.get_n_leaves(),
                     "params": str(grid.best_params_) if name == "Tuned" else "default"})
        print("  PTB %-8s acc %.4f  F1 %.4f  AUC %.4f" % (name, rows[-1]["accuracy"],
                                                         rows[-1]["f1_macro"], rows[-1]["roc_auc"]))
    return pd.DataFrame(rows), confusion_matrix(y_test, preds["Tuned"])


## ---------------- plots ----------------
def plot_raw_vs_features(table):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    names = [n.replace(" (", "\n(") for n in table["input"]]
    for ax, col, title, fmt in [(axes[0], "f1_macro", "Test macro F1 (higher = better)", "%.3f"),
                                (axes[1], "fit_time_s", "Training time (s)", "%.1f s"),
                                (axes[2], "n_leaves", "Tree size (leaves)", "%d")]:
        bars = ax.bar(names, table[col], color=[COLORS[0], COLORS[1], COLORS[2]], width=0.55)
        for b, v in zip(bars, table[col]):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt % v, ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylim(0.7, 0.86)
    plt.suptitle("A. Raw signal vs medical features (same tuned parameters)", fontweight="bold")
    save("07_raw_vs_features.png")


def plot_class_weight(table):
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (_, r) in enumerate(table.iterrows()):
        vals = [r["recall_" + c] for c in MITBIH_CLASSES]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, width=0.36, color=COLORS[i],
                      label="class_weight = %s (macro F1 %.3f)" % (r["class_weight"], r["f1_macro"]))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, "%.2f" % v, ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(MITBIH_CLASSES)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Recall")
    ax.set_title("B. Class imbalance: recall per class with and without class weights")
    ax.legend(frameon=False, loc="lower right")
    save("07_class_weight.png")


def plot_noise(table):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, name in enumerate(["Raw signal (187 samples)", "Medical features (21)"]):
        sub = table[table["input"] == name]
        ax.plot(sub["noise_std"], sub["f1_macro"], "o-", color=COLORS[i], ms=6, label=name)
    ax.set_xlabel("Noise level (std of Gaussian noise, signal range is 0-1)")
    ax.set_ylabel("Test macro F1")
    ax.set_title("C. Noise robustness: F1 when noise is added to the test beats")
    ax.legend(frameon=False)
    save("07_noise_robustness.png")


def plot_binary(table, cm):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [3, 2]})
    metrics = ["accuracy", "f1_macro", "recall_normal", "recall_abnormal", "roc_auc"]
    labels = ["Accuracy", "Macro F1", "Recall\nNormal", "Recall\nAbnormal", "ROC AUC"]
    x = np.arange(len(metrics))
    for i, (_, r) in enumerate(table.iterrows()):
        vals = [r[m] for m in metrics]
        bars = axes[0].bar(x + (i - 0.5) * 0.38, vals, width=0.36, color=COLORS[i], label=r["model"])
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 0.01, "%.3f" % v, ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylim(0, 1.1)
    axes[0].set_title("E. Binary task (PTB): Normal vs Abnormal")
    axes[0].legend(frameon=False, loc="lower right")
    plot_confusion(axes[1], cm, PTB_CLASSES, "PTB confusion matrix (tuned)")
    save("07_binary_ptb.png")


def main():
    params = best_params()
    print("Tuned parameters :", params)
    raw = load_mitbih()

    print("\nA. Raw signal vs medical features")
    raw_feat, models = exp_raw_vs_features(raw, params)
    raw_feat.round(4).to_csv(os.path.join(CSV_DIR, "07_raw_vs_features.csv"), index=False)
    plot_raw_vs_features(raw_feat)

    print("\nB. Class imbalance")
    cw = exp_class_weight(params)
    cw.round(4).to_csv(os.path.join(CSV_DIR, "07_class_weight.csv"), index=False)
    plot_class_weight(cw)

    print("\nC. Noise robustness")
    noise = exp_noise(raw, models)
    noise.round(4).to_csv(os.path.join(CSV_DIR, "07_noise_robustness.csv"), index=False)
    plot_noise(noise)

    print("\nD. Simple rules")
    simple = exp_simple_rules()
    pd.DataFrame([simple]).round(4).to_csv(os.path.join(CSV_DIR, "07_simple_tree_result.csv"), index=False)

    print("\nE. Binary task (PTB)")
    binary, cm = exp_binary()
    binary.round(4).to_csv(os.path.join(CSV_DIR, "07_binary_ptb.csv"), index=False)
    plot_binary(binary, cm)
    print("\nSaved 07_*.csv / 07_simple_rules.txt in result_csv/ and 07_*.png in result_plot/")


if __name__ == "__main__":
    main()
