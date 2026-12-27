## =============================================================
## plot_data.py
## Step 2 : Look at the data with graphs (EDA) before training
##          - how many beats in each class (imbalance)
##          - the average shape of each class
##          - some example beats
##          - beat length (heart rate idea) of each class
## Can run alone : python plot_data.py
## =============================================================

import numpy as np
import matplotlib.pyplot as plt

from load_data import load_mitbih, load_ptb, FS, MITBIH_FULL_NAMES, PTB_CLASSES
from plot_style import COLORS, save


def beat_length(X):
    ## each beat is padded with zeros at the end
    ## -> the length of the non-zero part = length of the heartbeat cycle
    nonzero = X != 0
    return X.shape[1] - np.argmax(nonzero[:, ::-1], axis=1)


def plot_class_distribution(y_train, y_test, y_ptb):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [5, 2]})
    x = np.arange(5)
    for i, (y, name) in enumerate([(y_train, "train"), (y_test, "test")]):
        count = np.bincount(y, minlength=5)
        bars = axes[0].bar(x + (i - 0.5) * 0.38, count, width=0.36, color=COLORS[i], label=name)
        for b, n in zip(bars, count):
            axes[0].text(b.get_x() + b.get_width() / 2, n, "%d\n%.1f%%" % (n, 100 * n / len(y)),
                         ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(MITBIH_FULL_NAMES, fontsize=9)
    axes[0].set_ylabel("Beats")
    axes[0].set_ylim(0, 85000)
    axes[0].set_title("MIT-BIH: beats per class (very imbalanced)")
    axes[0].legend(frameon=False)

    count = np.bincount(y_ptb, minlength=2)
    bars = axes[1].bar(PTB_CLASSES, count, width=0.5, color=COLORS[0])
    for b, n in zip(bars, count):
        axes[1].text(b.get_x() + b.get_width() / 2, n, "%d\n%.1f%%" % (n, 100 * n / len(y_ptb)),
                     ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, 13000)
    axes[1].set_title("PTB: beats per class")
    save("02_class_distribution.png")


def plot_mean_beats(X, y):
    t = np.arange(X.shape[1]) / FS
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), sharey=True)
    for c, ax in enumerate(axes):
        beats = X[y == c]
        m, s = beats.mean(axis=0), beats.std(axis=0)
        ax.fill_between(t, m - s, m + s, color=COLORS[c], alpha=0.2, lw=0)
        ax.plot(t, m, color=COLORS[c])
        ax.set_title(MITBIH_FULL_NAMES[c], fontsize=10)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude (0-1)")
    plt.suptitle("MIT-BIH train: average beat of each class (shaded = +/- 1 std)", fontweight="bold")
    save("02_mean_beat_by_class.png")


def plot_example_beats(X, y):
    t = np.arange(X.shape[1]) / FS
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), sharey=True)
    for c, ax in enumerate(axes):
        idx = rng.choice(np.where(y == c)[0], 5, replace=False)
        for i in idx:
            ax.plot(t, X[i], color=COLORS[c], lw=1, alpha=0.8)
        ax.set_title(MITBIH_FULL_NAMES[c], fontsize=10)
        ax.set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude (0-1)")
    plt.suptitle("5 random example beats of each class (beats in one class can look very different)",
                 fontweight="bold")
    save("02_example_beats.png")


def plot_beat_length(X, y):
    L = beat_length(X) / FS
    fig, ax = plt.subplots(figsize=(10, 4))
    data = [L[y == c] for c in range(5)]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                    medianprops={"color": "#191919"})
    for patch, c in zip(bp["boxes"], COLORS):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)
        patch.set_edgecolor("white")
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels(MITBIH_FULL_NAMES)
    ax.set_ylabel("Beat length (s)")
    ax.set_title("Beat length by class (short = fast heart rate, e.g. premature beats)")
    save("02_beat_length_by_class.png")


def main():
    X_train, X_test, y_train, y_test = load_mitbih()
    X_ptb, y_ptb = load_ptb()
    plot_class_distribution(y_train, y_test, y_ptb)
    plot_mean_beats(X_train, y_train)
    plot_example_beats(X_train, y_train)
    plot_beat_length(X_train, y_train)
    print("Saved 02_*.png in result_plot/")


if __name__ == "__main__":
    main()
