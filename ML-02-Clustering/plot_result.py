# plot_result.py
# Step 7: Read every .csv result and plot the figures
# Input : results/*.csv
# Output: figures/*.png

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import griddata

OUT_DIR = "results"
FIG_DIR = "figures"
STEP_SEC = 0.25
WIN_SEC = 2.0

# fixed colour order (colour-blind checked palette)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT2 = "#666666"
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#257de0", "#efefef", "#ec4647"])

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "lines.linewidth": 2,
})

# approximate 2D positions of the 10-20 electrodes (nose up)
POS = {
    "Fp1": (-0.31, 0.95), "Fp2": (0.31, 0.95), "AF3": (-0.33, 0.78), "AF4": (0.33, 0.78),
    "F7": (-0.81, 0.59), "F3": (-0.42, 0.6), "Fz": (0, 0.6), "F4": (0.42, 0.6), "F8": (0.81, 0.59),
    "FC5": (-0.68, 0.32), "FC1": (-0.22, 0.3), "FC2": (0.22, 0.3), "FC6": (0.68, 0.32),
    "T7": (-1.0, 0.0), "C3": (-0.5, 0.0), "Cz": (0.0, 0.0), "C4": (0.5, 0.0), "T8": (1.0, 0.0),
    "CP5": (-0.68, -0.32), "CP1": (-0.22, -0.3), "CP2": (0.22, -0.3), "CP6": (0.68, -0.32),
    "P7": (-0.81, -0.59), "P3": (-0.42, -0.6), "Pz": (0.0, -0.6), "P4": (0.42, -0.6), "P8": (0.81, -0.59),
    "PO3": (-0.33, -0.78), "PO4": (0.33, -0.78), "O1": (-0.31, -0.95), "Oz": (0.0, -1.0), "O2": (0.31, -0.95),
}


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close()


def state_colors(states):
    return {s: COLORS[i] for i, s in enumerate(sorted(states))}


def plot_raw_signal():
    raw = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))
    feat = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    show = ["Fp1", "F3", "C3", "Pz", "O1", "FC2"]
    fig, axes = plt.subplots(len(show), 1, figsize=(12, 8), sharex=True)
    kept = set(np.round(feat["t_start"], 2))
    all_starts = np.arange(0, raw["time"].iloc[-1] - WIN_SEC + 1e-9, STEP_SEC)
    rejected = [s for s in all_starts if round(s, 2) not in kept]
    for ax, ch in zip(axes, show):
        for s in rejected:
            ax.axvspan(s, s + WIN_SEC, color="#ec4647", alpha=0.04, lw=0)
        ax.plot(raw["time"], raw[ch], color=COLORS[0] if ch != "FC2" else COLORS[7], lw=0.5)
        ax.set_ylabel(ch + "\n(uV)", rotation=0, ha="right", va="center")
        ax.grid(False)
    axes[0].set_title("Raw EEG (6 of 32 channels). Red shading = windows rejected as artifact; FC2 = bad channel")
    axes[-1].set_xlabel("Time (s)")
    save("1_raw_signal.png")


def plot_channel_quality():
    q = pd.read_csv(os.path.join(OUT_DIR, "channel_quality.csv"))
    fig, ax = plt.subplots(figsize=(12, 4))
    colors = [COLORS[7] if b else COLORS[0] for b in q["bad"]]
    ax.bar(q["channel"], q["std"], color=colors, width=0.7)
    for i, r in q[q["bad"]].iterrows():
        ax.text(i, r["std"] + 1.5, "bad channel\n(removed)", ha="center", fontsize=9, color="#191919")
    ax.set_ylabel("Standard deviation (uV)")
    ax.set_title("Channel quality: a channel with very large std is noise")
    ax.tick_params(axis="x", rotation=90)
    save("2_channel_quality.png")


def plot_elbow():
    e = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))
    best = e.loc[e["silhouette"].idxmax()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(e["k"], e["inertia"], "o-", color=COLORS[0], ms=6)
    axes[0].set_title("Elbow method (inertia, lower = tighter clusters)")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[1].plot(e["k"], e["silhouette"], "o-", color=COLORS[0], ms=6)
    axes[1].scatter([best["k"]], [best["silhouette"]], s=120, facecolors="none",
                    edgecolors="#191919", lw=1.5, zorder=3)
    axes[1].annotate("best k = %d" % best["k"], (best["k"], best["silhouette"]),
                     xytext=(10, -4), textcoords="offset points")
    axes[1].set_title("Silhouette score (higher = better separated)")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Silhouette")
    save("3_elbow.png")


def plot_cluster_pca():
    r = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    sc = state_colors(r["state"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for s, c in sc.items():
        sub = r[r["state"] == s]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=40, color=c, edgecolors="white", lw=0.8, label=s)
    axes[0].set_title("K-Means brain states in PCA space")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=9, frameon=False)
    pts = axes[1].scatter(r["pc1"], r["pc2"], c=r["t_center"], cmap=LinearSegmentedColormap.from_list(
        "b", ["#cfe3fa", "#0b3f80"]), s=40, edgecolors="white", lw=0.8)
    axes[1].set_title("Same points coloured by time")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    plt.colorbar(pts, ax=axes[1], label="Time (s)")
    save("4_cluster_pca.png")


def plot_state_timeline():
    r = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    f = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    sc = state_colors(r["state"].unique())
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True,
                             gridspec_kw={"height_ratios": [1, 3]})
    for s, c in sc.items():
        sub = r[r["state"] == s]
        axes[0].bar(sub["t_center"], 1, width=STEP_SEC * 0.92, color=c, label=s)
    axes[0].set_yticks([])
    axes[0].grid(False)
    axes[0].set_title("Brain state over time (one bar = one 2-s window; gaps = rejected artifact)")
    axes[0].legend(ncol=2, fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.05))
    for i, b in enumerate(["theta", "alpha", "beta", "gamma"]):
        axes[1].plot(f["t_center"], f["rel_" + b], color=COLORS[i], lw=1.6, label=b)
    axes[1].legend(ncol=4, frameon=False, loc="upper right")
    axes[1].set_ylabel("Relative band power")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_xlim(0, 63)
    axes[1].set_ylim(0, 1.0)
    save("5_state_timeline.png")


def plot_state_profile():
    r = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    f = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    show = ["rel_theta", "rel_alpha", "rel_beta", "rel_gamma",
            "log_theta_beta", "log_engagement", "faa", "hjorth_mobility"]
    sc = state_colors(r["state"].unique())
    states = sorted(sc)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, col in zip(axes.flatten(), show):
        data = [f.loc[r["state"] == s, col] for s in states]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55,
                        medianprops={"color": "#191919"})
        for patch, s in zip(bp["boxes"], states):
            patch.set_facecolor(sc[s])
            patch.set_alpha(0.8)
            patch.set_edgecolor("white")
        ax.set_xticks(range(1, len(states) + 1))
        ax.set_xticklabels([s.split(" (")[0] for s in states], fontsize=8)
        ax.set_title(col)
    plt.suptitle("Feature profile of each brain state", fontweight="bold")
    save("6_state_profile.png")


def plot_stability():
    st = pd.read_csv(os.path.join(OUT_DIR, "stability.csv"))
    ev = pd.read_csv(os.path.join(OUT_DIR, "evaluation.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(st["ARI_bootstrap"], bins=15, color=COLORS[0], edgecolor="white")
    m = st["ARI_bootstrap"].mean()
    axes[0].axvline(m, color="#191919", lw=1.2, ls="--")
    axes[0].text(m, axes[0].get_ylim()[1] * 0.92, "  mean = %.3f" % m)
    axes[0].set_title("Bootstrap stability (50 runs on 80% of data)")
    axes[0].set_xlabel("ARI vs full model (1 = identical)")
    axes[0].set_ylabel("Runs")
    get = lambda name: ev.loc[ev["metric"] == name, "value"].iloc[0]
    names = ["K-Means states", "Random order"]
    vals = [get("mean_state_duration_s"), get("mean_duration_if_random_s")]
    bars = axes[1].bar(names, vals, color=[COLORS[0], "#bdbdbd"], width=0.5)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.04, "%.2f s" % v, ha="center")
    axes[1].set_title("Temporal consistency: mean time a state lasts")
    axes[1].set_ylabel("Seconds")
    save("7_stability.png")


def topomap(ax, values, channels, vmax):
    xy = np.array([POS[c] for c in channels]) * 0.9
    gx, gy = np.mgrid[-1:1:200j, -1:1:200j]
    z = griddata(xy, values, (gx, gy), method="cubic")
    z[np.sqrt(gx ** 2 + gy ** 2) > 0.95] = np.nan
    ax.imshow(z.T, origin="lower", extent=[-1, 1, -1, 1], cmap=DIVERGING, vmin=-vmax, vmax=vmax)
    ax.add_patch(plt.Circle((0, 0), 0.95, fill=False, color="#191919", lw=1.2))
    ax.plot([-0.1, 0, 0.1], [0.94, 1.08, 0.94], color="#191919", lw=1.2)   # nose
    ax.scatter(xy[:, 0], xy[:, 1], s=6, color="#191919")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.15)
    ax.axis("off")


def plot_microstates():
    tpl = pd.read_csv(os.path.join(OUT_DIR, "microstate_templates.csv"))
    stats = pd.read_csv(os.path.join(OUT_DIR, "microstate_stats.csv"))
    channels = [c for c in tpl.columns if c != "microstate"]
    vmax = np.abs(tpl[channels].values).max()
    fig, axes = plt.subplots(1, len(tpl), figsize=(13, 3.8))
    for ax, (_, row) in zip(axes, tpl.iterrows()):
        topomap(ax, row[channels].values.astype(float), channels, vmax)
        s = stats[stats["microstate"] == row["microstate"]].iloc[0]
        ax.set_title("%s\ncoverage %.0f%%, %.0f ms" % (row["microstate"], s["coverage_%"],
                                                      s["mean_duration_ms"]))
    plt.suptitle("EEG microstate maps (k = 4, polarity ignored)", fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.9])
    plt.savefig(os.path.join(FIG_DIR, "8_microstate_maps.png"), dpi=150)
    plt.close()

    k = pd.read_csv(os.path.join(OUT_DIR, "microstate_k_result.csv"))
    seq = pd.read_csv(os.path.join(OUT_DIR, "microstate_sequence.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [1, 2]})
    axes[0].plot(k["k"], k["GEV"] * 100, "o-", color=COLORS[0], ms=6)
    axes[0].set_title("Microstates: explained variance vs k")
    axes[0].set_xlabel("Number of microstates (k)")
    axes[0].set_ylabel("GEV (%)")
    part = seq[(seq["time"] >= 10) & (seq["time"] < 12)]
    names = sorted(seq["microstate"].unique())
    axes[1].plot(part["time"], part["gfp"], color="#191919", lw=0.8)
    for i, n in enumerate(names):
        sub = part[part["microstate"] == n]
        axes[1].bar(sub["time"], sub["gfp"], width=1 / 128, color=COLORS[i], label=n)
    axes[1].set_title("GFP with microstate labels (2-s example, 10-12 s)")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("GFP (uV)")
    axes[1].legend(ncol=4, frameon=False, fontsize=9)
    save("9_microstate_gev_sequence.png")


def plot_tuning():
    best = pd.read_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"))
    cmp = pd.read_csv(os.path.join(OUT_DIR, "algorithm_compare.csv"))
    stab = pd.read_csv(os.path.join(OUT_DIR, "tuning_stability.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for i, s in enumerate(["standard", "minmax", "robust"]):
        sub = best[best["scaler"] == s]
        axes[0].plot(sub["k"], sub["silhouette"], "o-", color=COLORS[i], ms=6)
        axes[0].text(sub["k"].iloc[-1] + 0.1, sub["silhouette"].iloc[-1], s, va="center")
    axes[0].set_title("Tuning: best silhouette per scaler and k")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Silhouette")
    axes[0].set_xlim(1.8, 6.9)
    for i, a in enumerate(cmp["algorithm"].unique()):
        sub = cmp[cmp["algorithm"] == a]
        axes[1].plot(sub["k"], sub["silhouette"], "o-", color=COLORS[i], ms=6, label=a)
    axes[1].set_xticks([2, 3, 4, 5, 6])
    axes[1].set_title("Compare algorithms (standard scaler)")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette")
    axes[1].legend(frameon=False)
    save("10_tuning_compare.png")

    fig, ax = plt.subplots(figsize=(10, 4))
    groups, names = [], []
    for init in ["k-means++", "random"]:
        for n in [1, 10, 20]:
            groups.append(stab[(stab["init"] == init) & (stab["n_init"] == n)]["inertia"])
            names.append("%s\nn_init=%d" % (init, n))
    ax.boxplot(groups, medianprops={"color": "#191919"})
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels(names)
    ax.set_ylabel("Inertia (lower = better)")
    ax.set_title("Stability: inertia over 10 random seeds (k = 4)")
    save("11_tuning_stability.png")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    plot_raw_signal()
    plot_channel_quality()
    plot_elbow()
    plot_cluster_pca()
    plot_state_timeline()
    plot_state_profile()
    plot_stability()
    plot_microstates()
    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning()
    print("Saved all figures in folder:", FIG_DIR)
