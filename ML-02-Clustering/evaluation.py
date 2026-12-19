# evaluation.py
# Step 5: Evaluate the clustering result
#   This dataset has NO labels, so Accuracy / Precision / Recall / F1 cannot be
#   calculated. We use metrics that do not need labels:
#   Internal metrics (how well clusters are separated):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
#   Stability (is the result the same when we run it again?):
#       - ARI between runs with 20 different random seeds
#       - ARI between the full model and models trained on 80% bootstrap samples
#   Temporal consistency (brain states should last some time, not jump randomly):
#       - number of state switches, mean state duration
#       - compare with a random shuffle of the same labels
#   Microstates:
#       - GEV (Global Explained Variance) and coverage / duration (from microstate.py)
# Input : results/eeg_features.csv, results/cluster_result.csv,
#         results/microstate_stats.csv, results/microstate_k_result.csv
# Output: results/evaluation.csv
#         results/stability.csv
#         results/state_summary.csv

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

OUT_DIR = "results"
STEP_SEC = 0.25
META_COLS = ["window", "t_start", "t_center", "peak_uv"]
N_SEEDS = 20
N_BOOT = 50


def switches_and_duration(labels, t_start):
    labels = np.asarray(labels)
    # a new segment starts when the label changes or when there is a time gap
    # (a gap = artifact windows were removed)
    gap = np.diff(t_start) > STEP_SEC + 1e-6
    new = np.r_[True, (np.diff(labels) != 0) | gap]
    seg_id = np.cumsum(new)
    seg_len = pd.Series(np.ones(len(labels))).groupby(seg_id).sum() * STEP_SEC
    n_switch = int(np.sum(np.diff(labels) != 0))
    return n_switch, seg_len.mean()


if __name__ == "__main__":
    feat = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    feature_cols = [c for c in feat.columns if c not in META_COLS]
    X = StandardScaler().fit_transform(feat[feature_cols])
    labels = res["cluster"].values
    k = len(np.unique(labels))

    # --- internal metrics
    n_switch, mean_dur = switches_and_duration(labels, res["t_start"].values)
    rng = np.random.default_rng(0)
    shuffle_dur = np.mean([switches_and_duration(rng.permutation(labels),
                                                 res["t_start"].values)[1]
                           for _ in range(200)])

    # --- stability over random seeds
    seed_labels = [KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(X)
                   for s in range(N_SEEDS)]
    seed_ari = [adjusted_rand_score(labels, l) for l in seed_labels]

    # --- bootstrap stability (train on 80%, predict all, compare with full model)
    boot_ari = []
    for b in range(N_BOOT):
        idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
        m = KMeans(n_clusters=k, n_init=10, random_state=b).fit(X[idx])
        boot_ari.append(adjusted_rand_score(labels, m.predict(X)))

    ms = pd.read_csv(os.path.join(OUT_DIR, "microstate_stats.csv"))
    ms_k = pd.read_csv(os.path.join(OUT_DIR, "microstate_k_result.csv"))

    rows = [
        {"model": "K-Means brain state (k=%d)" % k, "metric": "silhouette", "value": silhouette_score(X, labels)},
        {"model": "K-Means brain state (k=%d)" % k, "metric": "davies_bouldin", "value": davies_bouldin_score(X, labels)},
        {"model": "K-Means brain state (k=%d)" % k, "metric": "calinski_harabasz", "value": calinski_harabasz_score(X, labels)},
        {"model": "K-Means brain state (k=%d)" % k, "metric": "ARI_seeds_mean", "value": np.mean(seed_ari)},
        {"model": "K-Means brain state (k=%d)" % k, "metric": "ARI_bootstrap_mean", "value": np.mean(boot_ari)},
        {"model": "K-Means brain state (k=%d)" % k, "metric": "ARI_bootstrap_min", "value": np.min(boot_ari)},
        {"model": "K-Means brain state (k=%d)" % k, "metric": "n_switches", "value": n_switch},
        {"model": "K-Means brain state (k=%d)" % k, "metric": "mean_state_duration_s", "value": mean_dur},
        {"model": "K-Means brain state (k=%d)" % k, "metric": "mean_duration_if_random_s", "value": shuffle_dur},
        {"model": "Microstate (k=4)", "metric": "GEV", "value": ms_k.loc[ms_k["k"] == 4, "GEV"].iloc[0]},
        {"model": "Microstate (k=4)", "metric": "mean_duration_ms", "value": np.average(ms["mean_duration_ms"], weights=ms["coverage_%"])},
    ]
    ev = pd.DataFrame(rows)
    ev["value"] = ev["value"].astype(float).round(4)
    ev.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    pd.DataFrame({"run": range(N_BOOT), "ARI_bootstrap": boot_ari,
                  "ARI_seed": seed_ari + [np.nan] * (N_BOOT - N_SEEDS)}) \
        .round(4).to_csv(os.path.join(OUT_DIR, "stability.csv"), index=False)

    # --- what does each state look like? (mean of key features)
    show = ["rel_theta", "rel_alpha", "rel_beta", "rel_gamma",
            "log_theta_beta", "log_engagement", "faa", "peak_uv"]
    summary = feat[show].copy()
    summary["state"] = res["state"]
    summary = summary.groupby("state").mean()
    summary.insert(0, "n_windows", res["state"].value_counts())
    summary.insert(1, "time_%", 100 * summary["n_windows"] / len(res))
    summary.round(4).to_csv(os.path.join(OUT_DIR, "state_summary.csv"))

    print("=== Evaluation ===")
    print(ev.to_string(index=False))
    print("\n=== State summary ===")
    print(summary.round(3).T.to_string())
    print("\nSaved -> results/evaluation.csv, results/stability.csv, results/state_summary.csv")
