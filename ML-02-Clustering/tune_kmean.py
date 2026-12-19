# tune_kmean.py
# Step 6: Fine-tune K-Means and compare with other clustering algorithms
#
# Experiment 1 - Grid search of K-Means parameters
#   scaler     : standard, minmax, robust
#   n_clusters : 2, 3, 4, 5, 6
#   init       : k-means++, random
#   n_init     : 1, 10, 20
#   max_iter   : 10, 100, 300
#   algorithm  : lloyd, elkan
#   The best setting is chosen by silhouette score (no label needed).
#
# Experiment 2 - Stability test
#   same setting, 10 random seeds -> how much do init and n_init change the result?
#
# Experiment 3 - Compare algorithms (k = 2..6, standard scaler)
#   K-Means, Agglomerative (Ward), Gaussian Mixture Model (GMM)
#   silhouette, Davies-Bouldin, and agreement with K-Means (ARI)
#
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_stability.csv
#         results/algorithm_compare.csv

import os
import time
import itertools
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

OUT_DIR = "results"
RANDOM_STATE = 42
META_COLS = ["window", "t_start", "t_center", "peak_uv"]

SCALER_LIST = ["standard", "minmax", "robust"]
K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


if __name__ == "__main__":
    feat = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    base = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))["cluster"].values
    feature_cols = [c for c in feat.columns if c not in META_COLS]

    # ---------------- Experiment 1: grid search
    rows = []
    for scaler in SCALER_LIST:
        X = get_scaler(scaler).fit_transform(feat[feature_cols])
        for k, init, n_init, max_iter, algo in itertools.product(
                K_LIST, INIT_LIST, N_INIT_LIST, MAX_ITER_LIST, ALGORITHM_LIST):
            start = time.time()
            m = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter,
                       algorithm=algo, random_state=RANDOM_STATE)
            lab = m.fit_predict(X)
            rows.append({"scaler": scaler, "k": k, "init": init, "n_init": n_init,
                         "max_iter": max_iter, "algorithm": algo,
                         "inertia": m.inertia_, "n_iter": m.n_iter_,
                         "silhouette": silhouette_score(X, lab),
                         "davies_bouldin": davies_bouldin_score(X, lab),
                         "ARI_vs_base": adjusted_rand_score(base, lab) if k == len(set(base)) else np.nan,
                         "time_s": time.time() - start})
    tune = pd.DataFrame(rows).round(4)
    tune.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)
    print("Grid search:", len(tune), "settings")

    best_per_k = tune.loc[tune.groupby(["scaler", "k"])["silhouette"].idxmax()]
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)
    best = tune.loc[tune["silhouette"].idxmax()]
    print("\nBest setting by silhouette:")
    print(best.to_string())

    # ---------------- Experiment 2: stability
    X = StandardScaler().fit_transform(feat[feature_cols])
    st_rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                m = KMeans(n_clusters=4, init=init, n_init=n_init, random_state=seed)
                lab = m.fit_predict(X)
                st_rows.append({"init": init, "n_init": n_init, "seed": seed, "k": 4,
                                "inertia": m.inertia_,
                                "silhouette": silhouette_score(X, lab)})
    stab = pd.DataFrame(st_rows).round(4)
    stab.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)
    print("\nStability (k=4, 10 seeds): std of inertia")
    print(stab.groupby(["init", "n_init"])["inertia"].std().round(3))

    # ---------------- Experiment 3: compare algorithms
    cmp_rows = []
    for k in K_LIST:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(X)
        models = {
            "K-Means": km,
            "Agglomerative (Ward)": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X),
            "GMM": GaussianMixture(n_components=k, covariance_type="diag",
                                   random_state=RANDOM_STATE).fit_predict(X),
        }
        for name, lab in models.items():
            ok = len(set(lab)) > 1
            cmp_rows.append({"algorithm": name, "k": k,
                             "silhouette": silhouette_score(X, lab) if ok else np.nan,
                             "davies_bouldin": davies_bouldin_score(X, lab) if ok else np.nan,
                             "ARI_vs_KMeans": adjusted_rand_score(km, lab)})
    cmp = pd.DataFrame(cmp_rows).round(4)
    cmp.to_csv(os.path.join(OUT_DIR, "algorithm_compare.csv"), index=False)
    print("\nAlgorithm comparison:")
    print(cmp.to_string(index=False))
    print("\nSaved -> results/tuning_*.csv, results/algorithm_compare.csv")
