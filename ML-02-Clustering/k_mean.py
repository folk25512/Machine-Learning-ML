# k_mean.py
# Step 3: K-Means clustering of EEG windows (brain states)
#   3.1 Standardize features (mean = 0, std = 1)
#   3.2 Elbow method + silhouette for k = 2..10, choose k with best silhouette
#   3.3 Train K-Means with the chosen k
#   3.4 Give each cluster a name from its strongest frequency band
#   3.5 Reduce to 2D with PCA (only for plotting)
# Input : results/eeg_features.csv
# Output: results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
RANDOM_STATE = 42
META_COLS = ["window", "t_start", "t_center", "peak_uv"]

STATE_NAME = {
    "rel_theta": "Theta-dominant (slow high-amplitude bursts)",
    "rel_alpha": "Alpha-dominant (relaxed)",
    "rel_beta": "Beta-dominant (active background)",
    "rel_gamma": "Gamma-dominant (high arousal / muscle)",
}


def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    feature_cols = [c for c in df.columns if c not in META_COLS]
    return df, feature_cols


def run_elbow(X, k_min=2, k_max=10):
    result = []
    for k in range(k_min, k_max + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        result.append([k, model.inertia_, sil])
        print("k =", k, " inertia =", round(model.inertia_, 2), " silhouette =", round(sil, 4))
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


def name_clusters(centers_z):
    # the band whose relative power is most above average gives the name
    names = {}
    rel_cols = list(STATE_NAME.keys())
    for c in centers_z.index:
        best = centers_z.loc[c, rel_cols].idxmax()
        names[c] = STATE_NAME[best]
    # if two clusters get the same name, add a number
    seen = {}
    for c in names:
        n = names[c]
        seen[n] = seen.get(n, 0) + 1
        if list(names.values()).count(n) > 1:
            names[c] = n + " #" + str(seen[n])
    return names


if __name__ == "__main__":
    df, feature_cols = load_features()
    print("Use", len(feature_cols), "features from", len(df), "windows")

    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    print("\n--- Elbow method ---")
    elbow = run_elbow(X)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    best_k = int(elbow.loc[elbow["silhouette"].idxmax(), "k"])
    print("\nBest k by silhouette =", best_k)

    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE)
    cluster = km.fit_predict(X)

    # cluster centers in z-score (for naming) and in original scale
    centers_z = pd.DataFrame(km.cluster_centers_, columns=feature_cols)
    names = name_clusters(centers_z)
    centers = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=feature_cols)
    centers.insert(0, "state", [names[c] for c in range(best_k)])
    centers.insert(0, "cluster", range(best_k))
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3),
          "total =", round(pca.explained_variance_ratio_.sum(), 3))

    result = df[META_COLS].copy()
    result["cluster"] = cluster
    result["state"] = [names[c] for c in cluster]
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    print("\nCluster size:")
    print(result.groupby(["cluster", "state"]).size())
    print("Saved -> results/elbow_result.csv, results/cluster_result.csv, results/cluster_centers.csv")
