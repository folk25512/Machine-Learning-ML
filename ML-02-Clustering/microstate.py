# microstate.py
# Step 4: EEG microstate clustering (spatial clustering of scalp maps)
#   A microstate = a short period (about 60-120 ms) where the voltage map on the
#   scalp stays almost the same. We cluster the scalp maps with a polarity-
#   invariant (modified) K-Means, as is standard in EEG research.
#   4.0 Band-pass 2-20 Hz (standard for microstates) and mark artifact time
#       points (GFP robust z-score > 3) so they are not used
#   4.1 Global Field Power (GFP) = std over channels at each time point
#   4.2 Take maps at GFP peaks (best signal-to-noise), normalize each map
#   4.3 Modified K-Means: |correlation| for assignment, first eigenvector
#       of each group for the new template (polarity does not matter)
#   4.4 Try k = 2..8 and measure GEV (Global Explained Variance)
#   4.5 Fit all time points back to k = 4 templates (classic A, B, C, D)
#       -> coverage, mean duration, occurrence per second, GEV per class
# Input : results/eeg_clean.csv
# Output: results/microstate_k_result.csv
#         results/microstate_templates.csv
#         results/microstate_stats.csv
#         results/microstate_sequence.csv

import os
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, butter, filtfilt

OUT_DIR = "results"
FS = 128
K_MAIN = 4
N_INIT = 20
MAX_ITER = 200
RANDOM_STATE = 42
GFP_Z_LIMIT = 3.0


def gfp(x):
    return x.std(axis=1)


def modified_kmeans(maps, k, n_init=N_INIT, max_iter=MAX_ITER, seed=RANDOM_STATE):
    # maps: (n_maps, n_channels), each row has unit length
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        templates = maps[rng.choice(len(maps), k, replace=False)].copy()
        prev = None
        for _ in range(max_iter):
            corr = maps @ templates.T                 # cosine similarity
            labels = np.abs(corr).argmax(axis=1)
            if prev is not None and np.array_equal(labels, prev):
                break
            prev = labels
            for j in range(k):
                member = maps[labels == j]
                if len(member) == 0:
                    templates[j] = maps[rng.integers(len(maps))]
                    continue
                # first eigenvector = best map regardless of sign
                _, _, vt = np.linalg.svd(member, full_matrices=False)
                templates[j] = vt[0]
        corr = np.abs(maps @ templates.T).max(axis=1)
        score = np.sum(corr ** 2)
        if best is None or score > best[0]:
            best = (score, templates.copy(), labels.copy())
    return best[1], best[2]


def spatial_corr(x, templates):
    # correlation between each time point map and each template (polarity free)
    xc = x - x.mean(axis=1, keepdims=True)
    tc = templates - templates.mean(axis=1, keepdims=True)
    xn = xc / (np.linalg.norm(xc, axis=1, keepdims=True) + 1e-12)
    tn = tc / (np.linalg.norm(tc, axis=1, keepdims=True) + 1e-12)
    return np.abs(xn @ tn.T)


def gev(x, templates):
    g = gfp(x)
    corr = spatial_corr(x, templates)
    labels = corr.argmax(axis=1)
    c = corr[np.arange(len(x)), labels]
    total = np.sum((g * c) ** 2) / np.sum(g ** 2)
    per_class = [np.sum((g[labels == j] * c[labels == j]) ** 2) / np.sum(g ** 2)
                 for j in range(len(templates))]
    return total, per_class, labels


def smooth_labels(labels, min_len=3):
    # remove segments shorter than min_len samples (< ~23 ms), merge to neighbour
    labels = labels.copy()
    changed = True
    while changed:
        changed = False
        starts = np.r_[0, np.where(np.diff(labels) != 0)[0] + 1]
        ends = np.r_[starts[1:], len(labels)]
        for s, e in zip(starts, ends):
            if e - s < min_len:
                left = labels[s - 1] if s > 0 else None
                right = labels[e] if e < len(labels) else None
                new = left if left is not None else right
                if new is not None and new != labels[s]:
                    labels[s:e] = new
                    changed = True
    return labels


def sequence_stats(labels, k):
    starts = np.r_[0, np.where(np.diff(labels) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(labels)]
    seg_label = labels[starts]
    seg_len = (ends - starts) / FS * 1000   # ms
    duration_sec = len(labels) / FS
    rows = []
    for j in range(k):
        rows.append({
            "coverage_%": 100 * np.mean(labels == j),
            "mean_duration_ms": seg_len[seg_label == j].mean() if np.any(seg_label == j) else 0,
            "occurrence_per_s": np.sum(seg_label == j) / duration_sec,
        })
    return rows


if __name__ == "__main__":
    clean = pd.read_csv(os.path.join(OUT_DIR, "eeg_clean.csv"))
    channels = [c for c in clean.columns if c != "time"]
    b, a = butter(4, [2 / (FS / 2), 20 / (FS / 2)], btype="band")
    x_all = filtfilt(b, a, clean[channels].values, axis=0)

    # artifact time points: GFP far above normal (eye blink, movement, muscle)
    g_all = gfp(x_all)
    med = np.median(g_all)
    mad = np.median(np.abs(g_all - med)) * 1.4826
    good = (g_all - med) / mad < GFP_Z_LIMIT
    print("Artifact time points removed:", round(100 * (1 - good.mean()), 1), "%")
    x = x_all[good]
    time = clean["time"].values[good]

    g = gfp(x)
    peaks, _ = find_peaks(g, distance=2)
    maps = x[peaks]
    maps = maps - maps.mean(axis=1, keepdims=True)
    maps = maps / np.linalg.norm(maps, axis=1, keepdims=True)
    print("Time points:", len(x), "| GFP peaks used:", len(peaks))

    # try different k
    k_rows = []
    for k in range(2, 9):
        templates, _ = modified_kmeans(maps, k)
        total, _, _ = gev(x, templates)
        k_rows.append({"k": k, "GEV": total})
        print("k =", k, " GEV =", round(total, 4))
    pd.DataFrame(k_rows).to_csv(os.path.join(OUT_DIR, "microstate_k_result.csv"), index=False)

    # main model k = 4
    templates, _ = modified_kmeans(maps, K_MAIN)
    total, per_class, labels = gev(x, templates)
    labels = smooth_labels(labels)

    # order classes by GEV (biggest first) and name them MS1..MS4
    order = np.argsort(per_class)[::-1]
    remap = {old: new for new, old in enumerate(order)}
    templates = templates[order]
    per_class = [per_class[i] for i in order]
    labels = np.array([remap[v] for v in labels])

    names = ["MS" + str(i + 1) for i in range(K_MAIN)]
    tpl = pd.DataFrame(templates, columns=channels)
    tpl.insert(0, "microstate", names)
    tpl.to_csv(os.path.join(OUT_DIR, "microstate_templates.csv"), index=False)

    stats = pd.DataFrame(sequence_stats(labels, K_MAIN))
    stats.insert(0, "microstate", names)
    stats["GEV_%"] = [100 * v for v in per_class]
    stats = stats.round(3)
    stats.to_csv(os.path.join(OUT_DIR, "microstate_stats.csv"), index=False)

    seq = pd.DataFrame({"time": time, "gfp": g,
                        "microstate": [names[v] for v in labels]})
    seq.to_csv(os.path.join(OUT_DIR, "microstate_sequence.csv"), index=False)

    print("\nTotal GEV (k=4):", round(total, 4))
    print(stats.to_string(index=False))
    print("Saved -> results/microstate_*.csv")
