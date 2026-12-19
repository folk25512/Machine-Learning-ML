# preprocess.py
# Step 2: Prepare data for clustering
#   2.1 Remove bad channels (found in load_data.py)
#   2.2 Band-pass filter 4-45 Hz + common average reference (CAR)
#   2.3 Cut the signal into windows: 2 s long, move 0.25 s each time
#   2.4 Reject windows with artifacts (peak amplitude too large)
#   2.5 Extract features from each window
#       - log band power (theta, alpha, beta, gamma) of 5 brain regions
#       - relative band power (whole head)
#       - log band ratios: theta/beta, alpha/beta, engagement = beta/(alpha+theta)
#       - frontal alpha asymmetry (FAA) = ln(alpha F4) - ln(alpha F3)
#       - Hjorth parameters: activity, mobility, complexity
# Input : results/eeg_raw.csv, results/channel_quality.csv
# Output: results/eeg_clean.csv     (filtered signal, used by microstate.py)
#         results/eeg_features.csv  (1 row = 1 window)

import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch

OUT_DIR = "results"
FS = 128
WIN_SEC = 2.0      # window length (s)
STEP_SEC = 0.25    # window step (s)
REJECT_Z = 4.0     # robust z of window peak amplitude above this = artifact

BANDS = {
    "theta": [4, 8],
    "alpha": [8, 13],
    "beta": [13, 30],
    "gamma": [30, 45],
}

REGIONS = {
    "frontal": ["Fp1", "AF3", "F3", "F7", "Fp2", "AF4", "Fz", "F4", "F8"],
    "central": ["FC5", "FC1", "C3", "FC6", "FC2", "Cz", "C4"],
    "temporal": ["T7", "T8"],
    "parietal": ["CP5", "CP1", "P3", "P7", "Pz", "CP6", "CP2", "P4", "P8"],
    "occipital": ["PO3", "O1", "Oz", "PO4", "O2"],
}


def bandpass(x, low=4, high=45, fs=FS, order=4):
    nyq = fs / 2
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, x, axis=0)


def band_powers(win):
    # win: (samples, channels) -> dict band -> power of each channel
    freqs, psd = welch(win, fs=FS, nperseg=FS, axis=0)   # 1 Hz resolution
    df = freqs[1] - freqs[0]
    out = {}
    for name, (lo, hi) in BANDS.items():
        idx = (freqs >= lo) & (freqs < hi)
        out[name] = psd[idx].sum(axis=0) * df
    return out


def hjorth(win):
    d1 = np.diff(win, axis=0)
    d2 = np.diff(d1, axis=0)
    var0, var1, var2 = win.var(axis=0), d1.var(axis=0), d2.var(axis=0)
    activity = var0
    mobility = np.sqrt(var1 / var0)
    complexity = np.sqrt(var2 / var1) / mobility
    return activity.mean(), mobility.mean(), complexity.mean()


def extract_features(win, channels):
    f = {}
    bp = band_powers(win)
    ch_index = {c: i for i, c in enumerate(channels)}

    # 1) log band power per region
    for region, ch_list in REGIONS.items():
        idx = [ch_index[c] for c in ch_list if c in ch_index]
        for band in BANDS:
            f["log_" + band + "_" + region] = np.log10(bp[band][idx].mean() + 1e-12)

    # 2) relative band power (whole head)
    total = sum(bp[b].mean() for b in BANDS)
    for band in BANDS:
        f["rel_" + band] = bp[band].mean() / total

    # 3) band ratios
    theta, alpha, beta = bp["theta"].mean(), bp["alpha"].mean(), bp["beta"].mean()
    # log10 because ratios are very skewed
    f["log_theta_beta"] = np.log10(theta / beta)
    f["log_alpha_beta"] = np.log10(alpha / beta)
    f["log_engagement"] = np.log10(beta / (alpha + theta))

    # 4) frontal alpha asymmetry (positive = more right alpha = more left activity)
    if "F3" in ch_index and "F4" in ch_index:
        f["faa"] = np.log(bp["alpha"][ch_index["F4"]]) - np.log(bp["alpha"][ch_index["F3"]])

    # 5) Hjorth parameters (mean over channels)
    act, mob, comp = hjorth(win)
    f["hjorth_activity"] = np.log10(act)
    f["hjorth_mobility"] = mob
    f["hjorth_complexity"] = comp
    return f


if __name__ == "__main__":
    raw = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))
    quality = pd.read_csv(os.path.join(OUT_DIR, "channel_quality.csv"))
    bad = quality.loc[quality["bad"], "channel"].tolist()
    channels = [c for c in raw.columns if c != "time" and c not in bad]
    print("Remove bad channels:", bad, "-> use", len(channels), "channels")

    # filter + common average reference
    x = bandpass(raw[channels].values.astype(float))
    x = x - x.mean(axis=1, keepdims=True)

    clean = pd.DataFrame(x, columns=channels)
    clean.insert(0, "time", raw["time"].values)
    clean.to_csv(os.path.join(OUT_DIR, "eeg_clean.csv"), index=False)

    # sliding windows
    win_len = int(WIN_SEC * FS)
    step = int(STEP_SEC * FS)
    starts = list(range(0, len(x) - win_len + 1, step))

    # artifact rejection by peak amplitude of each window
    peak = np.array([np.abs(x[s:s + win_len]).max() for s in starts])
    med = np.median(peak)
    mad = np.median(np.abs(peak - med)) * 1.4826
    peak_z = (peak - med) / mad
    keep = peak_z < REJECT_Z
    print("Windows:", len(starts), "| rejected (artifact):", int((~keep).sum()),
          "| kept:", int(keep.sum()))

    rows = []
    for s, p, k in zip(starts, peak, keep):
        if not k:
            continue
        feats = extract_features(x[s:s + win_len], channels)
        feats = {"window": len(rows), "t_start": s / FS,
                 "t_center": (s + win_len / 2) / FS, "peak_uv": p, **feats}
        rows.append(feats)

    features = pd.DataFrame(rows)
    features.to_csv(os.path.join(OUT_DIR, "eeg_features.csv"), index=False)
    print("Feature table:", features.shape,
          "(", features.shape[1] - 4, "features )")
    print("Saved -> results/eeg_clean.csv, results/eeg_features.csv")
