# load_data.py
# Step 1: Load the raw EEG recording and check data quality
#   - features_raw.csv = 1 EEG recording, 32 channels (10-20 system)
#   - 8064 samples at 128 Hz = 63 seconds (DEAP-style preprocessed EEG)
#   - drop the empty last column, check missing values
#   - find bad channels (std much larger than the other channels)
# Input : EEG-Dataset/features_raw.csv
# Output: results/eeg_raw.csv        (time + 32 channels)
#         results/channel_quality.csv (std of each channel + bad flag)

import os
import numpy as np
import pandas as pd

DATA_FILE = os.path.join("EEG-Dataset", "features_raw.csv")
OUT_DIR = "results"
FS = 128  # sampling rate (Hz)


def load_raw():
    df = pd.read_csv(DATA_FILE)
    # the csv ends every line with "," so pandas makes an empty column
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df


def find_bad_channels(df, z_limit=3.5):
    # robust z-score of channel std (median / MAD), a channel with a very
    # large std is usually noise (bad electrode contact)
    std = df.std()
    med = std.median()
    mad = np.median(np.abs(std - med)) * 1.4826
    z = (std - med) / mad
    quality = pd.DataFrame({"channel": std.index, "std": std.values,
                            "robust_z": z.values, "bad": (z > z_limit).values})
    return quality


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_raw()
    print("Data shape:", df.shape, "->", df.shape[1], "channels,",
          round(len(df) / FS, 1), "seconds at", FS, "Hz")
    print("Missing values:", int(df.isna().sum().sum()))

    # fill missing values (if any) by linear interpolation in time
    df = df.interpolate(limit_direction="both")

    quality = find_bad_channels(df)
    print("\nBad channels:", quality.loc[quality["bad"], "channel"].tolist())
    quality.round(3).to_csv(os.path.join(OUT_DIR, "channel_quality.csv"), index=False)

    out = df.copy()
    out.insert(0, "time", np.arange(len(df)) / FS)
    out.to_csv(os.path.join(OUT_DIR, "eeg_raw.csv"), index=False)
    print("Saved -> results/eeg_raw.csv, results/channel_quality.csv")
