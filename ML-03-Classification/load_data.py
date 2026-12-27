## =============================================================
## load_data.py
## Step 1 : Load the ECG heartbeat data and check it
##          1 row = 1 heartbeat, 187 samples at 125 Hz (about 1.5 s),
##          values 0-1, zero-padded at the end, last column = label
##          MIT-BIH : 5 classes (N, S, V, F, Q), official train / test files
##          PTB     : 2 classes (Normal, Abnormal)
## Can run alone : python load_data.py
## =============================================================

import os
import numpy as np
import pandas as pd

## ----- folders -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "result_csv")

## the csv files can be in data_/ or in the folder above this project
DATA_DIR = os.path.join(BASE_DIR, "data_")
if not os.path.exists(os.path.join(DATA_DIR, "mitbih_train.csv")):
    DATA_DIR = os.path.dirname(BASE_DIR)

FS = 125   ## sampling rate (Hz)
N_SAMPLES = 187

MITBIH_CLASSES = ["N", "S", "V", "F", "Q"]
MITBIH_FULL_NAMES = ["N: Normal", "S: Supraventricular", "V: Ventricular",
                     "F: Fusion", "Q: Unknown / Paced"]
PTB_CLASSES = ["Normal", "Abnormal"]


def read_beats(file_name):
    ## read one csv file -> X (beats) and y (labels)
    df = pd.read_csv(os.path.join(DATA_DIR, file_name), header=None)
    X = df.iloc[:, :-1].values.astype(np.float32)
    y = df.iloc[:, -1].values.astype(int)
    return X, y


def load_mitbih():
    X_train, y_train = read_beats("mitbih_train.csv")
    X_test, y_test = read_beats("mitbih_test.csv")
    return X_train, X_test, y_train, y_test


def load_ptb():
    X_n, y_n = read_beats("ptbdb_normal.csv")
    X_a, y_a = read_beats("ptbdb_abnormal.csv")
    return np.vstack([X_n, X_a]), np.concatenate([y_n, y_a])


def summary_rows(name, X, y, class_names):
    rows = []
    for c, cname in enumerate(class_names):
        n = int((y == c).sum())
        rows.append({"dataset": name, "class": cname, "n_beats": n,
                     "percent": round(100 * n / len(y), 2)})
    return rows


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    print("Data folder :", DATA_DIR)

    X_train, X_test, y_train, y_test = load_mitbih()
    X_ptb, y_ptb = load_ptb()

    rows = []
    for name, X, y, names in [("MIT-BIH train", X_train, y_train, MITBIH_CLASSES),
                              ("MIT-BIH test", X_test, y_test, MITBIH_CLASSES),
                              ("PTB", X_ptb, y_ptb, PTB_CLASSES)]:
        print("\n%s : %d beats x %d samples | missing values = %d | range %.2f - %.2f"
              % (name, X.shape[0], X.shape[1], np.isnan(X).sum(), X.min(), X.max()))
        rows += summary_rows(name, X, y, names)

    summary = pd.DataFrame(rows)
    print("\n--- Class count ---")
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"), index=False)

    ## first 5 beats (only the first 20 samples) to see what the data looks like
    head = pd.DataFrame(X_train[:5, :20]).round(3)
    head["label"] = y_train[:5]
    head.to_csv(os.path.join(CSV_DIR, "01_data_head.csv"), index=False)
    print("\nSaved 01_data_summary.csv and 01_data_head.csv in result_csv/")


if __name__ == "__main__":
    main()
