## =============================================================
## preprocess.py
## Step 3 : Turn every heartbeat (187 numbers) into 21 features
##          that have a medical meaning, then save train / test files
##
##   Why features and not the raw 187 samples?
##   - a tree that splits on "QRS width" is easy to explain to a doctor,
##     a split on "sample 63" is not
##   - fewer inputs -> faster training (raw vs features is tested in analysis.py)
##
##   Features (all from one beat, no label is used):
##     beat_len_s        length of the heartbeat cycle (RR interval idea)
##     qrs_width_s       time until the signal drops below 0.5 after the R peak
##     mean, std, min, skew, kurtosis    shape statistics of the beat
##     argmin_s          time of the lowest point (S wave)
##     max_after_qrs     highest point after the QRS (T wave or next R)
##     argmax_after_qrs_s  time of that point
##     max_slope         steepest change (sharp or wide QRS)
##     mean_a_b_s        average amplitude between time a and b (10 windows)
##
##   MIT-BIH : official train file / test file
##   PTB     : no official split -> 80 / 20 stratified split
## No scaling is needed: a Decision Tree only compares a value with a threshold.
## Can run alone : python preprocess.py
## =============================================================

import os
import warnings
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split

from load_data import load_mitbih, load_ptb, CSV_DIR, FS

## ----- settings -----
TEST_SIZE = 0.2          ## only for PTB
RANDOM_STATE = 42
TARGET = "label"
WINDOWS = [(0, 0.08), (0.08, 0.16), (0.16, 0.24), (0.24, 0.32), (0.32, 0.40),
           (0.40, 0.56), (0.56, 0.72), (0.72, 0.88), (0.88, 1.04), (1.04, 1.50)]

TRAIN_FILE = os.path.join(CSV_DIR, "train_data.csv")
TEST_FILE = os.path.join(CSV_DIR, "test_data.csv")
PTB_TRAIN_FILE = os.path.join(CSV_DIR, "ptb_train_data.csv")
PTB_TEST_FILE = os.path.join(CSV_DIR, "ptb_test_data.csv")


def make_features(X):
    ## X : (n_beats, 187) -> DataFrame (n_beats, 21)
    X = np.asarray(X, dtype=np.float32)
    n, m = X.shape
    t = np.arange(m)

    ## real beat length = last non-zero sample (the rest is padding)
    length = m - np.argmax((X != 0)[:, ::-1], axis=1)
    length = np.maximum(length, 12)
    beat = np.where(t[None, :] < length[:, None], X, np.nan)   ## padding -> NaN
    after_qrs = np.where(t[None, :] >= 10, beat, np.nan)

    f = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f["beat_len_s"] = length / FS
        f["qrs_width_s"] = np.argmax(X < 0.5, axis=1) / FS
        f["mean"] = np.nanmean(beat, axis=1)
        f["std"] = np.nanstd(beat, axis=1)
        f["min"] = np.nanmin(beat, axis=1)
        f["skew"] = skew(beat, axis=1, nan_policy="omit")
        f["kurtosis"] = kurtosis(beat, axis=1, nan_policy="omit")
        f["argmin_s"] = np.nanargmin(beat, axis=1) / FS
        f["max_after_qrs"] = np.nanmax(after_qrs, axis=1)
        f["argmax_after_qrs_s"] = np.argmax(np.nan_to_num(after_qrs, nan=-1), axis=1) / FS
        f["max_slope"] = np.abs(np.diff(X, axis=1)).max(axis=1)
        for a, b in WINDOWS:
            f["mean_%.2f_%.2fs" % (a, b)] = X[:, int(a * FS):int(b * FS)].mean(axis=1)

    df = pd.DataFrame(f)
    return df.fillna(0).astype(float)


FEATURES = list(make_features(np.ones((1, 187))).columns)


def save_split(X_train, X_test, y_train, y_test, train_file, test_file):
    train = make_features(X_train)
    train[TARGET] = y_train
    test = make_features(X_test)
    test[TARGET] = y_test
    train.round(5).to_csv(train_file, index=False)
    test.round(5).to_csv(test_file, index=False)
    return train, test


def load_train_test(dataset="mitbih"):
    ## used by other files : read the saved train / test csv
    ## if not found, run preprocess first
    files = {"mitbih": (TRAIN_FILE, TEST_FILE), "ptb": (PTB_TRAIN_FILE, PTB_TEST_FILE)}
    train_file, test_file = files[dataset]
    if not (os.path.exists(train_file) and os.path.exists(test_file)):
        print("Train/Test file not found -> run preprocess first")
        main()
    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    ## MIT-BIH : official split
    X_train, X_test, y_train, y_test = load_mitbih()
    train, test = save_split(X_train, X_test, y_train, y_test, TRAIN_FILE, TEST_FILE)
    print("MIT-BIH train :", train.shape, "| test :", test.shape)

    ## PTB : stratified 80 / 20 split (keep the same class ratio)
    X, y = load_ptb()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE,
                                              random_state=RANDOM_STATE, stratify=y)
    ptb_train, ptb_test = save_split(X_tr, X_te, y_tr, y_te, PTB_TRAIN_FILE, PTB_TEST_FILE)
    print("PTB train     :", ptb_train.shape, "| test :", ptb_test.shape)

    ## feature average per class (to see if the features make sense)
    means = train.groupby(TARGET)[FEATURES].mean().T
    means.columns = ["N", "S", "V", "F", "Q"]
    means.round(4).to_csv(os.path.join(CSV_DIR, "03_feature_mean_by_class.csv"))
    print("\n--- Feature average per class (MIT-BIH train) ---")
    print(means.loc[["beat_len_s", "qrs_width_s", "max_slope", "min"]].round(3))
    print("\nSaved train_data.csv, test_data.csv, ptb_train_data.csv, ptb_test_data.csv in result_csv/")


if __name__ == "__main__":
    main()
