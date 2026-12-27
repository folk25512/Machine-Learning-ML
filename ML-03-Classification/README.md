# ML-03-Classification: ECG Heartbeat Classification with Decision Tree

ECG Heartbeat Classification is a Python project that uses a **Decision Tree** to classify single ECG heartbeats into 5 classes (normal and 4 kinds of arrhythmia). Each heartbeat is first turned into **21 medical features** such as QRS width and beat length. The project includes data loading, data visualization, feature extraction, model training, parameter tuning, testing, and **5 extra experiments**: raw signal vs features, class imbalance, noise robustness, readable rules, and binary vs multi-class. Results are saved as `.csv` files and shown as graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [ECG Heartbeat Categorization Dataset (Kaggle, shayanfazeli/heartbeat)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| Beat format | 1 row = 1 heartbeat, 187 samples at 125 Hz (≈1.5 s), values 0–1, zero-padded at the end, last column = label |
| Main task: MIT-BIH (5 classes) | N = Normal, S = Supraventricular, V = Ventricular, F = Fusion, Q = Unknown / Paced |
| Train / Test | Official files: `mitbih_train.csv` 87,554 beats / `mitbih_test.csv` 21,892 beats |
| Class balance | Very imbalanced: N 82.8%, Q 7.3%, V 6.6%, S 2.5%, F 0.7% |
| Extra task: PTB (2 classes) | Normal 4,046 / Abnormal 10,506 beats, 80/20 stratified split (11,641 / 2,911) |
| Missing values | None |
| Features | 21 features from each beat (see below). No scaling: a tree only compares a value with a threshold. |
| Algorithm | DecisionTreeClassifier, random_state = 42 |
| Models | "Always N" (reference), Baseline (default parameters), Tuned (GridSearchCV) |
| Tuning | GridSearchCV, 3-fold stratified CV, 112 parameter sets, **scoring = macro F1** |
| Metrics | Accuracy, Precision, Recall, F1 (macro), confusion matrix, ROC AUC (binary task) |

**Why macro F1 instead of accuracy?** 82.8% of the beats are normal, so a model that always says "Normal" already gets 82.8% accuracy while it finds **zero** abnormal beats. Macro F1 gives every class the same weight, so mistakes on small classes count.

### The 21 features

| Feature | Meaning |
|---|---|
| `beat_len_s` | Length of the heartbeat cycle (the zero padding is removed) — an RR-interval idea, short = fast or premature beat |
| `qrs_width_s` | Time until the signal drops below 0.5 after the R peak — wide QRS is typical for ventricular beats |
| `mean`, `std`, `min`, `skew`, `kurtosis` | Shape statistics of the beat |
| `argmin_s` | Time of the lowest point |
| `max_after_qrs`, `argmax_after_qrs_s` | Height and time of the highest point after the QRS (T wave or next beat) |
| `max_slope` | Steepest change — a sharp or wide QRS |
| `mean_a_b_s` (10 windows) | Average amplitude between time a and b (0–0.08 s, 0.08–0.16 s, …, 1.04–1.5 s) |

## Workflow (Flowchart)

```mermaid
flowchart TD
    A[mitbih_train.csv / mitbih_test.csv<br/>ptbdb_normal.csv / ptbdb_abnormal.csv] --> B[load_data.py<br/>check missing values and class balance]
    B --> C[plot_data.py<br/>EDA: class count, average beat, beat length]
    C --> D[preprocess.py<br/>187 samples -> 21 medical features]
    D --> E[MIT-BIH: official train / test<br/>PTB: 80/20 stratified split]
    E --> F[decision_tree.py<br/>Baseline tree, default parameters]
    F --> G[fine_tune.py<br/>GridSearchCV 3-fold, scoring = macro F1<br/>depth curve + pruning curve]
    G --> H[dt_test.py<br/>Always N vs Baseline vs Tuned on test set]
    H --> I[analysis.py<br/>A raw vs features, B class weight,<br/>C noise, D readable rules, E binary PTB]
    I --> J[result_csv/ + result_plot/]
    J --> K[README.md summary]
```

## Project Structure

```text
ML-03-Classification/
├── run_proj.py           # Runs the whole project.
├── load_data.py          # Step 1: csv -> result_csv/01_data_summary.csv
├── plot_data.py          # Step 2: EDA graphs -> result_plot/02_*.png
├── preprocess.py         # Step 3: 21 features + split -> result_csv/train_data.csv, test_data.csv, ptb_*.csv
├── decision_tree.py      # Step 4: baseline tree -> result_csv/04_*.csv, model/dt_base.pkl
├── fine_tune.py          # Step 5: GridSearchCV + depth / pruning curves -> result_csv/05_*.csv, model/dt_best.pkl
├── dt_test.py            # Step 6: test + compare models -> result_csv/06_*.csv, result_plot/06_*.png
├── analysis.py           # Step 7: 5 extra experiments -> result_csv/07_*.csv, result_plot/07_*.png
├── plot_style.py         # Common colors and graph style
├── requirements.txt      # Python packages
├── data_/                # Raw data (download from Kaggle, see below)
├── result_csv/           # All output .csv files
├── result_plot/          # All output .png figures
└── model/                # Saved models (.pkl), created when running
```

Each file can run alone. If a file needs output from an earlier step (train/test files or a model), it runs that step first.

## Results

### The data

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/02_class_distribution.png" alt="Class distribution"></td>
    <td align="center" width="50%"><img src="result_plot/02_beat_length_by_class.png" alt="Beat length"></td>
  </tr>
  <tr>
    <td align="center"><b>Beats per class</b><br/>Normal beats are 82.8% of MIT-BIH. F (fusion) is only 0.7%.</td>
    <td align="center"><b>Beat length by class</b><br/>Fusion beats are much shorter (0.63 s on average vs 0.89 s for normal).</td>
  </tr>
</table>

<p align="center"><img src="result_plot/02_mean_beat_by_class.png" alt="Average beat per class" width="95%"></p>

### Classification Performance (MIT-BIH test set, 21,892 beats)

| Model | Accuracy | Precision | Recall | F1 (macro) | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| Always "N" (reference) | 0.828 | 0.166 | 0.200 | 0.181 | – | 1 |
| Decision Tree, baseline | 0.957 | 0.809 | **0.809** | 0.809 | 41 | 2,501 |
| Decision Tree, tuned | **0.963** | **0.869** | 0.789 | **0.824** | **16** | **1,126** |

| Class (tuned) | Precision | Recall | F1 | Test beats |
|---|---:|---:|---:|---:|
| N: Normal | 0.973 | 0.987 | 0.980 | 18,118 |
| S: Supraventricular | 0.790 | 0.624 | 0.697 | 556 |
| V: Ventricular | 0.907 | 0.874 | 0.890 | 1,448 |
| F: Fusion | 0.717 | 0.531 | 0.610 | 162 |
| Q: Unknown / Paced | 0.957 | 0.931 | 0.944 | 1,608 |

**Summary:** The tuned tree reaches 96.3% accuracy and macro F1 0.824, with a tree that is **2.2 times smaller** than the baseline (1,126 vs 2,501 leaves). The baseline overfits (train accuracy = 1.000). Tuning makes the tree more **careful**: precision goes up (0.809 → 0.869) but recall goes slightly down (0.809 → 0.789). V and Q are found well (F1 ≥ 0.89). S and F are the hardest: they are small classes, and their shape is close to normal beats.

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/06_confusion_matrix.png" alt="Confusion matrix"></td>
    <td align="center" width="50%"><img src="result_plot/06_compare_models.png" alt="Compare models"></td>
  </tr>
  <tr>
    <td align="center"><b>Confusion matrix</b><br/>Most mistakes are abnormal beats predicted as N (e.g., 36% of S beats). Abnormal classes are rarely confused with each other.</td>
    <td align="center"><b>Always N vs Baseline vs Tuned</b><br/>"Always N" has 83% accuracy but macro F1 of only 0.18.</td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/05_best_tree.png" alt="Tuned tree"></td>
    <td align="center" width="50%"><img src="result_plot/05_best_feature_importance.png" alt="Feature importance"></td>
  </tr>
  <tr>
    <td align="center"><b>Top of the tuned tree</b><br/>The first question is <code>qrs_width_s ≤ 0.036 s</code>. Wide-QRS beats are mostly V and Q, which matches medical knowledge.</td>
    <td align="center"><b>Feature importance (tuned)</b><br/>QRS width and the amplitude in the first 0.3 s are the most useful features.</td>
  </tr>
</table>

---
### Fine-Tuning Decision Tree Parameters

| Parameter | Values tested | Effect on result |
|---|---|---|
| `max_depth` | 8, 12, 16, 20, 25, 30, None | Biggest effect. Depth 8 gives CV F1 0.747, depth 16 gives 0.833. Deeper trees only raise the train score (overfitting). |
| `min_samples_leaf` | 1, 2, 5, 10 | 5 is best: leaves with at least 5 beats stop the tree from memorizing single beats. |
| `criterion` | gini, entropy | Entropy is slightly better. |
| `class_weight` | None, balanced | None is better for macro F1 (see experiment B for the trade-off). |

**Best parameters:** `criterion=entropy`, `max_depth=16`, `min_samples_leaf=5`, `class_weight=None` (CV macro F1 = 0.833)

**Pruning (`ccp_alpha`):** with `ccp_alpha = 2e-4` the tree shrinks from 905 to **394 leaves** (−56%), while CV F1 drops only from 0.833 to 0.830. A much smaller tree is almost as good.

<p align="center"><img src="result_plot/05_depth_and_pruning_curve.png" alt="Depth and pruning curves" width="95%"></p>

---
## Extra Experiments (`analysis.py`)

All experiments use the tuned parameters on the MIT-BIH test set, unless written otherwise.

### A. Raw signal vs medical features

| Input | Accuracy | Macro F1 | Training time | Leaves |
|---|---:|---:|---:|---:|
| Raw signal (187 samples) | 0.963 | **0.830** | 22.5 s | 1,071 |
| Medical features (21) | 0.963 | 0.824 | **2.7 s** | 1,126 |
| Both (208) | **0.964** | 0.823 | 21.9 s | 1,041 |

The features reach almost the same score with **9× fewer inputs and 8× faster training**. They also make the tree easy to explain ("QRS width > 0.036 s" instead of "sample 63 > 0.41"). Using both inputs does not help.

### B. Class imbalance: `class_weight = "balanced"`

| class_weight | Accuracy | Macro F1 | Recall S | Recall F |
|---|---:|---:|---:|---:|
| None | **0.963** | **0.824** | 0.624 | 0.531 |
| balanced | 0.931 | 0.768 | **0.719** | **0.722** |

Balanced weights find many more rare beats (F recall +19%, S recall +10%), but they also raise more false alarms, so accuracy and F1 go down. **For screening, where missing an abnormal beat is worse than a false alarm, `balanced` may be the better choice.**

### C. Noise robustness

Random Gaussian noise was added to the test beats (a wearable ECG is noisier than a hospital recording). The models were trained on clean data.

| Noise std | 0 | 0.01 | 0.02 | 0.03 | 0.05 | 0.08 |
|---|---:|---:|---:|---:|---:|---:|
| Raw signal, F1 | 0.830 | 0.819 | 0.785 | 0.742 | 0.658 | 0.550 |
| Medical features, F1 | 0.824 | 0.818 | **0.808** | **0.793** | **0.752** | **0.672** |

With noise, the feature model loses much less: at noise 0.05 its F1 is **0.094 higher** than the raw model. Features such as window averages smooth out the noise, while the raw tree depends on single samples.

### D. Readable rules (depth-4 tree)

A tree with only 16 leaves can be printed as rules (`result_csv/07_simple_rules.txt`). It reaches 89.9% accuracy, but macro F1 is only **0.449**: it misses most S and F beats. Easy-to-read rules are too simple for this problem. The tuned tree (depth 16) is needed.

### E. Binary vs multi-class (PTB: Normal vs Abnormal)

| Model | Accuracy | Macro F1 | Recall Normal | Recall Abnormal | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.926 | 0.908 | 0.875 | 0.946 | 0.911 |
| Tuned | 0.926 | 0.908 | 0.870 | 0.948 | 0.909 |

The same method also works for a **binary** task, with 92.6% accuracy. Tuning does not help here: the default tree is already about as good as possible with these features. Binary classification is easier to evaluate (one threshold, ROC AUC). In the multi-class task, the small classes pull the macro F1 down.

<table>
  <tr>
    <td align="center" width="50%"><img src="result_plot/07_noise_robustness.png" alt="Noise"></td>
    <td align="center" width="50%"><img src="result_plot/07_class_weight.png" alt="Class weight"></td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="result_plot/07_raw_vs_features.png" alt="Raw vs features"></td>
    <td align="center" width="50%"><img src="result_plot/07_binary_ptb.png" alt="Binary PTB"></td>
  </tr>
</table>

## Discussion and Limitations

- **Accuracy is misleading** on imbalanced data. Macro F1 and per-class recall show the real performance.
- **S and F are hard:** a supraventricular beat has a normal-looking QRS, and a fusion beat is a mix of normal and ventricular beats. A single beat without its neighbors does not show the timing between beats well.
- **Same patients in train and test:** the official split mixes beats from the same patients, so the real accuracy on a new patient is probably lower.
- **A single tree is unstable:** small changes in the data can change the tree. Ensembles such as Random Forest or Gradient Boosting usually do better.
- **Next steps:** add RR intervals to the previous and next beat, try Random Forest, and split train/test by patient.

## Applications

- Automatic screening of long Holter ECG recordings, marking abnormal beats for a cardiologist.
- Wearable heart monitors: the feature model is small, fast, and more robust to noise.
- Explainable decision support: the tree path shows **why** a beat was flagged (e.g., wide QRS).

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation on Windows

Run the following PowerShell commands from the project root. Use **64-bit Python 3.10** or newer.

### 1. Set Up

```powershell
py -3.10 --version
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat), unzip it and put the files here (or in the folder above the project):

```text
data_/
├── mitbih_train.csv
├── mitbih_test.csv
├── ptbdb_normal.csv
└── ptbdb_abnormal.csv
```

The raw files are not included in this repository because they are larger than the GitHub file limit (100 MB).

### 4. Run

```powershell
.\.venv\Scripts\python.exe run_proj.py
```

The whole project takes about 8 minutes (most of the time is the grid search). Or run each step alone, for example:

```powershell
.\.venv\Scripts\python.exe fine_tune.py
.\.venv\Scripts\python.exe analysis.py
```

## Summary

The tuned Decision Tree classifies ECG heartbeats into 5 classes with 96.3% accuracy and macro F1 0.824, using only 21 medical features. The tree is 2.2 times smaller than the baseline. Normal, ventricular, and paced beats are recognized well (F1 0.89–0.98), while supraventricular and fusion beats are the hardest (F1 0.70 and 0.61). The extra experiments show four things. First, medical features are as accurate as the raw signal, 8 times faster to train, and much more robust to noise. Second, class weights find more rare beats at the cost of more false alarms. Third, a very small readable tree is too simple. Fourth, the same method reaches 92.6% accuracy on the binary PTB task.

---

## สรุปภาษาไทย (สำหรับตอบใบงาน)

### ความสำคัญของการจำแนก (Classification)

การจำแนกเป็นการเรียนรู้แบบมีผู้สอน (Supervised Learning) คือให้แบบจำลองเรียนจากข้อมูลที่มี**ป้ายกำกับ** (คำตอบ) แล้วนำไปทายป้ายกำกับของข้อมูลใหม่
- **สองกลุ่ม (Binary):** ทายว่าเป็น A หรือ B เช่น ปกติ/ผิดปกติ (ชุดข้อมูล PTB)
- **หลายกลุ่ม (Multi-class):** ทายว่าเป็นกลุ่มไหนจากหลายกลุ่ม เช่น การเต้นของหัวใจ 5 ชนิด (ชุดข้อมูล MIT-BIH)

การจำแนกนำไปใช้กับข้อมูลได้หลายแบบ:
- **คลื่นสมอง (EEG):** จำแนกอารมณ์ ความเครียด หรือความง่วง
- **คลื่นหัวใจ (ECG):** จำแนกการเต้นผิดจังหวะเพื่อช่วยแพทย์วินิจฉัย
- **เครื่องจักร:** จำแนกสภาวะปกติ/ผิดปกติ เพื่อซ่อมก่อนเครื่องเสีย
- **การใช้ไฟฟ้า:** จำแนกระดับหรือรูปแบบการใช้ไฟของผู้ใช้

### กระบวนการเรียนรู้และการประเมินผล (ข้อ 2 ECG)

1. **ข้อมูลนำเข้า:** สัญญาณ ECG ครั้งละ 1 การเต้น (187 จุด, 125 Hz) พร้อมป้ายกำกับ 5 กลุ่ม แบ่ง train 87,554 ครั้ง และ test 21,892 ครั้ง
2. **การเตรียมข้อมูล:** ตรวจค่าว่าง (ไม่มี) → แปลงแต่ละการเต้นเป็น 21 คุณลักษณะที่มีความหมายทางการแพทย์ เช่น ความกว้าง QRS ความยาวการเต้น → ไม่ต้องปรับมาตราส่วน เพราะ Decision Tree แค่เทียบค่ากับเกณฑ์
3. **กระบวนการเรียนรู้:** Decision Tree สร้างคำถามแบบ "ใช่/ไม่ใช่" ต่อกันเป็นต้นไม้ เช่น "ความกว้าง QRS เกิน 0.036 วินาทีไหม" แล้วปรับพารามิเตอร์ด้วย GridSearchCV โดยวัดด้วย macro F1
4. **การประเมินผล:** Accuracy, Precision, Recall, F1 และ Confusion Matrix เนื่องจากข้อมูลไม่สมดุล (ปกติ 82.8%) จึงใช้ **macro F1** เป็นตัวหลัก เพราะโมเดลที่ทายว่า "ปกติ" ทุกครั้งก็ได้ Accuracy 82.8% แล้ว
5. **ผลลัพธ์:** โมเดลที่ปรับแล้วได้ Accuracy 96.3% และ macro F1 0.824 ต้นไม้เล็กลง 2.2 เท่า จำแนกกลุ่ม N, V, Q ได้ดี แต่กลุ่ม S และ F ยังยาก
6. **การทดลองเพิ่มเติม:**
   - คุณลักษณะทางการแพทย์แม่นพอๆ กับสัญญาณดิบ แต่เทรนเร็วกว่า 8 เท่า และทนสัญญาณรบกวนได้ดีกว่ามาก
   - `class_weight="balanced"` ช่วยหาการเต้นที่พบน้อยได้มากขึ้น แต่แจ้งเตือนผิดบ่อยขึ้น
   - ต้นไม้เล็กที่อ่านเป็นกฎได้ง่าย (ลึก 4 ชั้น) ง่ายเกินไปสำหรับโจทย์นี้
   - วิธีเดียวกันใช้กับงานจำแนกสองกลุ่ม (PTB) ได้ Accuracy 92.6%
7. **ข้อจำกัด:** ข้อมูลไม่สมดุล ข้อมูล train/test มาจากผู้ป่วยกลุ่มเดียวกัน และต้นไม้ต้นเดียวไม่เสถียร ควรลอง Random Forest ต่อ

## References

[1] Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45–50.

[2] Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG heartbeat classification: A deep transferable representation. *IEEE International Conference on Healthcare Informatics (ICHI)*, 443–444.

[3] Breiman, L., Friedman, J., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth.
