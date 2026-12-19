# ML-02-Clustering: EEG Brain-State Clustering

EEG Clustering is a Python project that groups EEG signals into **brain states** without labels. It uses two methods:

1. **K-Means on band-power features** — the recording is cut into 2-second windows, each window becomes a feature vector (theta / alpha / beta / gamma power, band ratios, Hjorth parameters), and K-Means groups windows with similar brain activity.
2. **EEG microstates** — a polarity-invariant (modified) K-Means groups the *scalp voltage maps* into 4 classes that last about 50–90 ms.

The project covers data loading, quality checks, filtering, artifact rejection, feature extraction, clustering, evaluation, parameter tuning and algorithm comparison. Results are saved as `.csv` files and shown as graphs.

### Dataset and Experiment Setup

| Setting | Value |
| --- | --- |
| Dataset | [EEG Dataset — EEG emotion classification (Kaggle, samnikolas)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset), file `features_raw.csv` |
| Recording | 1 recording, 32 channels (10-20 system), 8,064 samples, 128 Hz = 63 s (DEAP-style preprocessed, already band-passed 4–45 Hz) |
| Labels | **None** in this file → unsupervised evaluation only |
| Quality check | Robust z-score of channel std → **FC2** removed as a bad channel (std 87.6 µV vs median ≈ 12 µV) |
| Preprocessing | Butterworth band-pass 4–45 Hz, common average reference (CAR) |
| Windows | 2 s windows, 0.25 s step → 245 windows, **14 rejected** as artifact (peak amplitude robust z > 4) → 231 windows |
| Features | 31 features: log band power (theta, alpha, beta, gamma) × 5 regions, relative band power, log theta/beta, log alpha/beta, log engagement, frontal alpha asymmetry, Hjorth activity / mobility / complexity |
| Scaling | StandardScaler (mean 0, std 1) |
| Algorithm 1 | K-Means, n_init = 10, random_state = 42, k chosen by silhouette (k = 2–10) |
| Algorithm 2 | Microstates: 2–20 Hz, GFP peaks, modified K-Means (k = 4, 20 restarts) |
| Visualization | PCA to 2D (PC1 + PC2 explain 76.5% of the variance), state timeline, topographic maps |

## Workflow (Flowchart)

```mermaid
flowchart TD
    A[features_raw.csv<br/>32 ch x 8064 samples, 128 Hz] --> B[load_data.py<br/>drop empty column, check missing values]
    B --> C{Channel std<br/>robust z > 3.5?}
    C -- yes --> C1[Remove bad channel FC2]
    C -- no --> D
    C1 --> D[preprocess.py<br/>band-pass 4-45 Hz + common average reference]
    D --> E[Sliding windows<br/>2 s, step 0.25 s]
    E --> F{Peak amplitude<br/>robust z > 4?}
    F -- yes --> F1[Reject window as artifact]
    F -- no --> G[Extract 31 features<br/>band power, ratios, FAA, Hjorth]
    G --> H[StandardScaler]
    H --> I[k_mean.py<br/>Elbow + Silhouette k = 2..10]
    I --> J[K-Means with best k]
    J --> K[Name states from band power<br/>timeline + PCA]
    D --> M[microstate.py<br/>2-20 Hz, remove high-GFP artifacts]
    M --> N[Maps at GFP peaks]
    N --> O[Modified K-Means k = 4]
    O --> P[Back-fit all samples<br/>coverage, duration, GEV]
    K --> Q[evaluation.py<br/>silhouette, DB, CH, stability ARI, temporal consistency]
    P --> Q
    Q --> R[tune_kmean.py<br/>grid search + compare K-Means / Ward / GMM]
    R --> S[plot_result.py<br/>figures/*.png]
    S --> T[README.md summary]
```

## Project Structure

```text
ML-02/
├── run_all.py            # Runs the whole project.
├── load_data.py          # Step 1: csv -> results/eeg_raw.csv, channel_quality.csv
├── preprocess.py         # Step 2: filter + windows + features -> results/eeg_features.csv
├── k_mean.py             # Step 3: elbow + K-Means + PCA -> results/cluster_result.csv
├── microstate.py         # Step 4: microstate clustering -> results/microstate_*.csv
├── evaluation.py         # Step 5: metrics + stability -> results/evaluation.csv
├── tune_kmean.py         # Step 6: tuning + algorithm comparison -> results/tuning_*.csv
├── plot_result.py        # Step 7: read csv -> figures/*.png
├── requirements.txt      # Python packages
├── EEG-Dataset/          # Raw data: features_raw.csv
├── results/              # All output .csv files
└── figures/              # All output .png figures
```

## Results

### 1) K-Means brain states

The silhouette score is highest at **k = 2**, so the recording is split into two brain states:

| State | Windows | Time | rel. theta | rel. beta | rel. gamma | Peak amplitude |
|---|---:|---:|---:|---:|---:|---:|
| Beta-dominant (active background) | 128 | 55.4% | 0.28 | 0.31 | 0.22 | 66 µV |
| Theta-dominant (slow high-amplitude bursts) | 103 | 44.6% | 0.66 | 0.11 | 0.05 | 161 µV |

<table>
  <tr>
    <td align="center"><img src="figures/5_state_timeline.png" alt="Brain state over time"></td>
  </tr>
  <tr>
    <td align="center"><b>Brain state over time</b><br/>The theta state appears as repeated bursts of about 1–3 s. Beta power drops at the same time.</td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/3_elbow.png" alt="Elbow and silhouette"></td>
    <td align="center" width="50%"><img src="figures/4_cluster_pca.png" alt="PCA"></td>
  </tr>
  <tr>
    <td align="center"><b>Choosing k</b><br/>Silhouette is highest at k = 2.</td>
    <td align="center"><b>PCA</b><br/>The two states separate mainly along PC1.</td>
  </tr>
</table>

<p align="center"><img src="figures/6_state_profile.png" alt="Feature profile" width="90%"></p>

### 2) EEG microstates (k = 4)

| Microstate | Coverage | Mean duration | Occurrence | GEV |
|---|---:|---:|---:|---:|
| MS1 | 37.3% | 90 ms | 4.1 /s | 32.0% |
| MS2 | 27.2% | 74 ms | 3.7 /s | 17.3% |
| MS3 | 22.3% | 65 ms | 3.4 /s | 16.0% |
| MS4 | 13.1% | 50 ms | 2.6 /s | 4.5% |
| **Total** | | | | **69.8%** |

<p align="center"><img src="figures/8_microstate_maps.png" alt="Microstate maps" width="90%"></p>

### Clustering Performance

The file has no labels, so Accuracy / Precision / Recall / F1 **cannot** be calculated. We use internal, stability and temporal metrics instead.

| Model | Metric | Value | Meaning |
|---|---|---:|---|
| K-Means (k = 2) | Silhouette | **0.368** | Clusters are reasonably separated (> 0.25) |
| K-Means (k = 2) | Davies-Bouldin | 1.060 | Lower is better |
| K-Means (k = 2) | Calinski-Harabasz | 191.8 | Higher is better |
| K-Means (k = 2) | ARI over 20 seeds | 0.943 | Almost the same result every run |
| K-Means (k = 2) | ARI bootstrap (50 × 80% data) | **0.951** (min 0.802) | Stable when data changes |
| K-Means (k = 2) | Mean state duration | **2.14 s** vs 0.50 s if random | States last in time → they are real patterns, not noise |
| Microstate (k = 4) | GEV | **69.8%** | Within the usual 60–80% range for 4 microstates |
| Microstate (k = 4) | Mean duration | 75 ms | Within the usual 60–120 ms range |

<p align="center"><img src="figures/7_stability.png" alt="Stability" width="80%"></p>

---
### Fine-Tuning and Algorithm Comparison

| Parameter | Values tested | Effect on result |
|---|---|---|
| `scaler` | standard, minmax, robust | MinMax gives the highest silhouette (0.418), but the clusters are almost the same as Standard (ARI 0.97). Silhouette values from different scalers are not directly comparable. |
| `n_clusters` | 2, 3, 4, 5, 6 | k = 2 is best for every scaler. |
| `n_init` | 1, 10, 20 | n_init = 1 is unstable (inertia std ≈ 78 over 10 seeds); n_init ≥ 10 is stable (std < 0.4). |
| `init` | k-means++, random | Similar when n_init ≥ 10. |
| `max_iter` | 10, 100, 300 | No difference; K-Means converges in a few iterations. |
| `algorithm` | lloyd, elkan | Same results. |
| Other algorithms | Agglomerative (Ward), GMM | K-Means has the highest silhouette for every k. GMM agrees with K-Means at k = 3 (ARI 0.90). |

<table>
  <tr>
    <td align="center" width="60%"><img src="figures/10_tuning_compare.png" alt="Tuning"></td>
    <td align="center" width="40%"><img src="figures/11_tuning_stability.png" alt="Stability of init"></td>
  </tr>
</table>

**Conclusion:** Tuning K-Means does not change the main result (two brain states). Using more data (more trials and subjects) and better artifact removal would help more than more tuning.

## Discussion and Limitations

- **Theta state = bursts.** The theta state matches large bursts seen on almost all channels at the same time (figure `1_raw_signal.png`). They may be real slow-wave activity, but they may also be movement or electrode artifacts. Without labels or an EOG channel, we cannot be sure.
- **Only one recording (63 s).** The results describe this one person and trial. They cannot be generalized.
- **No labels.** We cannot compute Accuracy / F1. If emotion labels (valence / arousal) are added, cluster purity, ARI and NMI can be used, like in the teacher's Bonn example.
- **K-Means assumptions.** K-Means prefers round clusters of similar size, and k must be chosen by hand.
- **Microstate maps** are noisier than the classic A–D maps because the data is short and contains artifacts.

## Applications

- Monitoring attention or drowsiness (driver, student, operator) by tracking the time spent in each brain state.
- Automatic artifact and bad-segment detection before training a classifier.
- Labeling help: clusters can suggest groups of windows for a human expert to label, then a supervised model can be trained.
- Brain–computer interfaces and neurofeedback (e.g., alpha / beta training).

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

Download `features_raw.csv` from [Kaggle](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) and put it here:

```text
EEG-Dataset/features_raw.csv
```

### 4. Run

```powershell
.\.venv\Scripts\python.exe run_all.py
```

The whole project takes about 30 seconds. Outputs go to `results/` and `figures/`.

## Summary

K-Means separates the 63-second EEG recording into two stable brain states: a **beta-dominant background state** (55% of the time) and a **theta-dominant burst state** (45%). The result is stable (bootstrap ARI 0.95), and the states last about 2 s, four times longer than random. Microstate analysis finds 4 scalp-map classes that explain 69.8% of the variance, with durations (50–90 ms) in the normal range. Because there are no labels and only one recording, the meaning of each state should be checked with more data.

---

## สรุปภาษาไทย (สำหรับตอบใบงาน)

### ความสำคัญของการจัดกลุ่ม (Clustering)

การจัดกลุ่มเป็นการเรียนรู้แบบไม่มีผู้สอน (Unsupervised Learning) ที่แบ่งข้อมูลออกเป็นกลุ่มตามความคล้ายคลึงของคุณลักษณะ โดยไม่ต้องรู้คำตอบล่วงหน้า จึงสำคัญมากกับข้อมูลสัญญาณที่มีปริมาณมากแต่การติดป้ายกำกับทำได้ยากและแพง

- **สัญญาณไฟฟ้าสมอง (EEG):** แบ่งช่วงเวลาที่สมองอยู่ในสภาวะต่างกัน เช่น ผ่อนคลาย ตั้งใจ ง่วง หรือช่วงที่มีสัญญาณรบกวน
- **สัญญาณไฟฟ้าหัวใจ (ECG):** จัดกลุ่มรูปคลื่นการเต้นของหัวใจ เพื่อหาจังหวะการเต้นผิดปกติ (arrhythmia)
- **เครื่องจักร:** จัดกลุ่มสภาวะการทำงานจากการสั่นสะเทือนหรือกระแสไฟฟ้า เพื่อตรวจจับความผิดปกติก่อนเครื่องเสีย (predictive maintenance)
- **การใช้พลังงานไฟฟ้า:** จัดกลุ่มรูปแบบการใช้ไฟของผู้ใช้ เช่น กลุ่มใช้ไฟกลางคืน กลุ่มใช้ไฟกลางวัน เพื่อวางแผนพลังงานและตั้งราคา

เมื่อข้อมูล **มีป้ายกำกับ** เราสามารถนำผลการจัดกลุ่มไปเทียบกับป้ายกำกับจริง (ARI, NMI, Purity) เพื่อดูว่ากลุ่มที่ได้ตรงกับพฤติกรรมจริงหรือไม่ และใช้กลุ่มเป็นคุณลักษณะเพิ่มเติมให้แบบจำลองจำแนก (classification) ได้

### กระบวนการเรียนรู้และการประเมินผลของงานนี้ (ข้อ 1 EEG)

1. **ข้อมูลนำเข้า:** ไฟล์ `features_raw.csv` สัญญาณ EEG 32 ช่อง ความถี่สุ่ม 128 Hz ยาว 63 วินาที (8,064 จุด) ไม่มีป้ายกำกับ
2. **การเตรียมข้อมูล:** ตรวจค่าว่าง → หาช่องสัญญาณเสียด้วย robust z-score (ตัด FC2) → กรองความถี่ 4–45 Hz → อ้างอิงค่าเฉลี่ยทุกช่อง (CAR) → ตัดเป็นหน้าต่าง 2 วินาที เลื่อนทีละ 0.25 วินาที → ตัดหน้าต่างที่มีสัญญาณรบกวน 14 หน้าต่าง → สกัด 31 คุณลักษณะ (กำลังคลื่น theta/alpha/beta/gamma ตามบริเวณสมอง อัตราส่วนคลื่น FAA และ Hjorth) → ปรับมาตราส่วนด้วย StandardScaler
3. **กระบวนการเรียนรู้:** K-Means ลอง k = 2–10 เลือก k จากค่า Silhouette สูงสุด (k = 2) และวิเคราะห์ Microstate ด้วย modified K-Means (k = 4)
4. **การประเมินผล:** เนื่องจากไม่มีป้ายกำกับ จึงใช้ Silhouette (0.368), Davies-Bouldin (1.06), Calinski-Harabasz (191.8), ความเสถียร ARI แบบ bootstrap (0.95) และความต่อเนื่องในเวลา (สภาวะคงอยู่เฉลี่ย 2.14 วินาที เทียบกับ 0.50 วินาทีถ้าสุ่ม) ส่วน Microstate ใช้ GEV (69.8%)
5. **ผลลัพธ์:** ได้ 2 สภาวะสมอง คือ สภาวะคลื่น beta เด่น (ช่วงปกติ/ตื่นตัว 55%) และสภาวะคลื่น theta เด่นที่มาเป็นช่วงแอมพลิจูดสูง (45%) ซึ่งอาจเป็นคลื่นช้าจริงหรือสัญญาณรบกวน ต้องยืนยันด้วยข้อมูลที่มีป้ายกำกับ
6. **ข้อจำกัด:** มีข้อมูลเพียง 1 การบันทึก ไม่มีป้ายกำกับ และ K-Means ต้องกำหนด k เอง

## References

[1] Koelstra, S., et al. (2012). DEAP: A database for emotion analysis using physiological signals. *IEEE Transactions on Affective Computing, 3*(1), 18–31.

[2] Michel, C. M., & Koenig, T. (2018). EEG microstates as a tool for studying the temporal dynamics of whole-brain neuronal networks: A review. *NeuroImage, 180*, 577–593.

[3] Pascual-Marqui, R. D., Michel, C. M., & Lehmann, D. (1995). Segmentation of brain electrical activity into microstates: Model estimation and validation. *IEEE Transactions on Biomedical Engineering, 42*(7), 658–665.

[4] Hjorth, B. (1970). EEG analysis based on time domain properties. *Electroencephalography and Clinical Neurophysiology, 29*(3), 306–310.
