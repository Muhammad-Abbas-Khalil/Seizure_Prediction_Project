# Seizure Prediction Project
**Major Assignment — Machine Learning**
**Student:** Muhammad Abbas Khalil
**BSCS-VI-A**
**Due:** May 15, 2026

---

## Project Overview
This project investigates how preprocessing choices, model complexity, and regularisation strategies affect generalisation performance in epileptic seizure prediction tasks using EEG data and Logistic Regression.

---

## Folder Structure
```
Seizure_Prediction_Project/
├── data/
│   ├── bonn_eeg_compiled.csv          # 500 rows, 4097 features, binary (4:1 imbalance)
│   ├── EEG_Scaled_data.csv            # 2129 rows, 36864 channels, binary (5:1 imbalance)
│   └── Epileptic Seizure Recognition.csv  # 11500 rows, 178 features, binary (4:1 imbalance)
├── notebooks/
│   └── Major_Assignment_Abbas.ipynb   # Complete analysis notebook
├── report/
│   └── report.pdf                     # IEEE-format report
└── README.md
```

---

## Datasets

| Dataset | Rows | Features | Seizure | Non-Seizure | Imbalance Ratio |
|---------|------|----------|---------|-------------|-----------------|
| [Bonn EEG](https://www.kaggle.com/datasets/ashwanikumari/bonn-university-eeg) | 500 | 4,097 | 100 | 400 | 1:4 |
| [Epileptic Seizure Recognition](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition) | 11,500 | 178 | 2,300 | 9,200 | 1:4 |
| [EEG Scaled Data](https://www.kaggle.com/datasets/subirbiswas19/eeg-dataset) | 2,129 | 36,864 | 342 | 1,787 | 1:5 |

> **Note:** The `bonn_eeg_compiled.csv` and `Epileptic Seizure Recognition.csv` datasets are included directly in the repository in the `data/` folder. However, because the `EEG_Scaled_data.csv` dataset is approximately 2.6 GB (which exceeds GitHub's 100 MB file limit), it is not tracked here. Please download it directly using the link in the table above and place it in the `data/` directory to run the full pipeline.

---

## Preprocessing Pipelines

**Pipeline A:** StandardScaler → SelectKBest (top 50 features)
- Reduces dimensionality via statistical feature selection
- Output shape: (n_samples, 50)

**Pipeline B:** MinMaxScaler → PCA (30 components)
- Reduces dimensionality via variance-based compression
- Bonn: 70.2% variance | Epileptic: 86.5% | EEG Scaled: 84.8%

---

## Key Results

### Baseline (Logistic Regression, C=1, L2)
| Dataset | Pipeline | Accuracy | F1 | PR-AUC |
|---------|----------|----------|----|--------|
| Bonn EEG | A | 0.90 | 0.6667 | 0.8043 |
| Bonn EEG | B | 0.88 | 0.5714 | 0.6421 |
| Epileptic | A | 0.81 | 0.1031 | 0.4805 |
| Epileptic | B | 0.81 | 0.0591 | 0.4413 |
| EEG Scaled | A | 0.86 | 0.3441 | 0.4236 |
| EEG Scaled | B | 0.84 | 0.0286 | 0.2519 |

### Regularization (Pipeline A)
- L1, L2, ElasticNet produce similar F1 on Bonn (0.6667)
- L1 introduces sparsity (44% zero coefficients on Bonn)
- L2 achieves best PR-AUC on Bonn (0.8043)

### Imbalance Handling (Best results)
- **Class Weighting** best on Bonn: F1=0.7879, Recall=0.65
- **SMOTE** best on Epileptic: F1=0.3829, Recall=0.487
- No handling → high precision but very low recall (model ignores minority class)

---

## How to Run

1. Open `notebooks/Major_Assignment_Abbas.ipynb` in Google Colab
2. Upload all 3 CSV files from the `data/` folder
3. Run all cells in order (top to bottom)
4. Total runtime: ~5 minutes

**Required libraries** (auto-installed in Cell 1):
```
pandas, numpy, matplotlib, seaborn, scikit-learn, imbalanced-learn
```

---

## Main Findings
1. **Pipeline A consistently outperforms Pipeline B** — feature selection preserves discriminative signal better than PCA for EEG data
2. **L2 regularisation generalises best** across all 3 datasets by PR-AUC
3. **Class weighting is the most practical imbalance technique** — no data modification needed, best F1 on Bonn
4. **SMOTE significantly improves recall** on severely imbalanced data (Epileptic: 0.054 → 0.487)
5. **Preprocessing order matters** — scaling before selection (Pipeline A) outperforms scaling before PCA (Pipeline B)