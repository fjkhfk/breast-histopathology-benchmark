![Python](https://img.shields.io/badge/PYTHON-3.10%2B-22272e?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-22272e?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-22272e?style=for-the-badge&logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-22272e?style=for-the-badge&logo=opencv&logoColor=white)

# Breast Histopathology Benchmark (`breast-histopathology-benchmark`)

Reproducible binary classification benchmark (`benign` vs. `malignant`) on **BreakHis 400X** breast histopathology images. This initial release (v1) makes no clinical diagnostic claims; it establishes a **patient-level (`patient_id`) split without data leakage** to compare handcrafted feature pipelines (**SVM-RBF**, **LightGBM**) against end-to-end convolutional neural networks (**Custom CNN**, **ResNet50**, **DenseNet121**) under a shared evaluation setup.

## Data Split and Leakage Check

Standard random splits on BreakHis allow tissue slides from the same patient to appear across training, validation, and test sets, causing patient-identity leakage. Here, data is split by `patient_id` groups and verified with `pytest` (`tests/test_split.py`):

| Split | Rows | Unique Patients | Positive Rate (`malignant`) |
| :--- | :---: | :---: | :---: |
| **train** | 1,101 | 52 | 0.6712 |
| **val** | 258 | 13 | 0.8411 |
| **test** | 334 | 16 | 0.5689 |

Because grouping is patient-based, the positive rate differs across splits (0.8411 in val vs. 0.5689 in test).

### Sample Patches

| Benign (`A` - Adenosis) | Benign (`PT` - Phyllodes Tumor) | Malignant (`DC` - Ductal Carcinoma) | Malignant (`PC` - Papillary Carcinoma) |
| :---: | :---: | :---: | :---: |
| ![Benign Adenosis](docs/SOB_B_A-14-22549G-400-005.png) | ![Benign Phyllodes Tumor](docs/SOB_B_PT-14-21998AB-400-044.png) | ![Malignant Ductal Carcinoma](docs/SOB_M_DC-14-13993-400-010.png) | ![Malignant Papillary Carcinoma](docs/SOB_M_PC-15-190EF-400-015.png) |

## Design Choices, Scope Boundaries, and Rationale

- **Color + GLCM Instead of `HOG`, `SIFT/SURF`:** Histopathology patches are characterized by cellular/nuclear texture and staining patterns rather than rigid object contours (`HOG`) or local keypoint matching (`SIFT/SURF`). RGB color features and **GLCM** texture descriptors provide a fast, interpretable classical baseline.
- **Targeted Hyperparameter Selection:** **SVM** tuned `C` (`[0.1, 1.0, 10.0]`) on `val` after training on `train`; **LightGBM** used fixed config parameters with `early_stopping` on `val`; and **deep learning models** (`custom_cnn`, `resnet50`, `densenet121`) saved the checkpoint with the lowest `val_loss` under fixed config settings. Broader tuning remains open for future iterations.
- **Fixed `0.5` Decision Threshold and Metric Tracking:** Metrics are evaluated at a fixed `0.5` threshold, reporting `Accuracy`, `Precision`, `Recall`, `F1`, `ROC-AUC`, and `PR-AUC` together with `TP`, `TN`, `FP`, and `FN` counts. Post-hoc threshold tuning on `val` is left for a later iteration.
- **Generalization Gap Between `val` and `test`:** High `Recall` (`0.96+`) across models rules out complete failure to learn the positive class. Still, `svm_rbf` (`val` F1 `0.9594` -> `test` F1 `0.8114`) and `lightgbm` (`val` F1 `0.9434` -> `test` F1 `0.7699`) drop on `test` with higher `FP` counts (`81` and `104`), reflecting sensitivity to unseen patient groups (`16` test patients vs. `13` val patients), class-rate shifts, and the fixed `0.5` threshold.

## Benchmark Results (`threshold = 0.5`)

### Validation Set (`val`, `n = 258`, 13 patients)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FN | FP | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **svm_rbf** | **0.9341** | 0.9950 | **0.9263** | **0.9594** | **0.9746** | **0.9954** | 201 | 16 | 1 | 40 |
| **custom_cnn** | 0.9186 | **1.0000** | 0.9032 | 0.9492 | 0.9522 | 0.9919 | 196 | 21 | 0 | 41 |
| **lightgbm** | 0.9070 | 0.9662 | 0.9217 | 0.9434 | 0.9715 | 0.9948 | 200 | 17 | 7 | 34 |
| **densenet121** | 0.9109 | 0.9850 | 0.9078 | 0.9448 | 0.9444 | 0.9904 | 197 | 20 | 3 | 38 |
| **resnet50** | 0.9031 | 0.9948 | 0.8894 | 0.9392 | 0.9517 | 0.9913 | 193 | 24 | 1 | 40 |

### Test Set (`test`, `n = 334`, 16 patients)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FN | FP | TN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **resnet50** | **0.8593** | **0.8122** | 0.9789 | **0.8878** | 0.9292 | 0.9301 | 186 | 4 | 43 | 101 |
| **densenet121** | 0.8503 | 0.7991 | **0.9842** | 0.8821 | 0.9228 | 0.9272 | 187 | 3 | 47 | 97 |
| **custom_cnn** | 0.7964 | 0.7421 | **0.9842** | 0.8462 | **0.9470** | **0.9614** | 187 | 3 | 65 | 79 |
| **svm_rbf** | 0.7425 | 0.6955 | 0.9737 | 0.8114 | 0.8414 | 0.8520 | 185 | 5 | 81 | 63 |
| **lightgbm** | 0.6707 | 0.6389 | 0.9684 | 0.7699 | 0.8039 | 0.8399 | 184 | 6 | 104 | 40 |

- **Most balanced test result (`resnet50`):** `Accuracy = 0.8593`, `Precision = 0.8122`, `F1 = 0.8878`, `FN = 4`, `FP = 43`.
- **Highest recall and ranking (`densenet121` and `custom_cnn`):** Both reach `Recall = 0.9842` (`FN = 3`), while `custom_cnn` achieves the highest `ROC-AUC` (`0.9470`) and `PR-AUC` (`0.9614`) at the cost of `FP = 65` at threshold `0.5`.

## Tech Stack

- **Language:** Python 3.9+
- **Deep Learning:** `torch`, `torchvision`
- **Classical ML & Features:** `scikit-learn`, `lightgbm`, `scikit-image`, `opencv-python`
- **Data & Testing:** `pandas`, `numpy`, `PyYAML`, `pytest`

## Setup and Usage

```bash
git clone <your-repo-url>
cd breast-histopathology-benchmark
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
```

Place raw **BreakHis 400X** images under `data/raw/` (or update `paths.raw_dir` in `configs/config.yaml`), then run:

```bash
python scripts/eda.py --config configs/config.yaml
python scripts/train.py --config configs/config.yaml
pytest
```

## Future Work (v2 Ideas)

- Optimize decision thresholds on `val` and compare `FP`/`FN` trade-offs against the fixed `0.5` baseline.
- Expand hyperparameter tuning and compare `train`–`val` learning curves across saved runs.
- Evaluate additional BreakHis magnifications (`40X`, `100X`, `200X`) and add error and Grad-CAM analyses.