# 🩺 BUSI Breast Ultrasound Classification System

A deep learning pipeline for **multi-class breast ultrasound image classification** using the BUSI dataset.

## Objective
Classify ultrasound scans into:
- **N** — Normal
- **B** — Benign
- **M** — Malignant

---

## Pipeline Summary
1. Data ingestion and metadata extraction
2. Patient-isolated train/test split (80/20)
3. Training-only image augmentation
4. Deep feature extraction with frozen MobileNetV2
5. Class balancing with SMOTE
6. Classifier training with custom focal loss
7. Evaluation with accuracy, classification report, confusion matrix, ROC, and per-class metrics
8. Artifact export and standalone inference helper

---

## Dataset
**Source:** BUSI Dataset (W. Al-Dhabyani et al., 2020)  
https://scholar.cu.edu.eg/?q=afahmy/pages/dataset

Expected folder layout:

```text
Dataset_BUSI_with_GT/
  benign/
    benign (1).png
    benign (1)_mask.png
    ...
  malignant/
    malignant (1).png
    ...
  normal/
    normal (1).png
    ...
```

> The pipeline ignores mask files (`*_mask.png`) and uses only ultrasound images.

---

## Tech Stack
- Python
- TensorFlow / Keras
- scikit-learn
- imbalanced-learn (SMOTE)
- NumPy, Pandas
- Matplotlib, Seaborn
- Pillow, tqdm

Install dependencies:

```bash
pip install tensorflow scikit-learn imbalanced-learn matplotlib seaborn pillow numpy pandas tqdm
```

---

## Notebook Workflow
Use the notebook in this order:
1. Environment setup
2. Imports and configuration
3. Metadata parsing and class distribution check
4. Patient-level split and leakage validation
5. Image loading and preprocessing
6. Augmentation
7. MobileNetV2 feature extraction
8. SMOTE balancing
9. Focal-loss classifier head definition
10. Training with callbacks (EarlyStopping, LR scheduling, checkpointing)
11. Evaluation on held-out test set
12. Export artifacts
13. Run single-image inference helper

---

## Output Artifacts
The workflow generates:
- `optimized_model_head.keras`
- `final_classifier_weights.keras`
- `encoder_mapping.npy`
- `extracted_test_features.npy`
- `true_test_labels.npy`

Generated figures include:
- `category_breakdown.png`
- `augmented_previews.png`
- `smote_effect.png`
- `performance_curves.png`
- `conf_matrices.png`
- `bar_metrics.png`
- `roc_analysis.png`
- `qualitative_samples.png`

---

## Notes
- The train/test split is **patient-isolated** to prevent leakage.
- MobileNetV2 is used as a **frozen feature extractor**.
- Focal loss is used to emphasize hard-to-classify samples.
- SMOTE is applied on extracted feature vectors (not raw images).

---

## Citation
If you use this project, cite the BUSI dataset paper by W. Al-Dhabyani et al. (2020) and reference the dataset page above.
