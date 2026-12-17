# 🌍 EarthLens
### Satellite-Based Land Change Detection Using Deep Learning

**EarthLens** is an experimental remote-sensing project that analyzes multi-temporal satellite imagery to identify land-surface changes using spectral feature engineering and deep learning.

The project currently uses the **Onera Satellite Change Detection (OSCD) dataset**, Sentinel-2 spectral bands, NDVI/NDWI/NDBI indices, and a Siamese U-Net architecture.

> **Status:** Research and development in progress. Current model performance is preliminary and requires further optimization.

---

## 🎯 1. Problem Statement

Land surfaces continuously change due to urban expansion, construction, vegetation loss, deforestation, and environmental activities.

Manually monitoring these changes over large geographical regions is time-consuming.

EarthLens aims to automate the process by comparing satellite images captured at different dates and identifying pixels that may represent land-surface changes.

The long-term vision is to investigate building-level change analysis and compare detected changes with relevant land-use, zoning, and authorization records.

## 🚀 2. Project Objectives

- Process multi-temporal Sentinel-2 satellite imagery.
- Prepare and validate satellite images and ground-truth masks.
- Extract spectral indices such as NDVI, NDWI, and NDBI.
- Assess cloud, shadow, and invalid-band observations.
- Engineer temporal spectral features.
- Develop a Siamese U-Net for binary change detection.
- Analyze false positives and false negatives.
- Explore building-level change detection and land-use monitoring.

## 🛰️ 3. Dataset

**Dataset:** Onera Satellite Change Detection (OSCD)

The project uses satellite observations from two different dates.

### Sentinel-2 spectral bands

`B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`

### Temporal observations

- `imgs_1_rect` — Earlier observation.
- `imgs_2_rect` — Later observation.

### Ground-truth labels

The original OSCD mask uses:

| Original value | Meaning |
|---|---|
| 1 | Unchanged |
| 2 | Changed |

These are converted into a binary mask:

| Binary value | Meaning |
|---|---|
| 0 | Unchanged |
| 1 | Changed |

The dataset is not distributed with this repository. Users must obtain OSCD separately.

## 🧪 4. Data Preprocessing and Quality Assessment

Work completed:

- Inspected dataset structure and image metadata.
- Loaded and validated spectral bands.
- Checked image dimensions and data types.
- Converted original masks into binary change masks.
- Prepared multi-temporal image arrays.
- Audited source-band validity.
- Investigated cloud and shadow observations.
- Inspected extreme spectral values.
- Generated index validity masks.

The objective is to reduce errors caused by poor-quality observations and invalid spectral measurements.

## 🌱 5. Spectral Feature Engineering

Three spectral indices have been implemented.

| Index | Formula | Purpose |
|---|---|---|
| NDVI | (B08 - B04) / (B08 + B04) | Vegetation analysis |
| NDWI | (B03 - B08) / (B03 + B08) | Water-related analysis |
| NDBI | (B11 - B08) / (B11 + B08) | Built-up area analysis |

Additional implementation details:

- Safe normalized-difference calculations.
- Invalid denominator handling.
- NaN-based invalid-value representation.
- Per-date index arrays.
- Validity masks for each spectral index.
- Temporal comparison of spectral features.

## 🧠 6. Siamese U-Net Architecture

EarthLens currently implements a Siamese U-Net using PyTorch.

### Model design

- 19 input channels per date.
- Shared-weight Siamese encoder.
- Base channel width of 16.
- Multi-level encoder feature extraction.
- Absolute feature differences between dates.
- U-Net decoder with skip connections.
- Single-channel binary change prediction.

### Architecture overview

```text
 Earlier Satellite Image        Later Satellite Image
       (19 Channels)                  (19 Channels)
             |                              |
             v                              v
       Shared Encoder                Shared Encoder
             |                              |
             +-------------+----------------+
                           |
                           v
                  Absolute Feature
                     Differences
                           |
                           v
                     U-Net Decoder
                           |
                           v
                   Change Logits
                           |
                           v
                  Probability Map
                           |
                           v
                   Binary Change Mask
```

The shared encoder extracts features from both dates using the same weights. Absolute feature differences are used to identify temporal changes at multiple feature levels.

## 🏋️ 7. Model Training

Current training configuration:

| Parameter | Value |
|---|---:|
| Framework | PyTorch |
| Epochs | 10 |
| Batch size | 2 |
| Patch size | 128 × 128 |
| Samples per epoch | 500 |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Optimizer | AdamW |
| Loss function | BCE + Dice Loss |
| Random seed | 42 |

The training pipeline uses patch-based sampling and evaluates predictions against the Paris validation image.

## 🔬 8. Experimental Spectral Fusion Baseline

A separate exploratory multi-index fusion approach has also been implemented.

Workflow:

1. Calculate temporal differences for NDVI, NDWI, and NDBI.
2. Calculate the 95th percentile of absolute index differences.
3. Generate candidate masks using index-specific thresholds.
4. Combine predictions using a minimum two-index vote.
5. Apply connected-component filtering.
6. Evaluate predictions against the reference mask.

The cleaned prediction removes connected components smaller than three pixels.

This is an exploratory baseline, not a confirmed real-world change detector.

## 📊 9. Preliminary Model Results

The following results are from the recorded 10-epoch Paris training history.

| Metric | Epoch 1 | Epoch 10 |
|---|---:|---:|
| Training Loss | 1.4928 | 0.8609 |
| Validation Loss | 1.5106 | 1.0834 |
| Precision | 1.40% | 7.25% |
| Recall | 34.72% | 71.18% |
| F1-score | 2.70% | 13.16% |
| IoU | 1.37% | 7.05% |

### Interpretation

Training and validation losses decreased during training, while recall improved.

However, precision, F1-score, and IoU remain low. This indicates that the model currently produces a substantial number of false-positive predictions.

Improving precision and overall change-detection quality is a major next objective.

### Prediction comparison

![EarthLens prediction comparison](results/paris_prediction_comparison.png)

### Prediction error analysis

![EarthLens error analysis](results/paris_error_analysis.png)

### False-positive component analysis

![EarthLens false-positive components](results/paris_fp_components.png)

### Additional experiment outputs

- `results/spectral_error_analysis.csv`
- `results/threshold_results.csv`

## 🔍 10. Error Analysis

Implemented analysis includes:

- False-positive location inspection.
- False-positive cluster analysis.
- False-negative inspection.
- Spectral error analysis.
- Temporal spectral change analysis.
- Threshold experiments.
- Prediction visualization.

A recent Paris inspection reported:

| Metric | Count |
|---|---:|
| True Positives | 185 |
| False Positives | 1,297 |
| False Negatives | 273 |

These counts belong to a separate prediction-inspection run and should not be confused with the final-epoch metrics in the training history.

Error analysis is being used to investigate why unchanged pixels are incorrectly classified and why some real changes are missed.

## 🗂️ 11. Repository Structure

```text
EarthLens/
│
├── datasets/                     # Local OSCD data (excluded)
├── checkpoints/                  # Local model weights (excluded)
│
├── results/
│   ├── paris_prediction_comparison.png
│   ├── paris_error_analysis.png
│   ├── paris_fp_components.png
│   ├── spectral_error_analysis.csv
│   └── threshold_results.csv
│
├── validation_analysis/          # Local experiment artifacts
│
├── preprocess_oscd.py
├── prepare_mask.py
├── prepare_model_inputs.py
├── prepare_multicity_model_inputs.py
├── prepare_training_arrays.py
│
├── extract_spectral_features.py
├── build_spectral_fusion_baseline.py
├── cloud_shadow_assessment.py
│
├── siamese_unet.py
├── earthlens_dataset.py
├── train_earthlens.py
│
├── analyze_error_spectra.py
├── analyze_fp_clusters.py
├── analyze_temporal_spectral_changes.py
├── analyze_thresholds.py
│
├── inspect_dataset.py
├── inspect_metadata.py
├── inspect_quality.py
├── inspect_index_validity.py
├── inspect_false_positive_locations.py
│
├── validate_all_cities.py
├── validate_prepared_oscd.py
├── validate_multicity_model_inputs.py
├── validate_quality_masks.py
│
├── visualize_earthlens_predictions.py
├── visualize_prediction_errors.py
├── visualize_paris.py
│
├── test_earthlens_dataset.py
├── test_siamese_unet.py
├── test_training_step.py
│
├── training_history.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ 12. Installation

### Prerequisites

- Python 3.11
- Conda or Python virtual environment
- Git
- OSCD dataset

### Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/EarthLens.git
cd EarthLens
```

### Create the environment

```bash
conda create -n earthlens python=3.11 -y
conda activate earthlens
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Dataset placement

Download the OSCD dataset separately and place it under:

```text
datasets/OSCD/
```

The preprocessing scripts expect the OSCD image folders and corresponding labels.

### Main processing stages

The following commands represent the major stages of the current workflow:

```bash
python inspect_dataset.py
python preprocess_oscd.py
python prepare_mask.py
python extract_spectral_features.py
python prepare_model_inputs.py
python train_earthlens.py
```

**Note:** The pipeline is still being consolidated. Some scripts are city-specific or depend on intermediate outputs created by earlier scripts. Check their configuration and expected input files before running them.

## 🛠️ 13. Technology Stack

| Technology | Application |
|---|---|
| Python | Core development |
| NumPy | Numerical processing |
| Rasterio | Satellite raster processing |
| PyTorch | Deep learning |
| Matplotlib | Visualization |
| Pandas | Experiment analysis |
| SciPy | Scientific computing |
| Scikit-learn | Machine learning utilities |
| OpenCV | Image processing |

## 🚧 14. Current Limitations

- Current model precision and IoU are low.
- False-positive predictions need substantial improvement.
- Multi-city generalization requires further evaluation.
- Cloud and shadow handling needs additional validation.
- Spectral fusion is still experimental.
- Building-level change detection is not yet established.
- A detected change does not prove that a construction is illegal.

## 🗺️ 15. Future Roadmap

### Phase 1 — Model Optimization
- Investigate false-positive patterns.
- Tune probability thresholds.
- Improve class-imbalance handling.
- Experiment with loss functions.
- Compare alternative model configurations.

### Phase 2 — Multi-City Generalization
- Expand training and validation across OSCD cities.
- Evaluate unseen geographical locations.
- Compare performance across different regions.

### Phase 3 — Building-Level Change Detection
- Refine binary change masks.
- Extract contours and connected components.
- Explore building footprint segmentation.
- Distinguish building changes from vegetation and water changes.

### Phase 4 — Land-Use and Authorization Analysis
- Explore building-footprint datasets.
- Integrate relevant land-use and zoning information.
- Investigate permit and authorization records.
- Support human verification of flagged changes.

### Phase 5 — Interactive Visualization Platform
- Build an interactive map interface.
- Compare satellite observations across dates.
- Display change probability maps and binary masks.
- Visualize detected regions and analysis outputs.

## ⚖️ 16. Responsible Use

EarthLens is an experimental remote-sensing project.

Predictions can be affected by seasonal variations, image quality, cloud cover, image misregistration, sensor differences, and model limitations.

A predicted change must not automatically be classified as unauthorized construction.

Any future authorization assessment must rely on authoritative planning, zoning, and permit records, along with appropriate human verification.

## 👨‍💻 17. Author

**Raj Patel**

B.Tech — Computer Science and Engineering

GitHub: [@Rajpatel2924](https://github.com/Rajpatel2924)

---

**EarthLens — Turning Satellite Observations into Actionable Change Insights.**