# Sprint 3 Project — Geospatial Land/Water Classification & Satellite Image Segmentation

A geospatial machine-learning project exploring **Land vs Water classification** from geographic coordinates and **water segmentation** from satellite imagery. The project combines geospatial data preparation, classical machine learning, deep learning experiments, evaluation, visual comparison — and a deployed **FastAPI + Streamlit** application.

**Repository:** https://github.com/saqlainshahx01/Sprint3Project

---

## Project Overview

The project investigates two related approaches to identifying water and land:

1. **Geographic-point classification** — Generate geographic coordinates, label each point as Land or Water using geographic reference data, then train ML/DL models using latitude and longitude.
2. **Satellite-image segmentation** — Train a U-Net-based neural network to identify water pixels in satellite imagery, producing a pixel-level segmentation mask.

These approaches answer different questions:

- **Coordinate classification** predicts whether a geographic location is Land or Water using its coordinates.
- **Image segmentation** predicts which pixels in a satellite image belong to water.

The project runs in **three phases**:

| Phase | What happens | Where |
|---|---|---|
| **Phase A** | Dataset generation, 11 ML/DL models, evaluation | Notebook (Cells 0–57) |
| **Phase B** | Qwen zero-shot test, independent reference check, spatial-leakage fix, tuning, calibration, model export | Notebook (Cells 58–130) |
| **Phase C** | Deployment: FastAPI backend + Streamlit frontend using the exported models | `main.py`, `predict.py`, `app.py` |

---

## Objectives

- Generate and prepare geographic point data for Land/Water classification.
- Assign reference labels to coordinates using geographic land/water information (Natural Earth land polygons).
- Explore and compare classical ML and neural-network approaches on the same task.
- Evaluate predictions on unseen test data and visualize predictions against actual labels.
- Test an LLM (Qwen 2.5-0.5B) as a zero-shot prompt-based classifier for comparison.
- Cross-check labels against an independent geographic reference source.
- Address spatial leakage with grid-based group splitting; tune and calibrate the final model.
- Train and evaluate a U-Net-based model on satellite imagery (6-band + RGB variants).
- Deploy the trained models behind a FastAPI API with a Streamlit UI.
- Understand the strengths and limitations of coordinate-based classification versus image-based segmentation.

---

## Part 1 — Geographic Land/Water Classification

### Data

The geographic classification experiments use randomly generated geographic points (~**500,000** for the large-scale experiment), each represented by:

- `latitude` (−90 … 90)
- `longitude` (−180 … 180)
- `label` — assigned by checking each point against **Natural Earth 110m land polygons** (127 polygons) using point-in-polygon tests (`contains` for small batches, `gpd.sjoin` with `predicate="within"` for the full dataset)

**Actual generated distribution (500,000 points):**

| Class | Points | Share |
|---|---|---|
| Water | 334,521 | 66.90% |
| Land | 165,479 | 33.10% |

The coordinate-based models learn from latitude and longitude and their assigned labels. They do **not** inspect satellite image pixels in this part.

### Dataset Split

The large dataset was split into training, validation, and test subsets using a stratified ~70/15/15 split (`random_state=42`):

| Split | Points | Purpose |
|---|---|---|
| Training | 350,000 | Fit the model |
| Validation | 75,000 | Validate / monitor during training |
| Testing | 75,000 | Evaluate on held-out data |

`StandardScaler` was fitted **only on the training set** (applied to validation/test by `transform` only) to avoid data leakage.

### Workflow

1. Generate random latitude/longitude points.
2. Determine the geographic reference label for each point (Land or Water).
3. Inspect and visualize the generated geographic dataset.
4. Prepare features and target labels (`Water → 0`, `Land → 1`).
5. Split the data into training, validation, and testing subsets (stratified).
6. Train classification models on the training data.
7. Use validation data for monitoring during training (deep learning models).
8. Predict on the test set.
9. Compare predictions with actual test labels.
10. Calculate evaluation metrics and visualize results.

### Classical Machine Learning Experiments

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM, RBF kernel — trained on a 50,000-sample subset for computational feasibility)
- K-Nearest Neighbors (KNN, k=5)
- Naive Bayes (Gaussian)

Model-specific preprocessing (feature scaling) is applied where required by the algorithm (trees use raw coordinates).

### Deep Learning Experiments

Neural-network experiments for the coordinate task (TensorFlow/Keras, 20 epochs, batch 256):

- **ANN / MLP** — Dense 64 → 32 → 1 (sigmoid)
- **1D CNN** — Conv1D(32, kernel=2) → Flatten → Dense
- **RNN / GRU / LSTM** — recurrent architectures on the 2-step reshaped input

For this task, latitude and longitude are numerical features rather than a natural sequence or image, so these architectures are experimental; suitability is judged using held-out results rather than architecture name alone.

### Test-Set Results (as recorded in the notebook outputs, test n = 75,000)

| Model | Accuracy | Precision | Recall | F1 | Training Time |
|---|---|---|---|---|---|
| **Random Forest** | **0.9910** | 0.9876 | 0.9852 | **0.9864** | 26.7 s |
| KNN | 0.9897 | 0.9848 | 0.9839 | 0.9844 | 0.25 s |
| Decision Tree | 0.9881 | 0.9821 | 0.9818 | 0.9819 | 1.9 s |
| LSTM | 0.9362 | 0.9058 | 0.9010 | 0.9034 | 144.7 s |
| ANN | 0.9343 | 0.8892 | 0.9156 | 0.9022 | 73.8 s |
| GRU | 0.9331 | 0.9006 | 0.8969 | 0.8987 | 141.6 s |
| 1D CNN | 0.9317 | 0.8870 | 0.9096 | 0.8982 | 78.3 s |
| RNN | 0.9243 | 0.8829 | 0.8893 | 0.8861 | 84.7 s |
| SVM | 0.8417 | 0.8469 | 0.6367 | 0.7269 | 34.7 s |
| Naive Bayes | 0.6690 | 0.0000 | 0.0000 | 0.0000 | 0.04 s |
| Logistic Regression | 0.6690 | 0.0000 | 0.0000 | 0.0000 | 0.16 s |

**Key findings:**

- Tree-based models (Random Forest, Decision Tree, KNN) outperform all deep-learning models on this task — threshold-based splits naturally capture geographic land shapes.
- Logistic Regression and Naive Bayes predicted **only Water** for all test points (F1 = 0): a linear/Gaussian boundary cannot separate global land/water shapes. Their 0.669 accuracy equals the majority-class baseline — a demonstration of why accuracy alone is misleading on imbalanced data.
- Full-dataset prediction timings (500K points, notebook records): Decision Tree 0.06 s, Random Forest 1.83 s, SVM 376.7 s (slowest by far).

### Decision Tree Prediction vs Actual Visualization

For the Decision Tree visualization, the notebook uses:

```python
pred_dt = decision_tree.predict(X_test)

# Predicted labels on test coordinates
plt.scatter(X_test["longitude"], X_test["latitude"], c=pred_dt)

# Actual reference labels on the same test coordinates
plt.scatter(X_test["longitude"], X_test["latitude"], c=y_test)
```

Both plots use the same test coordinates — `X_test["longitude"]`, `X_test["latitude"]` — so the prediction and actual plots represent the same 75,000 test locations, with colors differing according to predicted vs reference labels, making visual comparison possible. (Color map, marker size, titles, and saved filenames in the notebook may differ from this simplified example.)

---

## Part 2 — Verification, Robustness & Improvement Experiments

### Qwen 2.5-0.5B-Instruct — Zero-Shot LLM Experiment

The pretrained LLM was tested as a **prompt-based classifier** (no training/fine-tuning) on 100 test coordinates:

- Result: the model answered **"Land" for all 100 points** → accuracy **0.27**, F1 0.43 (100 points took ~100 s of generation).
- An improved prompt + regex answer parser still produced inconsistent/unparseable answers.
- **Conclusion:** a pretrained language model without geographic fine-tuning is not a reliable geographic classifier — a useful negative baseline.

### Independent Geographic Reference Check

Labels were cross-checked against a second, independent source (`global-land-mask`):

- **98/100 agreement (98%)**; the 2 mismatches are coastal/offshore points where Natural Earth's 110 m resolution differs from the reference.
- All 11 models were re-evaluated against this reference on the same 100 coordinates. Ranking stayed consistent: Decision Tree 0.98, Random Forest 0.97, KNN 0.97 … ANN 0.87.
- A preprocessing bug was caught here (KNN evaluated on raw instead of scaled input → 0.43; after fixing → 0.97).
- Error-direction analysis: tree models err almost only on coastline points; neural networks err in both directions.

### Spatial Leakage Fix (Grid-Based Group Split)

Random splits place geographically nearby points in both train and test, letting the model "memorize neighbors" and inflating accuracy. To address this:

- Earth was divided into **10° × 10° grid cells**; each point was assigned a group ID.
- `GroupShuffleSplit` split **whole cells** (518 train cells / 130 test cells; no cell appears in both).

| Evaluation | Decision Tree Accuracy |
|---|---|
| Random split | 0.9881 |
| **Spatially separated split** | **0.9388** |

The ~5% drop is the measured effect of spatial leakage — **0.9388 is the more realistic generalization figure** for unseen regions.

### Hyperparameter Tuning

`GridSearchCV` over the spatial Decision Tree: `max_depth [10, 20, 30, None] × min_samples_split [2, 10, 20] × min_samples_leaf [1, 5, 10]` = 36 combinations × 3-fold CV = 108 fits, scored with `f1_macro`.

### Probability Calibration

Sigmoid calibration (`CalibratedClassifierCV`, calibration data held out from base training) made the model's probabilities trustworthy **without changing class predictions**:

| Metric | Uncalibrated | Calibrated |
|---|---|---|
| Brier Score | 0.0735 | **0.0667** |
| Log Loss | 2.6499 | **0.2537** |

### Independent 1,000-Point Test

The exported Decision Tree was evaluated on 1,000 fresh random coordinates whose truth came from the reference library (not the generated dataset): **accuracy 0.977** (23/1000 errors), confusion `[[673, 18], [5, 304]]`.

### Model Export

The final model is exported for deployment:

- `models/best_model.joblib` — the Decision Tree (joblib serialization)
- `models/model_metadata.json` — project/model metadata

```json
{
    "project": "Land vs Water Classification",
    "selected_model": "Decision Tree",
    "input_features": ["latitude", "longitude"],
    "labels": {"0": "Water", "1": "Land"},
    "original_test_accuracy": 0.9881,
    "geographic_reference_accuracy": 0.98,
    "geographic_reference_f1": 0.9643
}
```

> Note: the metadata metrics are the values recorded at export time from the earlier evaluations; they have not been recalculated by the deployment code.

---

## Part 3 — Satellite Image Water Segmentation (U-Net)

### Data

Sentinel-2 Earth Surface Water Dataset (`giswqs/s2-water-dataset`, CC-BY-4.0; source: Luo et al. 2021, *An applicable and automatic method for earth surface water mapping based on multispectral images*).

- 64 training scenes + 31 validation scenes (GeoTIFF, uint16)
- Six spectral bands per scene:

| Band | Name | Wavelength | Resolution |
|---|---|---|---|
| B2 | Blue | 490 nm | 10 m |
| B3 | Green | 560 nm | 10 m |
| B4 | Red | 665 nm | 10 m |
| B8 | NIR | 842 nm | 10 m |
| B11 | SWIR1 | 1610 nm | 20 m |
| B12 | SWIR2 | 2190 nm | 20 m |

- Binary masks (0 = non-water, 1 = water)

### Preprocessing

- Scenes cut into **256 × 256 patches** (image and mask cropped at identical positions): **771 training patches / 304 validation patches**
- Images: `float32`, divided by 10,000 (Sentinel-2 reflectance scaling)
- Masks kept as integer class IDs (required by `CrossEntropyLoss`)
- NaN checks passed for both splits

### Architecture

`segmentation_models_pytorch` U-Net with a **pretrained ResNet-18 encoder** (transfer learning), `in_channels=6`, `classes=2`, raw-logit output; trained with `CrossEntropyLoss`, Adam (lr = 0.0001), 10 epochs, batch 8 (97 train / 38 val batches, Tesla T4 GPU).

- **Encoder** extracts visual features; **decoder** reconstructs the full-resolution mask; **skip connections** preserve fine details (river edges, coastlines).

### Segmentation Results (validation set)

| Metric | Pretrained baseline (before training) | After 10 epochs |
|---|---|---|
| Pixel Accuracy | 76.87% | **98.83%** |
| Water IoU | 4.26% | **94.72%** |
| Water Dice | 8.17% | **97.29%** |

The high baseline accuracy with near-zero Water IoU shows why accuracy alone is insufficient for imbalanced segmentation tasks — IoU/Dice are the meaningful metrics here.

### Saved Segmentation Models

- `models/segmentation/water_unet_6band.pth` — six-band U-Net (deployment inference)
- `models/segmentation/water_unet_rgb_improved.pth` — improved **3-channel RGB** U-Net for ordinary JPG/PNG images (trained on RGB satellite patches; results on regular photographs may be unreliable)

---

## Part 4 — Deployment: FastAPI Backend + Streamlit Frontend

The exported models power a two-process application:

```
Browser (Streamlit app.py, port 8501)
        │  POST requests
        ▼
FastAPI backend (main.py, port 8000, uvicorn)
        │
        ├── predict.py ── models/best_model.joblib        (Decision Tree coordinates)
        ├── main.py    ── models/segmentation/water_unet_6band.pth
        └── main.py    ── models/segmentation/water_unet_rgb_improved.pth
```

### API Endpoints (POST)

| Endpoint | Purpose | Expected input |
|---|---|---|
| `/predict/coordinates` | Predict Land or Water from coordinates | `{"latitude": float, "longitude": float}` (validated by Pydantic) |
| `/predict/segmentation` | Six-band U-Net segmentation | Six-band Sentinel-2 GeoTIFF (B2, B3, B4, B8, B11, B12 order) |
| `/predict/segmentation/rgb` | RGB U-Net segmentation | JPG / JPEG / PNG image |

Home endpoint (`GET /`) lists available tasks; interactive docs at `/docs`.

### How inference works

- **Coordinates:** input validated (lat −90…90, lon −180…180) → Decision Tree → `"Water"` / `"Land"`.
- **Six-band:** GeoTIFF read from memory with `rasterio` → exactly-6-bands check → `/10000` normalization → **zero-padded 256×256 patch inference** over arbitrary image sizes (only unpadded regions copied back) → `argmax` per pixel → white = water / black = non-water PNG returned via `StreamingResponse`.
- **RGB:** PIL open → RGB → `/255.0` scaling → same padded-patch loop (HWC → CHW) → mask PNG.

### Streamlit Frontend

- **Part 1:** enter coordinates manually or **click a location on an interactive Folium map**; result shown as Water/Land.
- **Part 2:** upload image → predicted mask displayed with **Water % / Land % statistics** (computed from the predicted mask — these are not ground-truth accuracies) and a mask download button.
- Robust error handling: backend connection failure, timeouts, empty/invalid files, wrong band count.

### Testing Performed (functional checks in the local app)

- Coordinate prediction returned **Land** for Lahore (`31.5204, 74.3587`).
- Coordinate prediction returned **Water** for a test coordinate in the Arabian Sea (`20, 65`) and the central Pacific (`0, -140`).
- RGB U-Net frontend test completed successfully.
- Six-band U-Net test completed successfully using a TIFF verified to contain six bands (760 × 711 pixels).

These are basic functional tests, not a guarantee that every prediction is geographically or visually correct.

---

## Technologies

- **Python** (3.12 for the app; notebook run in Colab/Kaggle)
- NumPy, Pandas, Matplotlib, Seaborn
- Scikit-learn (models, splits, GridSearchCV, calibration)
- GeoPandas / Shapely / Pyogrio / global-land-mask (geospatial labeling & reference)
- TensorFlow/Keras (coordinate DL experiments)
- PyTorch + segmentation-models-pytorch (U-Net)
- Rasterio (GeoTIFF), Hugging Face Hub (dataset)
- Transformers (Qwen zero-shot experiment)
- FastAPI + Uvicorn (backend), Streamlit + Folium/streamlit-folium (frontend)
- Joblib (model export), Plotly Express (geo error plots)

Check the notebook imports for the exact versions used in each environment.

---

## Project Structure

```text
Sprint3Project/
├── app.py                          # Streamlit frontend (coordinate UI + segmentation UI)
├── main.py                         # FastAPI backend (3 prediction endpoints)
├── predict.py                      # Decision Tree loading + predict_land_water()
├── test_model.py                   # Quick joblib model check
├── test_predict.py                 # Quick predict_land_water() check
├── models/
│   ├── best_model.joblib           # Exported Decision Tree (coordinate model)
│   ├── model_metadata.json         # Model metadata (features, labels, recorded metrics)
│   └── segmentation/
│       ├── water_unet_6band.pth    # Six-band U-Net checkpoint
│       └── water_unet_rgb_improved.pth  # RGB U-Net checkpoint
├── test_images/
│   └── S2A_L2A_20190318_N0211_R061_6Bands_S2.tif   # 6-band Sentinel-2 test image
├── README .md                      # This documentation
└── .venv312/                       # Local virtual environment (not required to run)
```

The notebook itself (training/evaluation for all phases) lives outside this repository and can be shared separately.

---

## Results Summary

| Experiment | Result |
|---|---|
| Best coordinate model (test set, 75K) | Random Forest — acc 0.9910, F1 0.9864 |
| Deployed coordinate model | Decision Tree — acc 0.9881 (random split) |
| Spatially separated evaluation | acc 0.9388 (realistic generalization) |
| Independent 1,000-point test | acc 0.977 |
| Reference agreement | 98% (2 coastal mismatches) |
| Qwen zero-shot | acc 0.27 (all "Land" — negative baseline) |
| Calibration | Brier 0.0735 → 0.0667; Log Loss 2.65 → 0.25 |
| U-Net (after 10 epochs) | Pixel acc 98.83%, Water IoU 94.72%, Dice 97.29% |

---

## Important Interpretation

**Coordinate-based classification is not equivalent to image-based water detection.** A model trained only on latitude and longitude may learn geographic patterns and can perform poorly in regions or coordinate distributions not represented well in its training data. It cannot detect local water changes from image appearance alone.

Satellite segmentation, on the other hand, uses visual information from the imagery and predicts water at the pixel level, but it is affected by image quality, labeling quality, resolution, and data distribution.

---

## Limitations

- Random geographic sampling may not represent all regions equally.
- Geographic labels depend on the accuracy and resolution of the reference data (Natural Earth 110 m is coarse — coastal mismatches were observed against the reference).
- Coordinate-only models may learn location patterns and may not generalize to new geographic regions or changed water bodies.
- Spatially nearby points are correlated; the random train/test split overestimates generalization. The notebook's spatially separated (grid-based) evaluation gives the stronger figure: **0.9388**.
- The SVM was trained on a 50,000-sample subset, and deep-learning models treat lat/lon as an artificial sequence/image — architectural choices to interpret with care.
- Segmentation performance depends on mask quality, image resolution, preprocessing, and class balance; validation patch count is modest and patches derive from the same scenes.
- The Qwen experiment shows prompt-based LLM classification is not a substitute for a trained geographic model.
- The exported metadata metrics are recorded values from export time, not recalculated by the app.
- The RGB segmentation model accepts ordinary images but was trained on satellite patches — results on phone photographs may be inaccurate.
- This project is an educational/research experiment and should not be treated as a reliable operational mapping system without additional validation.

---

## How to Run

### A. Notebook (training & evaluation)

1. Open the notebook in Jupyter, Colab, or Kaggle.
2. Configure dataset/input paths required by the cells (Kaggle input paths may need updating).
3. Run the cells in order — dataset generation → models → verification experiments → segmentation.
4. Confirm that expected data files (CSVs, exported models) are available before training/evaluation cells.

### B. Application (FastAPI + Streamlit)

Requirements: Python 3.12 environment (`.venv312`), FastAPI, Uvicorn, Streamlit, Requests, NumPy, Pillow, Rasterio, PyTorch, segmentation-models-pytorch, Folium + streamlit-folium.

```bash
cd ~/ml_projects/Land-Water-Classification
source .venv312/bin/activate

# Terminal 1 — backend
uvicorn main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2 — frontend
streamlit run app.py
```

- API base URL: `http://127.0.0.1:8000` (docs at `/docs`)
- Streamlit UI: `http://localhost:8501`

---

## Repository

GitHub: https://github.com/saqlainshahx01/Sprint3Project

## Author

**Saqlain Shah** — geospatial classification, machine learning, deep learning, and satellite-image segmentation experiments.
