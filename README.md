# Self-Adaptive Traffic Signal Control using Machine Learning, Drift Detection, and SUMO

This project builds an end-to-end adaptive traffic control system that:
- Learns traffic patterns from a real-world dataset
- Detects concept drift in streaming traffic data
- Retrains models when drift occurs
- Controls traffic-light timings in SUMO using both rule-based and ML-based logic

## Project Structure

- `data/` : preprocessing package
- `models/` : model training, evaluation, reports, figures, artifacts
- `utils/` : visualization utilities
- `simulation/` : online learning and adaptive control logic
- `sumo/` : SUMO network, routes, config, and generation script
- `notebooks/` : analysis notebook starter
- `main.py` : full orchestration entrypoint
- `train.py` : model training and report generation
- `drift_detection.py` : concept drift detectors
- `sumo_integration.py` : TraCI integration and simulation runner
- `config.py` : global configuration
- `requirements.txt` : Python dependencies

## Dataset

Expected dataset path:

`dataset/Metro_Interstate_Traffic_Volume.csv`

Preprocessing pipeline includes:
- Missing value handling with `SimpleImputer`
- Time feature extraction: hour, day, month, weekday, weekend flag
- Categorical encoding with `OneHotEncoder`
- Feature normalization with `StandardScaler`
- Derived target class `traffic_level` (Low, Medium, High)

## Models Implemented

Classification:
- Logistic Regression
- SVM (Linear)
- SVM (RBF)
- Decision Tree
- Random Forest

Regression:
- Linear Regression

Evaluation:
- Cross-validation
- Confusion matrices (saved to `models/figures/`)
- Precision and Recall

Tuning:
- Grid Search
- Randomized Search

Dimensionality Reduction:
- PCA variance analysis
- Model comparison before/after PCA

Clustering:
- K-Means
- DBSCAN

## Concept Drift Detection

Hybrid drift detection is implemented using:
- Mean shift magnitude
- Variance ratio shift
- K-Means centroid shift

Online learning loop:
- Stream data in batches
- Detect drift for each batch
- Retrain model when drift is detected

## SUMO Integration

Included static files:
- `sumo/intersection.net.xml`
- `sumo/intersection.rou.xml`
- `sumo/intersection.sumocfg`
- `sumo/rich_intersection.sumocfg` (for denser generated scenario)

Python integration in `sumo_integration.py` uses TraCI to:
- Start SUMO
- Read vehicle count, waiting time, queue length
- Adapt phase duration with `traci.trafficlight.setPhaseDuration`

Control strategies:
- Baseline (no adaptation)
- Rule-based (traffic volume threshold)
- ML-based (predict traffic level and set duration)

## SUMO Installation (Windows)

1. Download SUMO from official site and install.
2. Set environment variable:
   - `SUMO_HOME=C:\\Program Files (x86)\\Eclipse\\Sumo`
3. Add `%SUMO_HOME%\\bin` to `PATH`.
4. Verify:
   - `sumo --version`

Optional generation with `netgenerate` and `randomTrips.py`:

```powershell
cd sumo
./generate_sumo_assets.ps1 -OutputDir .
```

Generate richer scenario assets (3x3 grid, denser demand, turning opportunities):

```powershell
cd sumo
./generate_rich_sumo_assets.ps1 -OutputDir .
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional (performance tuning):

```powershell
# Safe default is ML_N_JOBS=1 (configured in code)
# Increase only if your machine handles sklearn multiprocessing reliably
$env:ML_N_JOBS = "2"
```

## Run

Train/evaluate only:

```powershell
python train.py
```

Full pipeline (ML + drift + SUMO integration):

```powershell
python main.py
```

Run full pipeline with richer generated SUMO config:

```powershell
$env:SUMO_CFG = "sumo/rich_intersection.sumocfg"
python main.py
```

## Tests

Run the unit test suite:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

## Outputs

Generated during run:
- `models/artifacts/*.joblib` model files
- `models/reports/metrics_report.txt`
- `models/figures/model_comparison.png`
- `models/figures/pca_variance.png`
- `models/figures/confusion_matrix_*.png`
- `models/figures/drift_timeline.png`
- `models/figures/signal_control_improvement.png`

## Notes

- If SUMO is not configured, `main.py` still completes ML and drift sections and prints a clear SUMO setup error.
- For interactive visualization, set `gui=True` in `SumoTrafficController` creation in `main.py`.
