# AI-Assisted Smart Microgrid Controller

An IoT microgrid prototype that uses an **XGBoost classifier** to choose between solar and battery operating modes using live electrical measurements and time-of-day information. An ESP32-based edge device can send telemetry to a **FastAPI** backend, which runs inference, records each prediction, and makes the result available to the device. A **Streamlit** dashboard displays the latest readings and voltage trends.

> **Implementation note:** The repository contains the Python backend, model, datasets, dashboard, and evaluation scripts. It does not currently include the ESP32 firmware or wiring diagrams. The API returns `SOLAR_MODE` or `BATTERY_MODE`; the microcontroller firmware is responsible for applying that action to the relay and implementing hardware-level safety interlocks.

## Overview

The controller uses sensor readings to estimate which source should supply the load:

- `SOLAR_MODE` — use the solar source (class `0`).
- `BATTERY_MODE` — use the battery source (class `1`).

The model receives solar voltage, battery voltage, load current, and a cyclical representation of the time of day. The time features help represent the fact that time is periodic: the end of one day is close to the beginning of the next.

## Architecture

```mermaid
graph LR
    S["INA219 sensor readings + RTC"] --> E["ESP32 edge device<br/>(firmware not included)"]
    E -->|"POST /predict"| API["FastAPI backend"]
    API --> ML["XGBoost classifier"]
    ML --> API
    API -->|"SOLAR_MODE / BATTERY_MODE"| E
    API --> LOG["live_microgrid_log.csv"]
    LOG --> UI["Streamlit dashboard"]
```

### Inference flow

1. The edge device collects solar voltage, battery voltage, load current, and the current hour and minute.
2. It sends those values to the FastAPI `/predict` endpoint.
3. The backend converts the time into `hour_sin` and `hour_cos`, then passes the five model features to the trained XGBoost classifier.
4. The classifier output is mapped to `SOLAR_MODE` or `BATTERY_MODE`.
5. The backend appends the sensor readings and prediction to `live_microgrid_log.csv` and returns the result as JSON.
6. The Streamlit dashboard reads the log and displays the latest measurements, selected mode, and voltage history.

## Features

- **Binary source selection:** XGBoost predicts solar or battery mode.
- **Time-aware inference:** Hour and minute are encoded using sine and cosine features.
- **REST API:** FastAPI exposes a `/predict` endpoint and interactive API documentation.
- **Telemetry logging:** Each successful inference is appended to `live_microgrid_log.csv`.
- **Live dashboard:** Streamlit displays solar voltage, battery voltage, load current, the predicted mode, and voltage trends. It checks the log periodically for updates.
- **Noise and switching experiments:** Scripts compare the model's predictions with simple threshold-based rules under simulated battery-voltage noise.

## Technology Stack

| Component | Technology |
|---|---|
| Edge device integration | ESP32 (firmware is not included in this repository) |
| Voltage/current sensing | INA219 sensor modules |
| Machine learning | Python, XGBoost, scikit-learn |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Data processing | NumPy, Pandas |
| Dashboard | Streamlit |
| Plots and evaluation visuals | Matplotlib |

## Repository Structure

```text
ECS/
├── main.py                            # FastAPI inference server
├── model.py                           # Train and save the XGBoost model
├── front.py                           # Streamlit telemetry dashboard
├── microgrid_xgboost_model.json       # Saved XGBoost model
├── microgrid_training_data.csv        # Full microgrid dataset
├── microgrid_training_data_obscured.csv # Model-ready dataset used by model.py
├── testing.py                         # Switching-rate comparison under noise
├── test_resilience.py                 # Prediction stability test under noise
├── generate_graph.py                  # Generate switching comparison plot
├── generate_noise_graph.py            # Generate noise stability plot
├── switching_comparison.png           # Switching comparison result
└── noise_stability_comparison.png     # Noise stability result
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/gauravtiwari0259/ECS.git
cd ECS
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

The repository does not currently include a `requirements.txt`, so install the packages directly:

```bash
pip install fastapi "uvicorn[standard]" xgboost pandas numpy scikit-learn streamlit matplotlib
```

## Running the Project

### Option A: Use the included trained model

The repository includes `microgrid_xgboost_model.json`. Start the API from the repository root:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

The backend loads the model when the application starts. The API will be available at:

- API root: `http://127.0.0.1:8000/`
- Interactive Swagger documentation: `http://127.0.0.1:8000/docs`

### Option B: Train the model again

To retrain the classifier using the included model-ready dataset:

```bash
python model.py
```

The training script:

- Loads `microgrid_training_data_obscured.csv`.
- Uses `hour_sin`, `hour_cos`, `solar_v`, `batt_v`, and `load_i` as input features.
- Uses an 80/20 train-test split.
- Trains an XGBoost classifier with 100 estimators, a maximum depth of 5, and a learning rate of 0.1.
- Prints accuracy and a classification report.
- Saves the trained model to `microgrid_xgboost_model.json`.

Retraining overwrites the existing model file.

### 3. Start the dashboard

In a second terminal, from the same repository directory and with the virtual environment activated, run:

```bash
streamlit run front.py
```

Open the local URL printed by Streamlit. Start the API before the dashboard and ensure both processes can access the same `live_microgrid_log.csv` file. The dashboard waits for telemetry logs and refreshes its view periodically.

## API Reference

### `POST /predict`

Accepts a JSON payload containing the latest sensor readings and time from the edge device.

**Request body**

| Field | Type | Description | Unit / range |
|---|---|---|---|
| `solar_v` | float | Solar-panel voltage reading | Volts (V) |
| `batt_v` | float | Battery voltage reading | Volts (V) |
| `load_i` | float | Load current reading | Amperes (A) |
| `hour` | integer | Hour from the RTC | `0`–`23` |
| `minute` | integer | Minute from the RTC | `0`–`59` |

**Example request**

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "solar_v": 2.15,
    "batt_v": 12.35,
    "load_i": 0.32,
    "hour": 12,
    "minute": 30
  }'
```

**Example response**

```json
{
  "status": "success",
  "prediction_class": 0,
  "relay_action": "SOLAR_MODE"
}
```

The example response is illustrative; the predicted class depends on the input readings and the loaded model. A prediction class of `0` maps to `SOLAR_MODE`, while `1` maps to `BATTERY_MODE`.

### Model input features

The API derives the following model inputs:

| Feature | Source |
|---|---|
| `hour_sin` | `sin(2π × time_of_day / 24)` |
| `hour_cos` | `cos(2π × time_of_day / 24)` |
| `solar_v` | Request payload |
| `batt_v` | Request payload |
| `load_i` | Request payload |

Here, `time_of_day` is calculated from the supplied hour and minute. The model uses the same five features during training and inference.

## Datasets

Two CSV datasets are included:

- **`microgrid_training_data.csv`** — the fuller dataset, containing fields such as timestamp, hour of day, solar measurements, battery measurements, load current, cloud cover, and the target action.
- **`microgrid_training_data_obscured.csv`** — the model-ready dataset used by `model.py`. It contains the five model features and the `target_action` label.

The current training script selects the target column from `target`, `label`, or the final CSV column, and excludes rows labelled `2` before fitting the two-class classifier.

## Evaluation and Visualizations

The repository includes offline experiments that add Gaussian noise to battery-voltage measurements and compare model predictions with simple threshold-based controllers.

Run the switching-rate comparison:

```bash
python testing.py
```

Run the prediction-flip resilience test:

```bash
python test_resilience.py
```

Generate the comparison plots:

```bash
python generate_graph.py
python generate_noise_graph.py
```

The scripts use synthetic perturbations of the supplied dataset. These experiments are useful for exploring prediction stability, but they are not a substitute for validation with real sensor traces or hardware-in-the-loop testing.

### Switching comparison

![Switching comparison between the threshold-based controller and XGBoost](switching_comparison.png)

### Noise stability comparison

![Noise stability comparison under simulated battery-voltage noise](noise_stability_comparison.png)

## Current Scope and Limitations

- The repository provides the model inference backend and dashboard; ESP32 firmware and wiring documentation are not included.
- The API returns a recommended operating mode. Physical relay actuation must be implemented and verified on the edge device.
- The model is trained on the included dataset. Its reported test metrics do not by themselves establish performance across different panels, batteries, loads, or environmental conditions.
- The noise tests use simulated perturbations. Real-world sensor noise, switching transients, communication failures, and hardware behaviour require separate testing.
- This is a prototype and should not be used as the sole controller for a live power system. Add independent electrical protections, safe default states, relay interlocks, and appropriate supervision before any hardware deployment.

## License

No license is currently specified in this repository. Contact the repository owner before reusing or distributing the code.
