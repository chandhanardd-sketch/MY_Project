# AI-Based Early Machine Failure Detection and Remaining Useful Life (RUL) Prediction

## Project Overview

A predictive maintenance pipeline built using Long Short-Term Memory (LSTM) deep learning networks to estimate the Remaining Useful Life (RUL) of turbofan engines in operating cycles and classify machine health states (*Healthy*, *Warning*, *Critical*).

## Dataset

- **Source:** NASA Prognostics Center of Excellence — C-MAPSS Turbofan Engine Degradation Simulation Dataset (`FD001` subset).
- **Disclaimer:** C-MAPSS is a simulated turbofan-engine degradation dataset used for academic demonstration, not live factory sensor telemetry.

## Methodology

1. **Data integrity and filtering:** Checked the training data for missing values and duplicates. Excluded the constant or near-constant features `setting_2`, `setting_3`, `s_1`, `s_5`, `s_10`, `s_16`, `s_18`, and `s_19`.
2. **Piecewise-linear RUL labels:** Capped training RUL at 125 cycles to represent the period before the modeled degradation phase.
3. **Leak-free splitting and scaling:** Split engines by `unit_nr` with `GroupShuffleSplit` (80% training, 20% validation) and fitted `MinMaxScaler` only on the training split.
4. **Sequence modeling:** Created 30-cycle sliding windows for a stacked LSTM: `LSTM(64) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(16) → Dense(1)`.
5. **Early-warning labels:** Mapped predicted RUL to project-defined thresholds: `> 50` cycles is Healthy, `20 < RUL ≤ 50` is Warning, and `≤ 20` is Critical.

## Folder Structure

```text
Machine_Failure_Prediction/
├── dataset/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
├── notebooks/
│   └── Untitled-1.ipynb       # End-to-end EDA, preprocessing, LSTM, and evaluation
├── models/
│   ├── best_lstm_rul.keras
│   ├── feature_list.pkl
│   └── minmax_scaler.pkl
├── app.py
├── requirements.txt
└── README.md
```

## How to Run

Run these commands in PowerShell from the `Machine_Failure_Prediction` folder. Create the virtual environment only the first time:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open `notebooks/Untitled-1.ipynb` in VS Code, select the project `.venv` as the notebook kernel, and run the cells in order from top to bottom. LSTM training may take several minutes.

To launch the dashboard from the project folder:

```powershell
streamlit run app.py
```

Leave the terminal open. Open the **Local URL** printed by Streamlit, usually `http://localhost:8501`. The email prompt on first launch is optional; leave it blank and press Enter.

Choose a test engine in the sidebar to see its predicted RUL, status, and sensor trends.

The dashboard presents a color-coded health assessment with a plain-language explanation and suggested action. It also shows all three status thresholds, lets you choose sensor traces, and plots how the RUL estimate changes across the observed cycles.

## Model and evaluation

The preprocessing workflow removes constant sensor features, scales the retained features, and creates 30-cycle input sequences. The LSTM predicts RUL in cycles. On the recorded FD001 test evaluation, the model achieved:

- MAE: 9.59 cycles
- RMSE: 12.97 cycles
- R²: 0.895

The dashboard labels are demonstration thresholds, not validated maintenance limits:

- Healthy: predicted RUL greater than 50 cycles
- Warning: predicted RUL greater than 20 and at most 50 cycles
- Critical: predicted RUL at most 20 cycles

The dashboard reads the FD001 test file and saved model artifacts from the folders shown above. These predictions are for an academic demonstration and should not be used as the sole basis for real-world maintenance decisions.
