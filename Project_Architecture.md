# Project Architecture

## 1. High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        CLI (argparse)                            │
│   --data-file  --epochs  --sequence-length  --forecast-days      │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                    Data Pipeline                                 │
│  ┌────────────┐   ┌──────────────┐   ┌───────────────────────┐  │
│  │  CSV Load   │──▶│  Clean &     │──▶│  Daily Aggregation    │  │
│  │  (sep=';')  │   │  Parse Dates │   │  (resample + mean)    │  │
│  └────────────┘   └──────────────┘   └───────────────────────┘  │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                  Sequence Preparation                            │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐     │
│  │  MinMax Scale │──▶│ Sliding Window│──▶│  Train / Val /   │    │
│  │  [0, 1]      │   │ (30-day)     │   │  Test Split      │     │
│  └──────────────┘   └──────────────┘   └──────────────────┘     │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│                    LSTM Model                                    │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ ┌────────┐  │
│  │ LSTM(50) │▶│ LSTM(50) │▶│ LSTM(50) │▶│Dense25 │▶│Dense(1)│  │
│  │ +Drop0.2 │ │ +Drop0.2 │ │ +Drop0.2 │ │  ReLU  │ │ Linear │  │
│  └──────────┘ └──────────┘ └──────────┘ └────────┘ └────────┘  │
└────────────────────────────┬─────────────────────────────────────┘
                             │
               ┌─────────────┼────────────────┐
               ▼             ▼                ▼
        ┌────────────┐ ┌──────────────┐ ┌────────────────┐
        │  Evaluation │ │  Prediction  │ │  Future        │
        │  MAE/RMSE/  │ │  Plots       │ │  Forecast      │
        │  MAPE       │ │              │ │  (autoregress.) │
        └────────────┘ └──────────────┘ └────────────────┘
                             │
                             ▼
                      ┌──────────────┐
                      │  output/     │
                      │  *.png files │
                      └──────────────┘
```

## 2. Module Breakdown

The entire pipeline lives in a single file `energy_forecaster.py`, organised into three logical sections:

### 2.1 Data Helpers (module-level functions)

| Function | Responsibility |
|---|---|
| `find_dataset()` | Locate the dataset file (CLI arg → auto-detect in project dir) |
| `load_and_preprocess()` | Read CSV, parse dates, handle missing values, aggregate to daily |

### 2.2 `EnergyConsumptionForecaster` class

| Method | Responsibility |
|---|---|
| `create_sequences()` | Sliding-window transformation for supervised learning |
| `prepare_data()` | Scale, split, and reshape data for LSTM input |
| `build_model()` | Construct the 3-layer stacked LSTM architecture |
| `train()` | Compile and fit with callbacks (early stop, LR reduce) |
| `predict()` | Generate inverse-scaled predictions on test data |
| `evaluate()` | Compute and print MAE, RMSE, MAPE |
| `plot_training_history()` | Save loss/MAE curves |
| `plot_predictions()` | Save actual vs predicted overlay |
| `forecast_future()` | Autoregressive multi-step forecast and plot |

### 2.3 CLI Entry Point

| Function | Responsibility |
|---|---|
| `parse_args()` | Define and parse argparse arguments |
| `main()` | Orchestrate the full pipeline: load → prepare → train → evaluate → forecast |

## 3. Data Flow

```
Raw File (2 M rows, minute-level, semicolon-delimited)
    │
    ▼  parse & clean
Daily DataFrame (~1 440 rows, 7 numeric columns)
    │
    ▼  MinMaxScaler [0, 1]
Scaled 1-D array (Global_active_power)
    │
    ▼  sliding window (length = 30)
(X, y) sequence pairs  →  80/20 chronological split  →  Train / Test
                            Train further split 80/20 →  Fit / Validation
    │
    ▼  LSTM training
Trained model weights
    │
    ├──▶ Test predictions  →  inverse scale  →  metrics + plot
    └──▶ Autoregressive future forecast      →  plot
```

## 4. LSTM Architecture Detail

| Layer | Output Shape | Parameters | Notes |
|---|---|---|---|
| LSTM 1 | (batch, 30, 50) | 10 400 | `return_sequences=True` |
| Dropout 1 | (batch, 30, 50) | 0 | rate = 0.2 |
| LSTM 2 | (batch, 30, 50) | 20 200 | `return_sequences=True` |
| Dropout 2 | (batch, 30, 50) | 0 | rate = 0.2 |
| LSTM 3 | (batch, 50) | 20 200 | final LSTM |
| Dropout 3 | (batch, 50) | 0 | rate = 0.2 |
| Dense 1 | (batch, 25) | 1 275 | ReLU activation |
| Output | (batch, 1) | 26 | Linear |
| **Total** | | **~52 101** | |

## 5. Training Strategy

- **Optimiser:** Adam (default LR = 0.001)
- **Loss:** Mean Squared Error
- **Early Stopping:** patience = 10 epochs, restores best weights
- **LR Reduction:** factor = 0.5, patience = 5, min LR = 1 × 10⁻⁷
- **Reproducibility:** fixed seeds (TF = 42, NumPy = 42)

## 6. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| Deep Learning | Keras 3 (PyTorch backend) |
| Data Processing | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Scaling / Metrics | scikit-learn |
| CLI | argparse (stdlib) |
