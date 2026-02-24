# Project Requirements Document (PRD)

## 1. Overview

Build an LSTM-based deep learning system that forecasts daily household energy consumption. The model ingests historical power measurements, learns temporal patterns, and predicts future consumption to support energy management and planning.

## 2. Functional Requirements

### 2.1 Data Ingestion

| ID | Requirement |
|---|---|
| FR-1 | Load the UCI Household Electric Power Consumption dataset (semicolon-delimited, ~2 M rows) |
| FR-2 | Handle missing values marked as `?` |
| FR-3 | Parse Date + Time columns into a unified datetime index |
| FR-4 | Aggregate minute-level records to daily mean values |
| FR-5 | Auto-detect the dataset file in the project directory or accept a CLI path |

### 2.2 Data Preparation

| ID | Requirement |
|---|---|
| FR-6 | Normalise features to [0, 1] using Min-Max scaling |
| FR-7 | Create sliding-window sequences of configurable length (default 30 days) |
| FR-8 | Split data into training (80 %) and test (20 %) sets chronologically |
| FR-9 | Further split training data into train (80 %) and validation (20 %) subsets |

### 2.3 Model

| ID | Requirement |
|---|---|
| FR-10 | Implement a stacked LSTM architecture (≥ 3 LSTM layers) |
| FR-11 | Apply dropout (0.2) after each LSTM layer to reduce overfitting |
| FR-12 | Use Adam optimiser with MSE loss |
| FR-13 | Support early stopping and learning-rate reduction callbacks |
| FR-14 | Allow the number of training epochs to be configured via CLI |

### 2.4 Evaluation

| ID | Requirement |
|---|---|
| FR-15 | Compute MAE, RMSE, and MAPE on the held-out test set |
| FR-16 | Print evaluation metrics to the console |

### 2.5 Visualisation

| ID | Requirement |
|---|---|
| FR-17 | Plot training and validation loss / MAE curves |
| FR-18 | Plot actual vs predicted energy consumption |
| FR-19 | Plot a rolling future forecast for a configurable number of days |
| FR-20 | Save all plots as PNG files to an `output/` directory |

### 2.6 Forecasting

| ID | Requirement |
|---|---|
| FR-21 | Perform autoregressive multi-step forecasting for *N* days ahead |
| FR-22 | Allow the forecast horizon to be configured via CLI |

## 3. Non-Functional Requirements

| ID | Requirement |
|---|---|
| NFR-1 | Reproducibility — fixed random seeds for TensorFlow and NumPy |
| NFR-2 | Performance — the pipeline must complete within a reasonable time on a modern CPU/GPU |
| NFR-3 | Portability — run inside a Python virtual environment with pinned dependencies |
| NFR-4 | Usability — all configuration is exposed via argparse with sensible defaults |

## 4. Data Specification

| Attribute | Detail |
|---|---|
| Source | [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption) |
| Format | Semicolon-delimited text (`household_power_consumption.txt`) |
| Size | ~127 MB, ~2 075 260 rows |
| Time span | Dec 2006 – Nov 2010 |
| Frequency | 1-minute sampling, aggregated to daily |
| Target variable | `Global_active_power` (kW) |

## 5. Dependencies

```
keras>=3.0
torch>=2.0
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.2
```

## 6. Success Criteria

- Script runs end-to-end without errors in a clean virtual environment.
- Three plot files are generated in the `output/` directory.
- MAE, RMSE, and MAPE are printed to the console.
- No hard-coded file paths; all paths are configurable or auto-detected.
