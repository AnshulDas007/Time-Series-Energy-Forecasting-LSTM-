# Time Series Energy Forecasting (LSTM)

A deep learning project that forecasts household energy consumption using a stacked LSTM neural network. The model is trained on the [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption) dataset, which contains minute-level measurements over roughly four years.

## Features

- Parses and aggregates ~2 million minute-level records into daily averages
- 3-layer stacked LSTM with dropout regularisation
- Early stopping and learning-rate reduction on plateau
- Automatic evaluation (MAE, RMSE, MAPE)
- Generates publication-ready plots (training history, actual vs predicted, future forecast)
- Configurable via command-line arguments

## Project Structure

```
Time Series Energy Forecasting (LSTM)/
├── energy_forecaster.py          # Main script (data loading, model, training, evaluation)
├── household_power_consumption.txt  # Dataset (not tracked in git)
├── .gitignore
├── README.md
├── Project_Requirements.md       # Functional & non-functional requirements + dependencies (PRD)
├── Project_Architecture.md       # System & model architecture
└── output/                       # Generated at runtime
    ├── training_history.png
    ├── actual_vs_predicted.png
    └── future_forecast.png
```

## Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd "Time Series Energy Forecasting (LSTM)"
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

See **Section 5** of [Project_Requirements.md](Project_Requirements.md) for the full dependency list.

```bash
pip install keras>=3.0 torch>=2.0 pandas numpy matplotlib seaborn scikit-learn
```

### 4. Download the dataset

Download `household_power_consumption.txt` from the [UCI repository](https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption) and place it in the project root.

## Usage

```bash
# Run with defaults (50 epochs, 30-day look-back, 30-day forecast)
python energy_forecaster.py

# Quick demo run
python energy_forecaster.py --epochs 5

# Custom configuration
python energy_forecaster.py --epochs 100 --sequence-length 60 --forecast-days 14 --batch-size 64

# Specify a custom dataset path
python energy_forecaster.py --data-file /path/to/data.txt
```

### CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--data-file` | Auto-detect | Path to semicolon-delimited dataset |
| `--epochs` | 50 | Maximum training epochs |
| `--sequence-length` | 30 | Look-back window (days) |
| `--forecast-days` | 30 | Days to forecast into the future |
| `--batch-size` | 32 | Training batch size |

## Output

After a successful run the `output/` directory will contain:

| File | Description |
|---|---|
| `training_history.png` | Training and validation loss / MAE curves |
| `actual_vs_predicted.png` | Overlay of actual vs model-predicted consumption |
| `future_forecast.png` | Forecasted consumption for the next *N* days |

Evaluation metrics (MAE, RMSE, MAPE) are printed to the console.

## Tech Stack

- **Python 3.10+**
- Keras 3 (LSTM model, using PyTorch backend)
- PyTorch (backend engine)
- pandas, NumPy (data wrangling)
- Matplotlib, Seaborn (visualisation)
- scikit-learn (scaling, metrics)

## License

This project is released under the MIT License.
