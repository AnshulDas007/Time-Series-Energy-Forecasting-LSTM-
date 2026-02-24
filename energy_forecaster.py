"""
Time Series Energy Forecasting using LSTM

Forecasts household energy consumption using a stacked LSTM neural network
trained on the UCI Household Electric Power Consumption dataset.

Uses Keras 3 with a PyTorch backend.

Dataset: https://archive.ics.uci.edu/ml/datasets/individual+household+electric+power+consumption
"""

import os

# Configure Keras to use PyTorch backend (must be set before importing keras)
os.environ["KERAS_BACKEND"] = "torch"

import sys
import argparse
import math
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import timedelta

import keras
from keras import layers
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# Reproducibility
SEED = 42
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def find_dataset(explicit_path: str | None = None) -> str:
    """Return the path to the dataset file.

    Resolution order:
      1. ``explicit_path`` if provided and existing.
      2. ``household_power_consumption.txt`` in the script's directory.
    """
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path

    script_dir = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(script_dir, "household_power_consumption.txt")
    if os.path.isfile(default):
        return default

    sys.exit(
        "ERROR: Dataset not found. Place 'household_power_consumption.txt' "
        "in the project directory or pass --data-file <path>."
    )


def load_and_preprocess(file_path: str) -> pd.DataFrame:
    """Load the UCI household power consumption dataset and preprocess it.

    Steps:
      - Parse semicolon-delimited file.
      - Combine Date + Time into a datetime index.
      - Replace '?' placeholders with NaN and coerce to numeric.
      - Aggregate minute-level records to daily means.
      - Drop any remaining NaN rows.
    """
    print(f"Loading data from {file_path} ...")

    df = pd.read_csv(
        file_path,
        sep=";",
        low_memory=False,
        na_values=["?"],
    )

    # Combine Date & Time → datetime index
    df["Datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    df.set_index("Datetime", inplace=True)
    df.drop(columns=["Date", "Time"], inplace=True)

    # Coerce all columns to numeric (handles stray '?' already caught by na_values)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Aggregate to daily means
    df = df.resample("D").mean()
    df.dropna(inplace=True)

    print(f"Data shape after daily aggregation: {df.shape}")
    print(f"Date range: {df.index.min().date()} to {df.index.max().date()}")

    return df


# ---------------------------------------------------------------------------
# LSTM Forecaster
# ---------------------------------------------------------------------------

class EnergyConsumptionForecaster:
    """Stacked LSTM model for daily energy consumption forecasting."""

    def __init__(self, sequence_length: int = 30):
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model: keras.Model | None = None
        self.history = None

    # ---- data preparation ------------------------------------------------

    def create_sequences(self, data: np.ndarray):
        """Slide a window over *data* to produce (X, y) pairs."""
        X, y = [], []
        for i in range(len(data) - self.sequence_length):
            X.append(data[i : i + self.sequence_length])
            y.append(data[i + self.sequence_length])
        return np.array(X), np.array(y)

    def prepare_data(self, df: pd.DataFrame, target: str = "Global_active_power",
                     test_ratio: float = 0.2):
        """Scale, split, and create sequences for training and testing."""
        print("Preparing data for LSTM ...")

        values = df[[target]].values
        scaled = self.scaler.fit_transform(values).flatten()

        split = int(len(scaled) * (1 - test_ratio))
        train_scaled, test_scaled = scaled[:split], scaled[split:]

        X_train, y_train = self.create_sequences(train_scaled)
        X_test, y_test = self.create_sequences(test_scaled)

        # LSTM expects (samples, timesteps, features)
        X_train = X_train.reshape(-1, self.sequence_length, 1)
        X_test = X_test.reshape(-1, self.sequence_length, 1)

        print(f"Training samples: {X_train.shape[0]}  |  Test samples: {X_test.shape[0]}")

        # Keep date indices for plotting
        train_dates = df.index[:split]
        test_dates = df.index[split:]

        return X_train, y_train, X_test, y_test, train_dates, test_dates

    # ---- model -----------------------------------------------------------

    def build_model(self, input_shape: tuple):
        """Build a 3-layer stacked LSTM with dropout."""
        model = keras.Sequential([
            layers.Input(shape=input_shape),
            layers.LSTM(50, return_sequences=True, name="lstm_1"),
            layers.Dropout(0.2),
            layers.LSTM(50, return_sequences=True, name="lstm_2"),
            layers.Dropout(0.2),
            layers.LSTM(50, name="lstm_3"),
            layers.Dropout(0.2),
            layers.Dense(25, activation="relu", name="dense_1"),
            layers.Dense(1, name="output"),
        ])
        self.model = model
        return model

    def train(self, X_train, y_train, X_val, y_val, epochs: int = 50,
              batch_size: int = 32):
        """Compile and train the model with early stopping and LR reduction."""
        print("Training LSTM model ...")

        self.model.compile(optimizer="adam", loss="mse", metrics=["mae"])

        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5, min_lr=1e-7),
        ]

        self.history = self.model.fit(
            X_train, y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1,
        )
        return self.history

    # ---- prediction & evaluation -----------------------------------------

    def predict(self, X):
        """Return predictions inverse-transformed to original scale."""
        preds = self.model.predict(X, verbose=0)
        return self.scaler.inverse_transform(preds).flatten()

    def evaluate(self, y_true, y_pred):
        """Compute and print MAE, RMSE, MAPE."""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = math.sqrt(mean_squared_error(y_true, y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

        print("\n=== MODEL EVALUATION ===")
        print(f"  Mean Absolute Error  (MAE) : {mae:.4f}")
        print(f"  Root Mean Square Error (RMSE): {rmse:.4f}")
        print(f"  Mean Abs. Percent. Error (MAPE): {mape:.2f}%")
        return {"MAE": mae, "RMSE": rmse, "MAPE": mape}

    # ---- plotting --------------------------------------------------------

    def plot_training_history(self, out_dir: str):
        """Save training/validation loss and MAE curves."""
        if self.history is None:
            return
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        ax1.plot(self.history.history["loss"], label="Train Loss")
        ax1.plot(self.history.history["val_loss"], label="Val Loss")
        ax1.set_title("Model Loss (MSE)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.legend()
        ax1.grid(True)

        ax2.plot(self.history.history["mae"], label="Train MAE")
        ax2.plot(self.history.history["val_mae"], label="Val MAE")
        ax2.set_title("Model MAE")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("MAE")
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        path = os.path.join(out_dir, "training_history.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved training history plot -> {path}")

    def plot_predictions(self, y_true, y_pred, dates, out_dir: str,
                         last_n: int = 100):
        """Save actual vs predicted comparison plot."""
        fig, ax = plt.subplots(figsize=(14, 5))
        n = min(last_n, len(y_true))
        ax.plot(dates[-n:], y_true[-n:], label="Actual", alpha=0.8)
        ax.plot(dates[-n:], y_pred[-n:], label="Predicted", alpha=0.8)
        ax.set_title("Energy Consumption - Actual vs Predicted")
        ax.set_xlabel("Date")
        ax.set_ylabel("Global Active Power (kW)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        plt.tight_layout()
        path = os.path.join(out_dir, "actual_vs_predicted.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved prediction plot -> {path}")

    def forecast_future(self, df: pd.DataFrame, days_ahead: int,
                        target: str, out_dir: str):
        """Roll the model forward to forecast *days_ahead* unseen days."""
        print(f"\nForecasting {days_ahead} days ahead ...")

        last_seq = df[target].values[-self.sequence_length:]
        last_seq_scaled = self.scaler.transform(last_seq.reshape(-1, 1)).flatten()

        preds = []
        current = last_seq_scaled.copy()
        for _ in range(days_ahead):
            X = current.reshape(1, self.sequence_length, 1)
            p = self.model.predict(X, verbose=0)[0, 0]
            preds.append(self.scaler.inverse_transform([[p]])[0, 0])
            current = np.append(current[1:], p)

        future_dates = pd.date_range(
            start=df.index[-1] + timedelta(days=1), periods=days_ahead, freq="D"
        )

        # Plot
        fig, ax = plt.subplots(figsize=(14, 5))
        recent = df[target].tail(60)
        ax.plot(recent.index, recent.values, label="Historical", alpha=0.8)
        ax.plot(future_dates, preds, label="Forecast", alpha=0.8, color="red")
        ax.set_title(f"Energy Consumption Forecast - Next {days_ahead} Days")
        ax.set_xlabel("Date")
        ax.set_ylabel("Global Active Power (kW)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        plt.tight_layout()
        path = os.path.join(out_dir, "future_forecast.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved forecast plot -> {path}")

        return future_dates, preds


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="LSTM-based household energy consumption forecasting."
    )
    parser.add_argument(
        "--data-file", type=str, default=None,
        help="Path to the dataset (semicolon-delimited txt). "
             "Defaults to household_power_consumption.txt in the project dir.",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--sequence-length", type=int, default=30,
                        help="Look-back window in days (default: 30)")
    parser.add_argument("--forecast-days", type=int, default=30,
                        help="Number of days to forecast (default: 30)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Output directory
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load data
    data_path = find_dataset(args.data_file)
    df = load_and_preprocess(data_path)

    target = "Global_active_power"

    # 2. Prepare sequences
    forecaster = EnergyConsumptionForecaster(sequence_length=args.sequence_length)
    X_train, y_train, X_test, y_test, train_dates, test_dates = forecaster.prepare_data(df, target)

    # Train / validation split (80/20 of training set)
    val_split = int(len(X_train) * 0.8)
    X_val, y_val = X_train[val_split:], y_train[val_split:]
    X_train_fit, y_train_fit = X_train[:val_split], y_train[:val_split]

    # 3. Build & train model
    model = forecaster.build_model((args.sequence_length, 1))
    print("\n=== LSTM MODEL ARCHITECTURE ===")
    model.summary()

    forecaster.train(X_train_fit, y_train_fit, X_val, y_val,
                     epochs=args.epochs, batch_size=args.batch_size)
    forecaster.plot_training_history(out_dir)

    # 4. Evaluate on test set
    y_pred = forecaster.predict(X_test)
    y_true = forecaster.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    metrics = forecaster.evaluate(y_true, y_pred)

    pred_dates = test_dates[forecaster.sequence_length:]
    forecaster.plot_predictions(y_true, y_pred, pred_dates, out_dir)

    # 5. Future forecast
    forecaster.forecast_future(df, args.forecast_days, target, out_dir)

    print(f"\nAll outputs saved to: {out_dir}")
    return forecaster, metrics


if __name__ == "__main__":
    main()
