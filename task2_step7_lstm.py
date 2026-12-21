
# ============================================================
# TASK 2 - CORRECTED LSTM FORECASTING MODEL
# Dataset: Fremont Bridge Bicycle Counter
# Training: 2023-01-01 to 2026-11-23
# Testing : 2026-11-24 to 2026-11-30
# Forecast: 2026-12-01 to 2026-12-07
# ============================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ============================================================
# 1. REPRODUCIBILITY AND SETTINGS
# ============================================================

np.random.seed(42)
tf.random.set_seed(42)

FILE_PATH = "daily_forecasting_data.csv"

LOOKBACK = 7
EPOCHS = 50
BATCH_SIZE = 32

TRAIN_END = "2026-11-23"
TEST_START = "2026-11-24"
TEST_END = "2026-11-30"

# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(FILE_PATH)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").drop_duplicates("Date")
df = df.set_index("Date")

# Identify the daily count column
if "Daily_Total" in df.columns:
    target_column = "Daily_Total"
elif "Total" in df.columns:
    target_column = "Total"
else:
    raise ValueError("Daily_Total or Total column not found.")

series = pd.to_numeric(
    df[target_column], errors="coerce"
).asfreq("D")

series.name = "Daily_Total"

# ============================================================
# 3. CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================

train_raw = series.loc[:TRAIN_END].copy()
test_actual = series.loc[TEST_START:TEST_END].copy()

if len(test_actual) != 7:
    raise ValueError("Expected exactly 7 test days.")

if test_actual.isna().any():
    raise ValueError("Test period contains missing actual values.")

# Fill missing values ONLY in training data.
# No test values are used to fill training data.

train_series = train_raw.interpolate(
    method="time"
).ffill().bfill()

if train_series.isna().any():
    raise ValueError("Training data still contains missing values.")

print("\n========== DATA SPLIT ==========")
print("Training observations:", len(train_series))
print("Testing observations:", len(test_actual))
print("Training end:", train_series.index[-1].date())
print("Testing start:", test_actual.index[0].date())
print("Testing end:", test_actual.index[-1].date())

# ============================================================
# 4. CREATE SEQUENCES
# ============================================================

def create_sequences(values, lookback):
    X, y = [], []

    for i in range(lookback, len(values)):
        X.append(values[i-lookback:i])
        y.append(values[i])

    return np.array(X), np.array(y)


# ============================================================
# 5. BUILD LSTM MODEL
# ============================================================

def build_lstm_model():

    model = Sequential([
        Input(shape=(LOOKBACK, 1)),

        LSTM(64, return_sequences=True),
        Dropout(0.2),

        LSTM(32),
        Dropout(0.2),

        Dense(16, activation="relu"),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss="mean_squared_error"
    )

    return model


def get_early_stopping():
    return EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )


# ============================================================
# 6. TRAINING DATA - SCALER FIT ON TRAINING ONLY
# ============================================================

scaler = MinMaxScaler()

train_scaled = scaler.fit_transform(
    train_series.values.reshape(-1, 1)
)

X_train, y_train = create_sequences(
    train_scaled, LOOKBACK
)

X_train = X_train.reshape(
    X_train.shape[0], LOOKBACK, 1
)

print("\n========== TRAINING SEQUENCES ==========")
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

# ============================================================
# 7. PREPARE TEST SEQUENCES
# ============================================================

# Test actual observations are used only as lag inputs
# for subsequent one-step-ahead predictions.
# They are NOT used to fit the scaler or model.

combined = pd.concat([train_series, test_actual])

combined_scaled = scaler.transform(
    combined.values.reshape(-1, 1)
)

test_start_position = len(train_series)

X_test = []
y_test = []

for i in range(
    test_start_position,
    len(combined_scaled)
):
    X_test.append(
        combined_scaled[i-LOOKBACK:i]
    )
    y_test.append(combined_scaled[i])

X_test = np.array(X_test).reshape(
    len(X_test), LOOKBACK, 1
)

y_test = np.array(y_test).reshape(-1, 1)

# ============================================================
# 8. TRAIN MODEL FOR TEST EVALUATION
# ============================================================

model = build_lstm_model()

model.summary()

print("\n========== LSTM TRAINING ==========")

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.10,
    shuffle=False,
    callbacks=[get_early_stopping()],
    verbose=1
)

# ============================================================
# 9. TEST PREDICTION
# ============================================================

pred_scaled = model.predict(X_test, verbose=0)

predictions = scaler.inverse_transform(
    pred_scaled
).flatten()

actual = scaler.inverse_transform(
    y_test
).flatten()

predictions = np.maximum(predictions, 0)

# ============================================================
# 10. EVALUATION METRICS
# ============================================================

mae = mean_absolute_error(actual, predictions)

rmse = np.sqrt(
    mean_squared_error(actual, predictions)
)

# Exclude zero actual values from MAPE
nonzero_mask = actual != 0

if nonzero_mask.any():
    mape = np.mean(
        np.abs(
            (actual[nonzero_mask] -
             predictions[nonzero_mask]) /
            actual[nonzero_mask]
        )
    ) * 100
else:
    mape = np.nan

print("\n========== CORRECTED LSTM RESULTS ==========")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"MAPE : {mape:.2f}%")

# ============================================================
# 11. SAVE TEST PREDICTIONS
# ============================================================

test_results = pd.DataFrame({
    "Date": test_actual.index,
    "Actual": actual,
    "LSTM_Predicted": predictions
})

test_results.to_csv(
    "lstm_test_predictions_corrected.csv",
    index=False
)

print("\n========== TEST PREDICTIONS ==========")
print(test_results.round(2).to_string(index=False))

# ============================================================
# 12. TRAINING LOSS GRAPH
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Corrected LSTM Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "lstm_corrected_training_loss.png",
    dpi=300
)

plt.show()

# ============================================================
# 13. ACTUAL VS PREDICTED GRAPH
# ============================================================

plt.figure(figsize=(11, 5))

plt.plot(
    test_actual.index,
    actual,
    marker="o",
    label="Actual"
)

plt.plot(
    test_actual.index,
    predictions,
    marker="s",
    label="LSTM Predicted"
)

plt.title("Corrected LSTM - Actual vs Predicted")
plt.xlabel("Date")
plt.ylabel("Daily Bicycle Crossings")

plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "lstm_corrected_test_comparison.png",
    dpi=300
)

plt.show()

# ============================================================
# 14. REFIT ON ALL AVAILABLE DATA FOR FINAL FORECAST
# ============================================================

# Use observations through November 30 for the December forecast.
# Fit a NEW scaler and model using this complete historical period.

full_series = series.copy()

full_series = full_series.interpolate(
    method="time"
).ffill().bfill()

final_scaler = MinMaxScaler()

full_scaled = final_scaler.fit_transform(
    full_series.values.reshape(-1, 1)
)

X_full, y_full = create_sequences(
    full_scaled, LOOKBACK
)

X_full = X_full.reshape(
    X_full.shape[0], LOOKBACK, 1
)

final_model = build_lstm_model()

print("\n========== FINAL MODEL TRAINING ==========")

final_history = final_model.fit(
    X_full,
    y_full,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.10,
    shuffle=False,
    callbacks=[get_early_stopping()],
    verbose=1
)

# ============================================================
# 15. RECURSIVE 7-DAY FORECAST
# ============================================================

last_sequence = full_scaled[-LOOKBACK:].reshape(
    1, LOOKBACK, 1
)

future_predictions = []

for day in range(7):

    next_scaled = final_model.predict(
        last_sequence,
        verbose=0
    )

    next_value = final_scaler.inverse_transform(
        next_scaled
    )[0, 0]

    next_value = max(0, next_value)

    future_predictions.append(next_value)

    # Feed prediction back for the next day
    last_sequence = np.concatenate(
        [
            last_sequence[:, 1:, :],
            next_scaled.reshape(1, 1, 1)
        ],
        axis=1
    )

# ============================================================
# 16. SAVE FINAL FORECAST
# ============================================================

forecast_dates = pd.date_range(
    start="2026-12-01",
    periods=7,
    freq="D"
)

forecast_df = pd.DataFrame({
    "Date": forecast_dates,
    "LSTM_Forecast": np.round(
        future_predictions, 2
    )
})

forecast_df.to_csv(
    "lstm_corrected_forecast.csv",
    index=False
)

print("\n========== CORRECTED LSTM 7-DAY FORECAST ==========")
print(forecast_df.to_string(index=False))

print("\nAll corrected LSTM tasks completed!")
print("Files saved:")
print("1. lstm_test_predictions_corrected.csv")
print("2. lstm_corrected_forecast.csv")
print("3. lstm_corrected_training_loss.png")
print("4. lstm_corrected_test_comparison.png")
