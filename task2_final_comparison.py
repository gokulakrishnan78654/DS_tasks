
# ============================================================
# TASK 2 - FINAL MODEL COMPARISON
# Seasonal Naive vs SARIMA vs Corrected LSTM
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

# ============================================================
# 1. SETTINGS
# ============================================================

DATA_FILE = "daily_forecasting_data.csv"
LSTM_TEST_FILE = "lstm_test_predictions_corrected.csv"
LSTM_FORECAST_FILE = "lstm_corrected_forecast.csv"

TRAIN_END = "2026-11-23"
TEST_START = "2026-11-24"
TEST_END = "2026-11-30"

FORECAST_START = "2026-12-01"
FORECAST_DAYS = 7

# ============================================================
# 2. LOAD DAILY DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").drop_duplicates("Date")
df = df.set_index("Date")

if "Daily_Total" in df.columns:
    target = "Daily_Total"
elif "Total" in df.columns:
    target = "Total"
else:
    raise ValueError("Daily_Total or Total column not found.")

series = pd.to_numeric(
    df[target], errors="coerce"
).asfreq("D")

train = series.loc[:TRAIN_END]
test_actual = series.loc[TEST_START:TEST_END]

if len(test_actual) != 7 or test_actual.isna().any():
    raise ValueError("Test period must contain 7 valid actual values.")

test_dates = test_actual.index

print("\n========== DATA LOADED ==========")
print("Total daily records:", len(series))
print("Training records:", len(train))
print("Testing records:", len(test_actual))

# ============================================================
# 3. LOAD CORRECTED LSTM TEST PREDICTIONS
# ============================================================

lstm_test = pd.read_csv(LSTM_TEST_FILE)

lstm_test["Date"] = pd.to_datetime(lstm_test["Date"])
lstm_test = lstm_test.set_index("Date")

lstm_test = lstm_test.reindex(test_dates)

if lstm_test["LSTM_Predicted"].isna().any():
    raise ValueError("Missing LSTM test predictions.")

# Verify that actual values match the source dataset
if not np.allclose(
    lstm_test["Actual"].values,
    test_actual.values
):
    raise ValueError("LSTM actual values do not match source data.")

lstm_predictions = lstm_test["LSTM_Predicted"].values

# ============================================================
# 4. SEASONAL NAIVE MODEL
# ============================================================

# Predict using the same weekday from the previous week.

seasonal_naive_predictions = series.shift(7).loc[test_dates].values

# ============================================================
# 5. SARIMA MODEL - TEST EVALUATION
# ============================================================

print("\n========== SARIMA TEST MODEL ==========")

sarima_model = SARIMAX(
    train,
    order=(1, 0, 1),
    seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

sarima_fit = sarima_model.fit(disp=False)

sarima_predictions = sarima_fit.get_forecast(
    steps=7
).predicted_mean.values

sarima_predictions = np.maximum(
    sarima_predictions, 0
)

# ============================================================
# 6. CREATE TEST COMPARISON TABLE
# ============================================================

comparison = pd.DataFrame({
    "Date": test_dates,
    "Actual": test_actual.values,
    "Seasonal_Naive": seasonal_naive_predictions,
    "SARIMA": sarima_predictions,
    "LSTM": lstm_predictions
})

print("\n========== TEST PREDICTIONS ==========")
print(comparison.round(2).to_string(index=False))

comparison.to_csv(
    "task2_all_model_test_predictions.csv",
    index=False
)

# ============================================================
# 7. CALCULATE PERFORMANCE METRICS
# ============================================================

actual = test_actual.values

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    nonzero = actual != 0

    if nonzero.any():
        mape = np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
    else:
        mape = np.nan

    return mae, rmse, mape


models = {
    "Seasonal Naive": seasonal_naive_predictions,
    "SARIMA": sarima_predictions,
    "LSTM": lstm_predictions
}

metrics = []

for model_name, predictions in models.items():

    mae, rmse, mape = calculate_metrics(
        actual, predictions
    )

    metrics.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    })

metrics_df = pd.DataFrame(metrics)

metrics_df = metrics_df.sort_values(
    "MAE"
).reset_index(drop=True)

print("\n========== FINAL MODEL PERFORMANCE ==========")
print(metrics_df.round(2).to_string(index=False))

metrics_df.to_csv(
    "task2_final_model_metrics.csv",
    index=False
)

# ============================================================
# 8. ACTUAL VS PREDICTED GRAPH
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    test_dates,
    actual,
    marker="o",
    linewidth=2,
    label="Actual"
)

plt.plot(
    test_dates,
    seasonal_naive_predictions,
    marker="s",
    linestyle="--",
    label="Seasonal Naive"
)

plt.plot(
    test_dates,
    sarima_predictions,
    marker="^",
    linestyle="--",
    label="SARIMA"
)

plt.plot(
    test_dates,
    lstm_predictions,
    marker="D",
    linestyle="--",
    label="Corrected LSTM"
)

plt.title("Actual vs Predicted Bicycle Crossings")
plt.xlabel("Date")
plt.ylabel("Daily Bicycle Crossings")

plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "task2_all_models_comparison.png",
    dpi=300
)

plt.show()

# ============================================================
# 9. PERFORMANCE METRICS GRAPH
# ============================================================

metric_columns = ["MAE", "RMSE", "MAPE"]

for metric in metric_columns:

    plt.figure(figsize=(8, 5))

    plt.bar(
        metrics_df["Model"],
        metrics_df[metric]
    )

    plt.title(f"Model Comparison - {metric}")
    plt.xlabel("Forecasting Model")
    plt.ylabel(metric)

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        f"task2_{metric.lower()}_comparison.png",
        dpi=300
    )

    plt.show()

# ============================================================
# 10. FINAL 7-DAY FORECAST - SEASONAL NAIVE
# ============================================================

forecast_dates = pd.date_range(
    start=FORECAST_START,
    periods=FORECAST_DAYS,
    freq="D"
)

# Seasonal Naive Forecast for next 7 days
# Use the last 7 available actual observations

seasonal_future = series.tail(7).values

seasonal_future = pd.Series(
    seasonal_future,
    index=forecast_dates
)

if pd.isna(seasonal_future).any():
    raise ValueError("Seasonal Naive forecast has missing values.")

# ============================================================
# 11. FINAL 7-DAY FORECAST - SARIMA
# ============================================================

print("\n========== FINAL SARIMA FORECAST MODEL ==========")

# Refit SARIMA using all available observations
# through November 30, 2026.

final_sarima_model = SARIMAX(
    series,
    order=(1, 0, 1),
    seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

final_sarima_fit = final_sarima_model.fit(
    disp=False
)

sarima_future = final_sarima_fit.get_forecast(
    steps=FORECAST_DAYS
).predicted_mean.values

sarima_future = np.maximum(
    sarima_future, 0
)

# ============================================================
# 12. LOAD CORRECTED LSTM FINAL FORECAST
# ============================================================

lstm_future_df = pd.read_csv(
    LSTM_FORECAST_FILE
)

lstm_future_df["Date"] = pd.to_datetime(
    lstm_future_df["Date"]
)

lstm_future_df = lstm_future_df.set_index("Date")

lstm_future_df = lstm_future_df.reindex(
    forecast_dates
)

if lstm_future_df["LSTM_Forecast"].isna().any():
    raise ValueError("Missing LSTM future forecasts.")

lstm_future = lstm_future_df[
    "LSTM_Forecast"
].values

# ============================================================
# 13. FINAL FORECAST COMPARISON
# ============================================================

forecast_df = pd.DataFrame({
    "Date": forecast_dates,
    "Seasonal_Naive": np.round(seasonal_future, 2),
    "SARIMA": np.round(sarima_future, 2),
    "LSTM": np.round(lstm_future, 2)
})

# Choose the model with lowest test MAE
best_model = metrics_df.iloc[0]["Model"]

forecast_df["Selected_Model"] = forecast_df[
    best_model
]

print("\n========== FINAL 7-DAY FORECAST ==========")
print("Best model based on test MAE:", best_model)

print(
    forecast_df.round(2).to_string(index=False)
)

forecast_df.to_csv(
    "task2_final_7day_forecast.csv",
    index=False
)

# ============================================================
# 14. FINAL FORECAST GRAPH
# ============================================================

plt.figure(figsize=(11, 6))

plt.plot(
    forecast_dates,
    seasonal_future,
    marker="o",
    label="Seasonal Naive"
)

plt.plot(
    forecast_dates,
    sarima_future,
    marker="s",
    label="SARIMA"
)

plt.plot(
    forecast_dates,
    lstm_future,
    marker="^",
    label="Corrected LSTM"
)

plt.title("Seven-Day Bicycle Crossing Forecast")
plt.xlabel("Forecast Date")
plt.ylabel("Predicted Daily Bicycle Crossings")

plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "task2_final_forecast_comparison.png",
    dpi=300
)

plt.show()

# ============================================================
# 15. COMPLETION
# ============================================================

print("\n======================================")
print("TASK 2 FINAL COMPARISON COMPLETED")
print("======================================")

print("\nGenerated files:")

files = [
    "task2_all_model_test_predictions.csv",
    "task2_final_model_metrics.csv",
    "task2_final_7day_forecast.csv",
    "task2_all_models_comparison.png",
    "task2_mae_comparison.png",
    "task2_rmse_comparison.png",
    "task2_mape_comparison.png",
    "task2_final_forecast_comparison.png"
]

for file in files:
    print("-", file)
