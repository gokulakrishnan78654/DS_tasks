
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

# ==============================================
# STEP 1: LOAD DAILY DATA
# ==============================================

df = pd.read_csv(
    "daily_forecasting_data.csv",
    parse_dates=["Date"],
    index_col="Date"
)

df = df.sort_index()

# Restore regular daily frequency.
# Missing days remain NaN.
df = df.asfreq("D")

series = df["Total"]

os.makedirs("task2_results", exist_ok=True)

print("========== DATA INFORMATION ==========")
print("Start Date:", series.index.min())
print("End Date:", series.index.max())
print("Total Days:", len(series))
print("Missing Days:", series.isna().sum())


# ==============================================
# STEP 2: TRAIN / TEST SPLIT
# ==============================================

train_end = "2026-11-23"
test_start = "2026-11-24"
test_end = "2026-11-30"

train = series.loc[:"2026-11-23"]
test = series.loc["2026-11-24":"2026-11-30"]

print("\n========== TRAIN / TEST SPLIT ==========")
print("Training Records:", len(train))
print("Testing Records:", len(test))
print("Training End:", train.index.max())
print("Testing Start:", test.index.min())

# Verify test data completeness
if len(test) != 7 or test.isna().any():
    raise ValueError(
        "The final 7-day test period contains missing observations. "
        "Inspect the source data before evaluation."
    )


# ==============================================
# STEP 3: DEFINE EVALUATION METRICS
# ==============================================

def evaluate_model(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    # MAPE is calculated only where actual values
    # are non-zero.
    actual_array = np.asarray(actual)
    predicted_array = np.asarray(predicted)

    nonzero = actual_array != 0

    if nonzero.any():
        mape = np.mean(
            np.abs(
                (actual_array[nonzero] -
                 predicted_array[nonzero]) /
                actual_array[nonzero]
            )
        ) * 100
    else:
        mape = np.nan

    return mae, rmse, mape


# ==============================================
# STEP 4: SEASONAL NAIVE MODEL
# ==============================================

print("\n========== SEASONAL NAIVE MODEL ==========")

# Same weekday from previous week
naive_predictions = series.shift(7).loc[test.index]

if naive_predictions.isna().any():
    raise ValueError("Seasonal Naive predictions contain missing values.")

naive_mae, naive_rmse, naive_mape = evaluate_model(
    test,
    naive_predictions
)

print("Seasonal Naive MAE:", round(naive_mae, 2))
print("Seasonal Naive RMSE:", round(naive_rmse, 2))
print("Seasonal Naive MAPE:", round(naive_mape, 2), "%")


# ==============================================
# STEP 5: SARIMA MODEL
# ==============================================

print("\n========== SARIMA MODEL ==========")

# Initial weekly SARIMA configuration
# p,d,q = (1,0,1)
# P,D,Q,m = (1,1,1,7)

model = SARIMAX(
    train,
    order=(1, 0, 1),
    seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

model_fit = model.fit(disp=False)

print(model_fit.summary())

# Predict next 7 days
sarima_predictions = model_fit.get_forecast(
    steps=7
).predicted_mean

sarima_predictions.index = test.index

# Ensure non-negative bicycle counts
sarima_predictions = sarima_predictions.clip(lower=0)

sarima_mae, sarima_rmse, sarima_mape = evaluate_model(
    test,
    sarima_predictions
)

print("\nSARIMA MAE:", round(sarima_mae, 2))
print("SARIMA RMSE:", round(sarima_rmse, 2))
print("SARIMA MAPE:", round(sarima_mape, 2), "%")


# ==============================================
# STEP 6: COMPARE BOTH MODELS
# ==============================================

comparison = pd.DataFrame({
    "Model": ["Seasonal Naive", "SARIMA"],
    "MAE": [naive_mae, sarima_mae],
    "RMSE": [naive_rmse, sarima_rmse],
    "MAPE": [naive_mape, sarima_mape]
})

print("\n========== MODEL COMPARISON ==========")
print(comparison.round(2).to_string(index=False))

comparison.to_csv(
    "task2_results/model_comparison.csv",
    index=False
)

# ==============================================
# STEP 7: VALIDATION PREDICTION TABLE
# ==============================================

validation = pd.DataFrame({
    "Actual": test,
    "Seasonal_Naive": naive_predictions,
    "SARIMA": sarima_predictions
})

validation.to_csv(
    "task2_results/validation_predictions.csv"
)

print("\n========== VALIDATION PREDICTIONS ==========")
print(validation.round(2))


# ==============================================
# STEP 8: VISUALIZE MODEL COMPARISON
# ==============================================

plt.figure(figsize=(12, 5))

plt.plot(
    test.index,
    test,
    marker="o",
    label="Actual"
)

plt.plot(
    test.index,
    naive_predictions,
    marker="o",
    label="Seasonal Naive"
)

plt.plot(
    test.index,
    sarima_predictions,
    marker="o",
    label="SARIMA"
)

plt.title("Actual vs Predicted Bicycle Crossings")
plt.xlabel("Date")
plt.ylabel("Daily Crossings")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "task2_results/model_comparison.png",
    dpi=300
)

plt.show()


# ==============================================
# STEP 9: SELECT BEST MODEL
# ==============================================

if sarima_mae < naive_mae:
    best_model = "SARIMA"
else:
    best_model = "Seasonal Naive"

print("\nBest Model Based on MAE:", best_model)


# ==============================================
# STEP 10: FINAL FORECAST
# ==============================================

print("\n========== FINAL 7-DAY FORECAST ==========")

# Fit SARIMA using all available history
final_model = SARIMAX(
    series,
    order=(1, 0, 1),
    seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)

final_fit = final_model.fit(disp=False)

# Forecast December 1 to December 7
sarima_future = final_fit.get_forecast(
    steps=7
).predicted_mean

forecast_dates = pd.date_range(
    start="2026-12-01",
    periods=7,
    freq="D"
)

sarima_future.index = forecast_dates

# Seasonal Naive final forecast:
# November 24-30 values repeat for December 1-7
naive_future = series.loc[
    "2026-11-24":"2026-11-30"
].copy()

naive_future.index = forecast_dates

# Select the model based on validation MAE
if best_model == "SARIMA":
    selected_forecast = sarima_future
else:
    selected_forecast = naive_future

forecast_table = pd.DataFrame({
    "Seasonal_Naive": naive_future,
    "SARIMA": sarima_future,
    "Selected_Model": selected_forecast
})

forecast_table = forecast_table.clip(lower=0)

forecast_table.to_csv(
    "task2_results/december_1_7_forecast.csv"
)

print(forecast_table.round(2))

print("\n========== TASK 2 STEPS 4–6 COMPLETED ==========")

print("Files saved in task2_results folder.")
