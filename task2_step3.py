
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

import os

# ==========================================
# STEP 1: LOAD DAILY DATA
# ==========================================

df = pd.read_csv(
    "daily_forecasting_data.csv",
    parse_dates=["Date"],
    index_col="Date"
)

df = df.sort_index()

# Restore daily frequency.
# Keep missing observations as NaN.
df = df.asfreq("D")

series = df["Total"]

os.makedirs("task2_charts", exist_ok=True)

print("Total observations:", len(series))
print("Missing observations:", series.isna().sum())

# ==========================================
# STEP 2: ADF TEST ON ORIGINAL DATA
# ==========================================

print("\n========== ADF TEST: ORIGINAL SERIES ==========")

adf_result = adfuller(series.dropna())

print("ADF Statistic:", adf_result[0])
print("P-value:", adf_result[1])
print("Critical Values:", adf_result[4])

if adf_result[1] < 0.05:
    print("Result: Series is stationary at 5% significance.")
else:
    print("Result: Series is non-stationary at 5% significance.")

# ==========================================
# STEP 3: WEEKLY DIFFERENCING
# ==========================================

weekly_diff = series.diff(7)

print("\n========== ADF TEST: WEEKLY DIFFERENCED ==========")

adf_weekly = adfuller(weekly_diff.dropna())

print("ADF Statistic:", adf_weekly[0])
print("P-value:", adf_weekly[1])
print("Critical Values:", adf_weekly[4])

if adf_weekly[1] < 0.05:
    print("Result: Weekly differenced series is stationary.")
else:
    print("Result: Weekly differenced series is non-stationary.")

# ==========================================
# STEP 4: CREATE DIAGNOSTIC SERIES
# ==========================================

# Interpolation is used only for diagnostic plots.
# The original forecasting data remains unchanged.

diagnostic_series = series.interpolate(
    method="time",
    limit_direction="both"
)

# ==========================================
# STEP 5: ORIGINAL TIME SERIES PLOT
# ==========================================

plt.figure(figsize=(14, 5))

plt.plot(series)

plt.title("Original Daily Bicycle Traffic")
plt.xlabel("Date")
plt.ylabel("Daily Crossings")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "task2_charts/06_original_series.png",
    dpi=300
)

plt.show()

# ==========================================
# STEP 6: WEEKLY DIFFERENCED PLOT
# ==========================================

plt.figure(figsize=(14, 5))

plt.plot(weekly_diff)

plt.title("Weekly Differenced Bicycle Traffic")
plt.xlabel("Date")
plt.ylabel("Difference in Crossings")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "task2_charts/07_weekly_difference.png",
    dpi=300
)

plt.show()

# ==========================================
# STEP 7: ACF PLOT
# ==========================================

plt.figure(figsize=(12, 5))

plot_acf(
    diagnostic_series,
    lags=35,
    ax=plt.gca()
)

plt.title("Autocorrelation Function (ACF)")
plt.tight_layout()

plt.savefig(
    "task2_charts/08_acf.png",
    dpi=300
)

plt.show()

# ==========================================
# STEP 8: PACF PLOT
# ==========================================

plt.figure(figsize=(12, 5))

plot_pacf(
    diagnostic_series,
    lags=35,
    method="ywm",
    ax=plt.gca()
)

plt.title("Partial Autocorrelation Function (PACF)")
plt.tight_layout()

plt.savefig(
    "task2_charts/09_pacf.png",
    dpi=300
)

plt.show()

print("\n========== STEP 3 COMPLETED ==========")
print("ADF tests completed.")
print("ACF and PACF charts saved.")
