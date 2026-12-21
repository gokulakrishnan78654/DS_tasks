
import pandas as pd
import numpy as np

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

file_path = r"P:\DS_drive\data\Fremont_Bridge_Bicycle_Counter.csv"

df = pd.read_csv(file_path)

print("Original Dataset Shape:", df.shape)

# ==========================================
# STEP 2: RENAME COLUMNS
# ==========================================

df.columns = ["Date", "Total", "West", "East"]

# ==========================================
# STEP 3: CONVERT DATA TYPES
# ==========================================

df["Date"] = pd.to_datetime(
    df["Date"],
    format="mixed",
    errors="coerce"
)

df["Total"] = pd.to_numeric(
    df["Total"],
    errors="coerce"
)

# ==========================================
# STEP 4: FILTER REQUIRED DATE RANGE
# ==========================================

df = df.dropna(subset=["Date"])

df = df[
    (df["Date"] >= "2023-01-01") &
    (df["Date"] < "2026-12-01")
].copy()

# Use only Total for forecasting
df = df[["Date", "Total"]]

df = df.sort_values("Date")

df = df.set_index("Date")

print("\nFiltered Dataset Shape:", df.shape)

# ==========================================
# STEP 5: CHECK MISSING VALUES
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# STEP 6: CONVERT HOURLY DATA TO DAILY
# ==========================================

daily = df["Total"].resample("D").agg(
    ["sum", "count"]
)

daily.columns = ["Daily_Total", "Valid_Hours"]

# ==========================================
# STEP 7: CHECK HOURLY COVERAGE
# ==========================================

print("\nHourly Records Per Day:")
print(daily["Valid_Hours"].value_counts().sort_index())

print("\nDays with Missing Hourly Records:")
print(daily[daily["Valid_Hours"] < 24].head(20))

# Do not automatically fill missing hours with zero.
# We will inspect the coverage before deciding
# which days are suitable for modeling.

# ==========================================
# STEP 8: SAVE DAILY DATA
# ==========================================

daily.to_csv("daily_forecasting_data_check.csv")

print("\n========== STEP 1 COMPLETED ==========")

print("Total Days:", len(daily))
print("Start Date:", daily.index.min())
print("End Date:", daily.index.max())

print("\nDaily Dataset Preview:")
print(daily.head())

print("\nSaved: daily_forecasting_data_check.csv")
