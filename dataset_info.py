
# ==================================================
# DATASET OVERVIEW
# ==================================================

import pandas as pd

# Load dataset
df = pd.read_csv(
    r"P:\DS_drive\data\Fremont_Bridge_Bicycle_Counter.csv"
)

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Dataset information
print("\n========== DATASET INFORMATION ==========")

print("Total Records:", len(df))

print("Total Columns:", len(df.columns))

print("Column Names:", df.columns.tolist())

print("Start Date:", df["Date"].min())

print("End Date:", df["Date"].max())

# Missing values
print("\n========== MISSING VALUES ==========")

print(df.isnull().sum())

# Dataset preview
print("\n========== FIRST 5 RECORDS ==========")

print(df.head())

# Dataset data types
print("\n========== DATA TYPES ==========")

print(df.dtypes)

# ==================================================
# COMPLETED
# ==================================================
