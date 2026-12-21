                            #import needed libraries


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("All libraries imported successfully!")

                                # dataset Loading


df = pd.read_csv(
    "P:\DS_drive\data\Fremont_Bridge_Bicycle_Counter.csv"
)

# Display first five records
print("\nFirst Five Records:")
print(df.head())

# Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

                                #Data cleaning

# Rename columns
df.columns = [
    "Date",
    "Total",
    "West_Sidewalk",
    "East_Sidewalk"
]

# Convert Date column
df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

# Convert count columns into numeric
count_columns = [
    "Total",
    "West_Sidewalk",
    "East_Sidewalk"
]

for col in count_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# Filter required date range
df = df[
    (df["Date"] >= "2023-01-01") &
    (df["Date"] < "2026-12-01")
].copy()

# Sort by date
df = df.sort_values("Date")

print("\nCleaned Dataset:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

                                        #Check data quality

# Duplicate timestamps
print(
    "Duplicate timestamps:",
    df["Date"].duplicated().sum()
)

# Negative bicycle counts
for col in count_columns:
    print(
        f"Negative values in {col}:",
        (df[col] < 0).sum()
    )

# Missing hourly timestamps
expected_dates = pd.date_range(
    start="2023-01-01 00:00:00",
    end="2026-11-30 23:00:00",
    freq="h"
)

missing_hours = expected_dates.difference(
    pd.DatetimeIndex(df["Date"].dropna())
)

print(
    "Missing hourly timestamps:",
    len(missing_hours)
)

                                    #Save your prepared dataset

                                    
df.to_csv(
    "outputs/prepared_bicycle_data.csv",
    index=False
)

print("\nDataset saved successfully!")