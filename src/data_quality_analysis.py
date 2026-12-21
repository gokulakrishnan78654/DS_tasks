
# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# STEP 2: FILE PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = PROJECT_DIR / "outputs" / "prepared_bicycle_data.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# STEP 3: LOAD DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

count_columns = [
    col for col in ["Total", "West sidewalk", "East sidewalk"]
    if col in df.columns
]

for col in count_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.sort_values("Date").reset_index(drop=True)

# ============================================================
# STEP 4: DATASET OVERVIEW
# ============================================================

print("\n========== DATASET OVERVIEW ==========")

print("Rows:", len(df))
print("Columns:", len(df.columns))
print("\nColumn names:", df.columns.tolist())
print("\nData types:\n", df.dtypes)

print("\nDate range:")
print("Start:", df["Date"].min())
print("End:", df["Date"].max())

# ============================================================
# STEP 5: MISSING VALUE ANALYSIS
# ============================================================

print("\n========== MISSING VALUES ==========")

missing = pd.DataFrame({
    "Missing_Count": df.isna().sum(),
    "Missing_Percentage": (df.isna().mean() * 100).round(2)
})

print(missing)

missing.to_csv(OUTPUT_DIR / "data_quality_missing.csv")

# ============================================================
# STEP 6: DUPLICATE ANALYSIS
# ============================================================

print("\n========== DUPLICATE ANALYSIS ==========")

print("Duplicate rows:", df.duplicated().sum())
print("Duplicate timestamps:", df["Date"].duplicated().sum())

# ============================================================
# STEP 7: NEGATIVE VALUE ANALYSIS
# ============================================================

print("\n========== NEGATIVE VALUE ANALYSIS ==========")

for col in count_columns:
    print(col, "negative values:", (df[col] < 0).sum())

# ============================================================
# STEP 8: TOTAL CONSISTENCY CHECK
# ============================================================

print("\n========== TOTAL CONSISTENCY ==========")

if all(col in df.columns for col in
       ["Total", "West sidewalk", "East sidewalk"]):

    valid = df[count_columns].dropna()

    difference = (
        valid["Total"]
        - valid["West sidewalk"]
        - valid["East sidewalk"]
    )

    print("Rows where Total differs from side sum:", (difference != 0).sum())

# ============================================================
# STEP 9: MISSING VALUE RUN ANALYSIS
# ============================================================

print("\n========== CONSECUTIVE MISSING VALUES ==========")

missing_total = df["Total"].isna()

group_id = missing_total.ne(
    missing_total.shift(fill_value=False)
).cumsum()

missing_runs = (
    df.loc[missing_total]
    .groupby(group_id[missing_total])
    .agg(
        Start=("Date", "min"),
        End=("Date", "max"),
        Missing_Hours=("Date", "count")
    )
    .reset_index(drop=True)
)

print(missing_runs)

missing_runs.to_csv(
    OUTPUT_DIR / "missing_value_runs.csv",
    index=False
)

# ============================================================
# STEP 10: SAVE QUALITY SUMMARY
# ============================================================

print("\nData quality analysis completed.")
print("Reports saved in:", OUTPUT_DIR)
