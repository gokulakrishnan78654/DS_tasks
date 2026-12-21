
# ============================================================
# TASK 1: MISSING VALUE ANALYSIS
# Dataset: Seattle Fremont Bridge Bicycle Counter
# Period: 01-Jan-2023 to 30-Nov-2026
# ============================================================


# ============================================================
# STEP 1: IMPORT REQUIRED LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ============================================================
# STEP 2: SET PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_DIR / "outputs" / "prepared_bicycle_data.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# STEP 3: LOAD THE PREPARED DATASET
# ============================================================

df = pd.read_csv(INPUT_FILE)

# Convert Date column into datetime format
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

print("\n========== DATASET INFORMATION ==========")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Information:")
print(df.info())


# ============================================================
# STEP 4: IDENTIFY MISSING VALUES
# ============================================================

print("\n========== MISSING VALUE COUNT ==========")

missing_count = df.isnull().sum()
print(missing_count)

print("\n========== MISSING VALUE PERCENTAGE ==========")

missing_percentage = (df.isnull().mean() * 100).round(2)
print(missing_percentage)


# ============================================================
# STEP 5: CREATE MISSING VALUE SUMMARY
# ============================================================

missing_summary = pd.DataFrame({
    "Missing_Count": missing_count,
    "Missing_Percentage": missing_percentage
})

print("\n========== MISSING VALUE SUMMARY ==========")
print(missing_summary)

missing_summary.to_csv(
    OUTPUT_DIR / "missing_value_summary.csv"
)


# ============================================================
# STEP 6: EXTRACT ROWS CONTAINING MISSING VALUES
# ============================================================

missing_data = df[df.isnull().any(axis=1)]

print("\n========== RECORDS WITH MISSING VALUES ==========")

print("Total records containing missing values:", len(missing_data))

print(missing_data.to_string(index=False))

missing_data.to_csv(
    OUTPUT_DIR / "missing_values_report.csv",
    index=False
)


# ============================================================
# STEP 7: ANALYSE MISSING VALUES BY YEAR
# ============================================================

missing_data = missing_data.copy()

missing_data["Year"] = missing_data["Date"].dt.year

print("\n========== MISSING VALUES BY YEAR ==========")

print(missing_data.groupby("Year").size())


# ============================================================
# STEP 8: ANALYSE MISSING VALUES BY MONTH
# ============================================================

missing_data["Month"] = missing_data["Date"].dt.month

print("\n========== MISSING VALUES BY MONTH ==========")

print(missing_data.groupby("Month").size())



# ============================================================
# STEP 9: PREPARE DATA FOR VISUALIZATION
# ============================================================

# Convert Total into numeric format
df["Total"] = pd.to_numeric(df["Total"], errors="coerce")

# Sort records by date
df = df.sort_values("Date").copy()

# Set Date as index
hourly_df = df.set_index("Date")

# Calculate number of hourly records per day
daily_record_count = hourly_df["Total"].resample("D").count()

# Calculate daily bicycle crossings
# Require 24 valid hourly readings to avoid incomplete daily totals
daily_total = hourly_df["Total"].resample("D").sum(min_count=24)

# Keep only complete days
complete_daily = daily_total[daily_record_count == 24].dropna()

# Create output folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# VISUALIZATION 1: DAILY BICYCLE TRAFFIC TREND
# INSIGHT: Understand long-term traffic growth and changes
# ============================================================

plt.figure(figsize=(15, 6))

plt.plot(
    complete_daily.index,
    complete_daily.values,
    alpha=0.35,
    label="Daily crossings"
)

plt.plot(
    complete_daily.rolling(30).mean().index,
    complete_daily.rolling(30).mean().values,
    linewidth=2,
    label="30-day moving average"
)

plt.title("Daily Bicycle Traffic Trend (2023–2026)")
plt.xlabel("Date")
plt.ylabel("Number of Bicycle Crossings")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "01_daily_traffic_trend.png", dpi=300)
plt.show()


# ============================================================
# VISUALIZATION 2: WEEKDAY TRAFFIC ANALYSIS
# INSIGHT: Identify the busiest and quietest days
# ============================================================

weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_data = complete_daily.to_frame(name="Total")
weekday_data["Weekday"] = weekday_data.index.day_name()

weekday_average = (
    weekday_data.groupby("Weekday")["Total"]
    .mean()
    .reindex(weekday_order)
)

plt.figure(figsize=(11, 6))

sns.barplot(
    x=weekday_average.index,
    y=weekday_average.values
)

plt.title("Average Bicycle Crossings by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Average Daily Crossings")
plt.xticks(rotation=25)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "02_weekday_analysis.png", dpi=300)
plt.show()


# ============================================================
# VISUALIZATION 3: HOURLY TRAFFIC PATTERN
# INSIGHT: Identify peak cycling hours
# ============================================================

hourly_average = hourly_df["Total"].groupby(
    hourly_df.index.hour
).mean()

plt.figure(figsize=(12, 6))

plt.plot(
    hourly_average.index,
    hourly_average.values,
    marker="o",
    linewidth=2
)

plt.title("Average Bicycle Crossings by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Hourly Crossings")
plt.xticks(range(0, 24))
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "03_hourly_traffic_pattern.png", dpi=300)
plt.show()


# ============================================================
# VISUALIZATION 4: MONTHLY SEASONALITY
# INSIGHT: Identify months with higher bicycle usage
# ============================================================

monthly_average = complete_daily.groupby(
    complete_daily.index.month
).mean()

month_names = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]

plt.figure(figsize=(12, 6))

sns.barplot(
    x=[month_names[i - 1] for i in monthly_average.index],
    y=monthly_average.values
)

plt.title("Average Daily Bicycle Crossings by Month")
plt.xlabel("Month")
plt.ylabel("Average Daily Crossings")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "04_monthly_seasonality.png", dpi=300)
plt.show()


# ============================================================
# VISUALIZATION 5: YEAR-WISE MONTHLY HEATMAP
# INSIGHT: Compare seasonal traffic patterns across years
# ============================================================

monthly_yearly = complete_daily.groupby([
    complete_daily.index.year,
    complete_daily.index.month
]).mean()

monthly_yearly = monthly_yearly.unstack(level=0)

monthly_yearly.index = [
    month_names[i - 1] for i in monthly_yearly.index
]

plt.figure(figsize=(12, 7))

sns.heatmap(
    monthly_yearly,
    annot=True,
    fmt=".0f",
    cmap="YlOrRd",
    linewidths=0.5
)

plt.title("Year-wise Monthly Bicycle Traffic Heatmap")
plt.xlabel("Year")
plt.ylabel("Month")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "05_year_month_heatmap.png", dpi=300)
plt.show()


# ============================================================
# VISUALIZATION 6: MISSING VALUE DISTRIBUTION OVER TIME
# INSIGHT: Identify periods with missing bicycle count readings
# ============================================================

missing_monthly = (
    hourly_df["Total"]
    .isna()
    .resample("MS")
    .sum()
)

plt.figure(figsize=(14, 6))

plt.bar(
    missing_monthly.index,
    missing_monthly.values,
    width=20
)

plt.title("Monthly Distribution of Missing Bicycle Count Records")
plt.xlabel("Month")
plt.ylabel("Number of Missing Hourly Records")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "06_missing_values_over_time.png", dpi=300)
plt.show()


# ============================================================
# STEP 10: GENERATE AUTOMATIC INSIGHTS
# ============================================================

print("\n========== AUTOMATIC DATA INSIGHTS ==========")

if not complete_daily.empty:

    busiest_day = weekday_average.idxmax()
    quietest_day = weekday_average.idxmin()

    peak_month = monthly_average.idxmax()
    lowest_month = monthly_average.idxmin()

    peak_hour = hourly_average.idxmax()

    print("Busiest Weekday:", busiest_day)
    print("Quietest Weekday:", quietest_day)

    print("Highest Average Traffic Month:", month_names[peak_month - 1])
    print("Lowest Average Traffic Month:", month_names[lowest_month - 1])

    print("Peak Cycling Hour:", peak_hour)

    print("Average Daily Crossings:", round(complete_daily.mean(), 2))

    print("Highest Daily Crossings:", round(complete_daily.max(), 2))
    print("Lowest Daily Crossings:", round(complete_daily.min(), 2))

else:
    print("No complete daily records available for analysis.")


# ============================================================
# STEP 11: SAVE DAILY AGGREGATED DATA
# ============================================================

complete_daily.to_csv(
    OUTPUT_DIR / "complete_daily_bicycle_traffic.csv",
    header=["Daily_Total"]
)


# ============================================================
# FINAL OUTPUT
# ============================================================

print("\n========== VISUALIZATION COMPLETED ==========")

print("Six visualizations saved successfully!")
print("Check your outputs folder.")
