
# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# STEP 2: LOAD DATA
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    PROJECT_DIR / "outputs" / "prepared_bicycle_data.csv"
)

df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Total"] = pd.to_numeric(df["Total"], errors="coerce")

df = df.dropna(subset=["Date"]).sort_values("Date")
df = df.set_index("Date")

# ============================================================
# STEP 3: CREATE DAILY TOTALS
# ============================================================

daily_count = df["Total"].resample("D").count()

daily_total = df["Total"].resample("D").sum(min_count=24)

# Only complete 24-reading days are used here
daily_total = daily_total[daily_count == 24].dropna()

# ============================================================
# STEP 4: WEEKDAY INSIGHTS
# ============================================================

print("\n========== WEEKDAY INSIGHTS ==========")

weekday_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_avg = daily_total.groupby(
    daily_total.index.day_name()
).mean().reindex(weekday_names)

print(weekday_avg)

print("Busiest weekday:", weekday_avg.idxmax())
print("Quietest weekday:", weekday_avg.idxmin())

# ============================================================
# STEP 5: HOURLY INSIGHTS
# ============================================================

print("\n========== HOURLY INSIGHTS ==========")

hour_avg = df["Total"].groupby(df.index.hour).mean()

print(hour_avg)

print("Peak hour:", hour_avg.idxmax())
print("Lowest hour:", hour_avg.idxmin())

# ============================================================
# STEP 6: MONTHLY INSIGHTS
# ============================================================

print("\n========== MONTHLY INSIGHTS ==========")

monthly_avg = daily_total.groupby(
    daily_total.index.month
).mean()

print(monthly_avg)

print("Highest traffic month:", monthly_avg.idxmax())
print("Lowest traffic month:", monthly_avg.idxmin())

# ============================================================
# STEP 7: YEARLY INSIGHTS
# ============================================================

print("\n========== YEARLY INSIGHTS ==========")

yearly_avg = daily_total.groupby(
    daily_total.index.year
).mean()

print(yearly_avg)

# ============================================================
# STEP 8: DAILY STATISTICS
# ============================================================

print("\n========== DAILY STATISTICS ==========")

print("Average:", round(daily_total.mean(), 2))
print("Median:", round(daily_total.median(), 2))
print("Standard deviation:", round(daily_total.std(), 2))
print("Maximum:", daily_total.max())
print("Minimum:", daily_total.min())

# ============================================================
# STEP 9: HIGH AND LOW TRAFFIC DAYS
# ============================================================

print("\n========== HIGHEST TRAFFIC DAYS ==========")

print(daily_total.nlargest(5))

print("\n========== LOWEST TRAFFIC DAYS ==========")

print(daily_total.nsmallest(5))

# ============================================================
# STEP 10: SAVE INSIGHTS
# ============================================================

insights = pd.DataFrame({
    "Weekday_Average": weekday_avg,
})

insights.to_csv(
    PROJECT_DIR / "outputs" / "weekday_insights.csv"
)

print("\nTraffic insights analysis completed!")
