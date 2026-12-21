
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# STEP 1: LOAD CLEAN DAILY DATA
# ==========================================

df = pd.read_csv(
    "daily_forecasting_data.csv",
    parse_dates=["Date"],
    index_col="Date"
)

df = df.sort_index()

# Restore all calendar dates.
# Missing dates remain NaN; do not fill them yet.
df = df.asfreq("D")

print("Dataset Shape:", df.shape)
print("Missing Daily Values:", df["Total"].isna().sum())

# Create output folder
os.makedirs("task2_charts", exist_ok=True)

# ==========================================
# STEP 2: DAILY TRAFFIC TREND
# ==========================================

plt.figure(figsize=(14, 5))

plt.plot(
    df.index,
    df["Total"],
    alpha=0.45,
    label="Daily Bicycle Crossings"
)

plt.title("Daily Bicycle Traffic Trend (2023–2026)")
plt.xlabel("Date")
plt.ylabel("Daily Crossings")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("task2_charts/01_daily_trend.png", dpi=300)
plt.show()

# ==========================================
# STEP 3: 7-DAY MOVING AVERAGE
# ==========================================

df["Moving_Average"] = df["Total"].rolling(
    window=7,
    min_periods=5
).mean()

plt.figure(figsize=(14, 5))

plt.plot(
    df.index,
    df["Total"],
    alpha=0.25,
    label="Daily Traffic"
)

plt.plot(
    df.index,
    df["Moving_Average"],
    linewidth=2,
    label="7-Day Moving Average"
)

plt.title("Daily Traffic with 7-Day Moving Average")
plt.xlabel("Date")
plt.ylabel("Daily Crossings")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("task2_charts/02_moving_average.png", dpi=300)
plt.show()

# ==========================================
# STEP 4: WEEKDAY PATTERN
# ==========================================

weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday_avg = df["Total"].groupby(
    df.index.day_name()
).mean().reindex(weekday_order)

plt.figure(figsize=(10, 5))

weekday_avg.plot(kind="bar")

plt.title("Average Bicycle Crossings by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Average Daily Crossings")
plt.xticks(rotation=30)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig("task2_charts/03_weekday_pattern.png", dpi=300)
plt.show()

# ==========================================
# STEP 5: MONTHLY SEASONALITY
# ==========================================

monthly_avg = df["Total"].groupby(
    df.index.month
).mean()

plt.figure(figsize=(10, 5))

monthly_avg.plot(
    kind="line",
    marker="o"
)

plt.title("Average Bicycle Crossings by Month")
plt.xlabel("Month")
plt.ylabel("Average Daily Crossings")
plt.xticks(
    range(1, 13),
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
     "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
)

plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("task2_charts/04_monthly_seasonality.png", dpi=300)
plt.show()

# ==========================================
# STEP 6: YEARLY AVERAGE TRAFFIC
# ==========================================

yearly_avg = df["Total"].groupby(
    df.index.year
).mean()

plt.figure(figsize=(9, 5))

yearly_avg.plot(
    kind="bar"
)

plt.title("Average Daily Bicycle Crossings by Year")
plt.xlabel("Year")
plt.ylabel("Average Daily Crossings")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig("task2_charts/05_yearly_average.png", dpi=300)
plt.show()

# ==========================================
# STEP 7: DISPLAY INSIGHTS
# ==========================================

print("\n========== TIME SERIES INSIGHTS ==========")

print("\nWeekday Average:")
print(weekday_avg)

print("\nMonthly Average:")
print(monthly_avg)

print("\nYearly Average:")
print(yearly_avg)

print("\nBusiest Month:", monthly_avg.idxmax())
print("Quietest Month:", monthly_avg.idxmin())

print("\nAll charts saved in task2_charts folder.")
