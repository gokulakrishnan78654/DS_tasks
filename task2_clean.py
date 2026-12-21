
import pandas as pd

# ==========================================
# STEP 1: LOAD HOURLY DATA
# ==========================================

file_path = r"P:\DS_drive\data\Fremont_Bridge_Bicycle_Counter.csv"

df = pd.read_csv(file_path)

df.columns = ["Date", "Total", "West", "East"]

df["Date"] = pd.to_datetime(
    df["Date"], format="mixed", errors="coerce"
)

df["Total"] = pd.to_numeric(df["Total"], errors="coerce")

df = df.dropna(subset=["Date"])

# ==========================================
# STEP 2: FILTER DATE RANGE
# ==========================================

df = df[
    (df["Date"] >= "2023-01-01") &
    (df["Date"] < "2026-12-01")
].copy()

df = df.sort_values("Date").set_index("Date")

# ==========================================
# STEP 3: DAILY AGGREGATION
# ==========================================

daily = df["Total"].resample("D").agg(
    Daily_Total="sum",
    Valid_Hours="count",
    Recorded_Rows="size"
)

# ==========================================
# STEP 4: CHECK DATA COMPLETENESS
# ==========================================

# Keep days with all recorded hourly values present.
# Accept 23, 24 or 25 records because DST can
# change the number of hours in a local day.

daily["Complete"] = (
    (daily["Valid_Hours"] == daily["Recorded_Rows"]) &
    (daily["Recorded_Rows"].isin([23, 24, 25]))
)

print("\n========== DAILY DATA QUALITY ==========")

print("Total calendar days:", len(daily))
print("Complete days:", daily["Complete"].sum())
print("Excluded days:", (~daily["Complete"]).sum())

print("\nExcluded Days:")
print(daily[~daily["Complete"]])

# ==========================================
# STEP 5: CREATE CLEAN DAILY DATA
# ==========================================

clean_daily = daily.loc[
    daily["Complete"], ["Daily_Total"]
].copy()

clean_daily = clean_daily.rename(
    columns={"Daily_Total": "Total"}
)

# ==========================================
# STEP 6: SAVE CLEAN DATA
# ==========================================

clean_daily.to_csv("daily_forecasting_data.csv")

print("\n========== CLEAN DATA SUMMARY ==========")

print("Records:", len(clean_daily))
print("Start:", clean_daily.index.min())
print("End:", clean_daily.index.max())

print("\nMissing values:")
print(clean_daily.isnull().sum())

print("\nFirst 5 records:")
print(clean_daily.head())

print("\nSaved: daily_forecasting_data.csv")
