import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import textwrap

PROJECT_ROOT = Path(".")
DATA_DIR = PROJECT_ROOT / "data"
OUT_DIR = PROJECT_ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)
RAW_CSV = DATA_DIR / "weather_raw.csv"
CLEANED_CSV = OUT_DIR / "weather_cleaned.csv"
REPORT_MD = OUT_DIR / "report.md"

def safe_load(csv_path):
    try:
        df = pd.read_csv(csv_path)
        return df
    except Exception as e:
        try:
            df = pd.read_csv(csv_path, sep=";")
            return df
        except Exception:
            raise e

def ensure_date_col(df, candidates=("date","Date","DATE","datetime","Datetime")):
    for c in candidates:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
            if df[c].notna().sum() > 0:
                return c, df
    for col in df.columns:
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().sum() > 0:
            df[col] = parsed
            return col, df
    raise ValueError("No date-like column found.")

def summarize_df(df):
    head = df.head(10)
    info_buf = []
    df.info(buf=info_buf)
    describe = df.describe(include="all").transpose()
    return head, info_buf, describe

print("TASK 1: Loading dataset:", RAW_CSV)
df = safe_load(RAW_CSV)
print("Columns found:", df.columns.tolist())

head, info_lines, describe = summarize_df(df)

date_col, df = ensure_date_col(df)
df = df.sort_values(by=date_col).reset_index(drop=True)

lower_cols = {c.lower(): c for c in df.columns}

def pick_col(name_variants):
    for v in name_variants:
        if v.lower() in lower_cols:
            return lower_cols[v.lower()]
    return None

temp_col = pick_col(["temperature","temp","tavg","air_temperature","mean_temp"])
rain_col = pick_col(["rain","rainfall","precipitation","precip"])
hum_col  = pick_col(["humidity","rh","relative_humidity"])

print("Detected columns -> date:", date_col, "temp:", temp_col, "rain:", rain_col, "hum:", hum_col)

use_cols = [date_col] + [c for c in (temp_col, rain_col, hum_col) if c is not None]
df = df[use_cols].copy()

for c in df.columns:
    if c != date_col:
        df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.sort_values(date_col).reset_index(drop=True)

df.fillna(method="ffill", inplace=True)
df.fillna(method="bfill", inplace=True)
df.dropna(inplace=True)

df.to_csv(CLEANED_CSV, index=False)
print("Cleaned dataset saved to:", CLEANED_CSV)

df[date_col] = pd.to_datetime(df[date_col])
df = df.set_index(date_col)

daily = df.resample("D").mean()

monthly = df.resample("M").agg({
    temp_col: ["mean","min","max","std"],
    rain_col: ["sum","mean"],
    hum_col:  ["mean","min","max"]
})

yearly = df.resample("Y").agg({
    temp_col: ["mean","min","max","std"],
    rain_col: ["sum","mean"],
    hum_col:  ["mean"]
})

with open(OUT_DIR / "statistics_summary.txt","w") as f:
    f.write("=== Daily sample (first 10 rows) ===\n")
    f.write(daily.head(10).to_string())
    f.write("\n\n=== Monthly summary ===\n")
    f.write(monthly.to_string())
    f.write("\n\n=== Yearly summary ===\n")
    f.write(yearly.to_string())

print("Saved statistics summary to outputs/statistics_summary.txt")

plt.style.use('seaborn-darkgrid')

plt.figure(figsize=(10,4))
plt.plot(daily.index, daily[temp_col])
plt.title("Daily Temperature Trend")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.tight_layout()
plt.savefig(OUT_DIR / "temperature_trend_daily.png")
plt.close()

monthly_rain = df[rain_col].resample("M").sum()
plt.figure(figsize=(8,4))
monthly_rain.plot(kind="bar")
plt.title("Monthly Rainfall Totals")
plt.xlabel("Month")
plt.ylabel("Rainfall")
plt.tight_layout()
plt.savefig(OUT_DIR / "monthly_rainfall_totals.png")
plt.close()

plt.figure(figsize=(6,5))
plt.scatter(df[temp_col], df[hum_col], alpha=0.6)
plt.title("Humidity vs Temperature")
plt.xlabel("Temperature")
plt.ylabel("Humidity")
plt.tight_layout()
plt.savefig(OUT_DIR / "humidity_vs_temperature.png")
plt.close()

fig, ax1 = plt.subplots(figsize=(10,4))
ax1.plot(daily.index, daily[temp_col], color='tab:red')
ax1.set_xlabel('Date')
ax1.set_ylabel('Temperature', color='tab:red')
ax2 = ax1.twinx()
ax2.bar(monthly_rain.index, monthly_rain.values, alpha=0.3, width=20, color='tab:blue')
ax2.set_ylabel('Monthly Rainfall', color='tab:blue')
fig.tight_layout()
fig.savefig(OUT_DIR / "combined_temp_rain.png")
plt.close()

print("Plots saved in outputs/")

df["month"] = df.index.month
monthly_stats = df.groupby("month").agg({
    temp_col: ["mean","min","max","std"],
    rain_col: ["sum","mean"],
    hum_col:  ["mean"]
})
monthly_stats.to_csv(OUT_DIR / "monthly_stats.csv")

def month_to_season(m):
    if m in [12,1,2]:
        return "Winter"
    if m in [3,4,5]:
        return "Spring"
    if m in [6,7,8]:
        return "Summer"
    return "Autumn"

df["season"] = df.index.month.map(month_to_season)
season_stats = df.groupby("season").agg({
    temp_col: ["mean","min","max"],
    rain_col: ["sum"],
    hum_col: ["mean"]
})
season_stats.to_csv(OUT_DIR / "season_stats.csv")
print("Grouping results saved (monthly_stats.csv, season_stats.csv)")

print("Cleaned CSV at:", CLEANED_CSV)

report_md = f"""
# Weather Data Visualizer Report

**Dataset:** `{RAW_CSV.name}`  
**Cleaned dataset:** `{CLEANED_CSV.name}`

## Key Statistics
- Date range: {df.index.min().date()} to {df.index.max().date()}
- Mean temperature (overall): {df[temp_col].mean():.2f}
- Max temperature (overall): {df[temp_col].max():.2f}
- Min temperature (overall): {df[temp_col].min():.2f}
- Total rainfall (overall): {df[rain_col].sum():.2f}

## Notable Trends
- Temperature trend plot saved as `outputs/temperature_trend_daily.png`
- Monthly rainfall totals saved as `outputs/monthly_rainfall_totals.png`
- Humidity vs temperature scatter saved as `outputs/humidity_vs_temperature.png`
- Combined temperature and monthly rain figure: `outputs/combined_temp_rain.png`

## Grouping Insights
- Monthly aggregate and seasonal aggregate CSVs were generated (`outputs/monthly_stats.csv`, `outputs/season_stats.csv`).

## Conclusions & Recommendations
- High rainfall months require planning for outdoor activities.
- Rising temperatures suggest the need for heat mitigation strategies.
"""

with open(REPORT_MD,"w") as f:
    f.write(textwrap.dedent(report_md).strip())

print("Report written to:", REPORT_MD)
print("All tasks completed. Check the outputs/ folder for CSVs, PNGs, and report.")
