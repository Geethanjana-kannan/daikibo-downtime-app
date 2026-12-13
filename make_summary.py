import json
import pandas as pd
from analysis import build_tables

with open("daikibo-telemetry-data.json", "rb") as f:
    df = pd.json_normalize(json.load(f))

devices, temps, trend = build_tables(df)
devices.to_csv("device_summary.csv", index=False)
temps.to_csv("temp_summary.csv", index=False)
trend.to_csv("trend_summary.csv", index=False)

print(devices.head())
print("Devices:", len(devices), "| Temp rows:", len(temps), "| Trend rows:", len(trend))
print("Saved device_summary.csv, temp_summary.csv, trend_summary.csv")