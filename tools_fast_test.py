import pandas as pd
df = pd.read_csv('data/raw/baostock_5m/sh_600000_5m.csv')
print("Total rows:", len(df))
df["date"] = pd.to_datetime(df["date"])
dates = df["date"].dt.date.unique()
d1, d2 = df[df["date"].dt.date == dates[0]]["close"].iloc[-1], df[df["date"].dt.date == dates[1]]["close"].iloc[-1]
print(f"return: {(d2 / d1) - 1.0}")
print(df["close"].head())
