import glob
import numpy as np
import pandas as pd

half_days = ["2024-07-03", "2024-11-29", "2024-12-24"]

quotes = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("data/raw/*.csv"))])
quotes["date"] = quotes["date"].astype(str).str[:10]

result = []
for (date, sym), q in quotes.groupby(["date", "sym"]):
    close = 780 if date in half_days else 960
    minutes = range(571, close + 1)

    bid = q.pivot(index="minute", columns="ex", values="bid").reindex(minutes)
    ask = q.pivot(index="minute", columns="ex", values="ask").reindex(minutes)

    bid = bid.replace(0, -np.inf).ffill()
    ask = ask.replace(0, np.inf).ffill()

    best = pd.DataFrame({"bid": bid.max(axis=1), "ask": ask.min(axis=1)})
    best = best.replace([np.inf, -np.inf], np.nan).reset_index()
    best["date"] = date
    best["sym"] = sym
    result.append(best)

result = pd.concat(result)[["date", "minute", "sym", "bid", "ask"]]
result.to_csv("data/minutes.csv", index=False)
print(result["date"].nunique(), "days,", len(result), "rows")
