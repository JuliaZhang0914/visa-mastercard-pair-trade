import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SPLIT = "2024-07-01"
SIZE = 100000
WINDOW = 30
ENTRY = 2
EXIT = 0.5

os.makedirs("output", exist_ok=True)


raw = pd.read_csv("data/minutes.csv")
raw.loc[raw["ask"] <= raw["bid"], ["bid", "ask"]] = np.nan
df = raw.pivot(index=["date", "minute"], columns="sym", values=["bid", "ask"])
df.columns = [f"{sym}_{side}" for side, sym in df.columns]
df = df.groupby("date").ffill().dropna().reset_index()
df["MA"] = (df["MA_bid"] + df["MA_ask"]) / 2
df["V"] = (df["V_bid"] + df["V_ask"]) / 2

learn = df[df["date"] < SPLIT]
test = df[df["date"] >= SPLIT]
print("learn:", learn["date"].nunique(), "days, test:", test["date"].nunique(), "days")


def get_returns(data, step):
    d = data[(data["minute"] - 570) % step == 0]
    r = np.log(d[["MA", "V"]]).groupby(d["date"]).diff()
    r["date"] = d["date"]
    return r.dropna()


def get_beta(r):
    return r["MA"].corr(r["V"]) * r["MA"].std() / r["V"].std()


def add_zscore(data, beta, window=WINDOW):
    data = data.copy()
    data["beta"] = beta
    data["spread"] = np.log(data["MA"]) - data["beta"] * np.log(data["V"])
    g = data.groupby("date")["spread"]
    mean = g.transform(lambda s: s.shift(1).rolling(window).mean())
    std = g.transform(lambda s: s.shift(1).rolling(window).std())
    data["z"] = (data["spread"] - mean) / std
    data["next_change"] = g.shift(-1) - data["spread"]
    return data


def backtest(data, entry=ENTRY, delay=0, costs=True):
    trades = []
    for date, day in data.groupby("date"):
        day = day.reset_index(drop=True)
        z = day["z"].values
        n = len(day)
        pos = 0
        for i in range(n):
            if pos == 0:
                if abs(z[i]) > entry and i + delay < n - 1:
                    pos = -1 if z[i] > 0 else 1
                    start = i + delay
            elif i > start and (abs(z[i]) < EXIT or i == n - 1):
                a = day.loc[start]
                b = day.loc[min(i + delay, n - 1)]
                if not costs:
                    ma = b["MA"] / a["MA"] - 1
                    v = b["V"] / a["V"] - 1
                elif pos == 1:
                    ma = b["MA_bid"] / a["MA_ask"] - 1
                    v = b["V_ask"] / a["V_bid"] - 1
                else:
                    ma = b["MA_ask"] / a["MA_bid"] - 1
                    v = b["V_bid"] / a["V_ask"] - 1
                pnl = pos * SIZE * (ma - a["beta"] * v)
                trades.append([date, a["minute"], b["minute"], pos, pnl])
                pos = 0
    return pd.DataFrame(trades, columns=["date", "entry", "exit", "side", "pnl"])


def bps(trades):
    return trades["pnl"].mean() / SIZE * 10000


def daily_pnl(trades, data):
    return trades.groupby("date")["pnl"].sum().reindex(data["date"].unique(), fill_value=0)


def show(name, trades, data):
    pnl = trades["pnl"]
    daily = daily_pnl(trades, data)
    total = daily.cumsum()
    print(f"\n{name}")
    print(f"  trades         {len(trades)}")
    print(f"  win rate       {(pnl > 0).mean():.1%}")
    print(f"  avg per trade  {bps(trades):.2f} bps")
    print(f"  total          {pnl.sum():.0f}")
    print(f"  sharpe         {daily.mean() / daily.std() * np.sqrt(252):.2f}")
    print(f"  profit factor  {pnl[pnl > 0].sum() / -pnl[pnl < 0].sum():.2f}")
    print(f"  max drawdown   {(total - total.cummax()).min():.0f}")
    print(f"  avg minutes    {(trades['exit'] - trades['entry']).mean():.1f}")


r5 = get_returns(learn, 5)
beta = round(get_beta(r5), 2)
print(f"\n5-min correlation {r5['MA'].corr(r5['V']):.2f}, hedge ratio {beta}")

learn = add_zscore(learn, beta)
z = learn.dropna()
corr = z["z"].corr(z["next_change"])
t = corr * np.sqrt((len(z) - 2) / (1 - corr ** 2))
by_day = z.groupby("date")[["z", "next_change"]].apply(lambda d: d["z"].corr(d["next_change"]))
print(f"z vs next change: corr {corr:.3f}, t {t:.1f}, negative on {(by_day < 0).sum()} of {len(by_day)} days")

labels = ["< -2", "-2 to -1", "-1 to 0", "0 to 1", "1 to 2", "> 2"]
groups = pd.cut(z["z"], [-np.inf, -2, -1, 0, 1, 2, np.inf], labels=labels)
buckets = z.groupby(groups, observed=True)["next_change"].mean() * 10000
print(buckets.round(2))


test = add_zscore(test, beta)
mid = backtest(test, costs=False)
real = backtest(test)
late = backtest(test, delay=1)
show("Mid-quote", mid, test)
show("Bid and ask", real, test)
show("Bid and ask, 1 min delay", late, test)
print(f"\ncost per round trip {bps(mid) - bps(real):.1f} bps")

mid.to_csv("output/trades_mid.csv", index=False)
real.to_csv("output/trades_bidask.csv", index=False)


print("\nwindow  entry  trades   mid  bid/ask")
for window in [15, 30, 60]:
    d = add_zscore(test, beta, window)
    for entry in [1.5, 2, 2.5, 3]:
        a = backtest(d, entry, costs=False)
        b = backtest(d, entry)
        print(f"{window:6} {entry:6} {len(a):7} {bps(a):5.2f} {bps(b):8.2f}")

r_all = get_returns(df, 5)
days = list(df["date"].unique())
rolling = {}
for d in test["date"].unique():
    i = days.index(d)
    rolling[d] = get_beta(r_all[r_all["date"].isin(days[i - 20:i])])
d = add_zscore(test, test["date"].map(rolling))
print(f"\nrolling hedge ratio: mid {bps(backtest(d, costs=False)):.2f} bps, bid/ask {bps(backtest(d)):.2f} bps")


plt.figure(figsize=(6, 5))
plt.scatter(r5["V"] * 10000, r5["MA"] * 10000, s=4, alpha=0.3)
x = np.array([-35, 35])
plt.plot(x, beta * x, color="black")
plt.xlim(-35, 35)
plt.ylim(-35, 35)
plt.xlabel("Visa 5-min return (bps)")
plt.ylabel("Mastercard 5-min return (bps)")
plt.savefig("output/scatter.png", dpi=150, bbox_inches="tight")

plt.figure(figsize=(7, 4))
plt.bar(labels, buckets)
plt.axhline(0, color="black", lw=0.8)
plt.xlabel("z-score")
plt.ylabel("Spread change next minute (bps)")
plt.savefig("output/zscore.png", dpi=150, bbox_inches="tight")

plt.figure(figsize=(7, 4))
for name, trades in [("Mid-quote", mid), ("Bid and ask", real)]:
    total = daily_pnl(trades, test).cumsum()
    plt.plot(pd.to_datetime(total.index), total, label=name)
plt.axhline(0, color="black", lw=0.8)
plt.ylabel("Cumulative P&L ($)")
plt.legend()
plt.savefig("output/pnl.png", dpi=150, bbox_inches="tight")
