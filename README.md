# Visa and Mastercard pair trade

Pair trade on Visa (V) and Mastercard (MA) using one-minute bid and ask quotes from WRDS TAQ.

The hedge ratio is set on January to June 2024 and the backtest runs on July 2024 to January 2025. Each minute I compute the z-score of ln(MA) - 0.76 ln(V) against the previous 30 minutes. I enter when it goes past 2 or -2 and exit when it is back within 0.5, or at the close.

## Results

| July 2024 to January 2025 | Mid-quote | Bid and ask |
|---|---|---|
| Trades | 1,809 | 1,809 |
| Win rate | 72% | 15% |
| Average per trade | 1.7 bps | -6.6 bps |
| Total P&L | $31,021 | -$119,074 |

The gap between the two stocks does close, but the bid-ask spread costs more than the trade earns.

## How to run

```
pip install numpy pandas matplotlib wrds
python download.py
python make_minutes.py
python backtest.py
```

`download.py` needs a WRDS account with TAQ access and takes over an hour. The data is not included here because it is licensed by WRDS.
