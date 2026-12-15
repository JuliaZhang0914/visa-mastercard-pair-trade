import os
import pandas as pd
import wrds

os.makedirs("data/raw", exist_ok=True)
db = wrds.Connection()
counts = []

for day in pd.date_range("2024-01-02", "2025-01-31", freq="B"):
    ymd = day.strftime("%Y%m%d")
    path = f"data/raw/{ymd}.csv"
    if os.path.exists(path):
        continue

    table = f"taqm_{day.year}.cqm_{ymd}"
    where = """sym_root in ('V', 'MA') and coalesce(sym_suffix, '') = ''
               and time_m >= '09:30:00' and time_m < '16:00:00'"""
    minute = "floor(extract(epoch from time_m) / 60) + 1"

    try:
        df = db.raw_sql(f"""
            select distinct on (sym_root, ex, ({minute}))
                   date, sym_root as sym, ex, ({minute})::int as minute, bid, ask
            from {table}
            where {where} and qu_cond = 'R' and coalesce(qu_cancel, '') <> 'B'
            order by sym_root, ex, ({minute}), time_m desc, qu_seqnum desc""")
        n = db.raw_sql(f"select sym_root as sym, count(*) as quotes from {table} where {where} group by sym_root")
    except Exception as e:
        print(ymd, "skipped (holiday?)", str(e)[:80])
        continue

    df.to_csv(path, index=False)
    n["date"] = ymd
    counts.append(n)
    print(ymd, len(df), "rows")

if counts:
    pd.concat(counts).to_csv("data/quote_counts.csv", index=False)
