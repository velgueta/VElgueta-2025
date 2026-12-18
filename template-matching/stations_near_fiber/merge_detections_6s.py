import os
import glob
import pandas as pd

TOL_SEC = 6
IN_DIR = os.getcwd()
OUT_CSV = os.path.join(IN_DIR, "station_TM_MAD15_deduplicated_6s.csv")

files = sorted(glob.glob(os.path.join(IN_DIR, "*_detections_MAD15.csv")))

if not files:
    raise FileNotFoundError(f"No *_detections_MAD15.csv files found in {IN_DIR}")

dfs = []
for f in files:
    df = pd.read_csv(f)


    if "time_utc" not in df.columns or "cc" not in df.columns:
        raise KeyError(f"{f} does not have expected columns ['time_utc','cc']. Found: {list(df.columns)}")

    df["event_time_utc"] = pd.to_datetime(df["time_utc"], errors="coerce", utc=True)
    df = df.dropna(subset=["event_time_utc"]).copy()


    base = os.path.basename(f)
    template_id = base.replace("_detections_MAD15.csv", "")

    df["template_id"] = template_id
    df["source_csv"] = base
    df["time"] = df["event_time_utc"]

    dfs.append(df[["event_time_utc", "cc", "template_id", "source_csv", "time"]])


df_all = pd.concat(dfs, ignore_index=True)
df_all["cc"] = pd.to_numeric(df_all["cc"], errors="coerce")
df_all = df_all.dropna(subset=["cc"]).sort_values("event_time_utc").reset_index(drop=True)

print("Total detections before dedup:", len(df_all))





kept_rows = []
current_group = [0]

times = df_all["event_time_utc"].to_numpy()

for i in range(1, len(df_all)):
    dt = (times[i] - times[i-1]) / pd.Timedelta(seconds=1)

    if dt <= TOL_SEC:
        current_group.append(i)
    else:
        group_df = df_all.iloc[current_group]
        best_idx = group_df["cc"].idxmax()
        kept_rows.append(best_idx)
        current_group = [i]


if current_group:
    group_df = df_all.iloc[current_group]
    best_idx = group_df["cc"].idxmax()
    kept_rows.append(best_idx)

df_out = df_all.loc[kept_rows].copy().sort_values("event_time_utc").reset_index(drop=True)


df_out["event_time_utc"] = df_out["event_time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
df_out["time"] = df_out["time"].dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")

df_out.to_csv(OUT_CSV, index=False)

print("Total detections after dedup:", len(df_out))
print("Saved:", OUT_CSV)
print("\nFirst rows:")
print(df_out.head(10).to_string(index=False))
