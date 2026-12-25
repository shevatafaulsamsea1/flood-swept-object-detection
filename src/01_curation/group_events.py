import shutil
import pandas as pd

excel_path = "protokol_dataset_banjir_gabungan.xlsx"
shutil.copy2(excel_path, "protokol_dataset_banjir_gabungan_backup.xlsx")

df_clips = pd.read_csv("final_clips_summary.csv")
all_sheets = pd.read_excel(excel_path, sheet_name=None)
df_videos = all_sheets["Videos"].copy()

print("Kolom tersedia di sheet Videos:", list(df_videos.columns))

# Deteksi otomatis kolom lokasi dan tanggal
loc_candidates = [c for c in df_videos.columns if any(k in c.lower() for k in ["loc", "kota", "kab", "regency", "wilayah", "place"])]
date_candidates = [c for c in df_videos.columns if any(k in c.lower() for k in ["event_date", "date", "tanggal", "upload"])]

loc_col = loc_candidates[0] if loc_candidates else None
date_col = date_candidates[0] if date_candidates else None
print(f"Kolom terdeteksi -> Lokasi: '{loc_col}' | Tanggal: '{date_col}'")

# Filter hanya 140 video yang lolos ke final_clips_summary.csv
valid_vids = set(df_clips["video_id"])
v_sub = df_videos[df_videos["video_id"].isin(valid_vids)].copy()

# Bersihkan string lokasi & parsing tanggal
v_sub["_loc_clean"] = v_sub[loc_col].fillna("UNKNOWN").astype(str).str.strip().str.lower() if loc_col else "unknown"
v_sub["_date_clean"] = pd.to_datetime(v_sub[date_col], errors="coerce") if date_col else pd.NaT

missing_loc = (v_sub["_loc_clean"].isin(["", "nan", "none", "unknown"])).sum()
missing_date = v_sub["_date_clean"].isna().sum()
print(f"Cek kelengkapan (dari {len(v_sub)} video) -> Lokasi kosong: {missing_loc} | Tanggal kosong/invalid: {missing_date}")

# Algoritma pengelompokan event_id: lokasi sama & selisih <= 7 hari
v_sub = v_sub.sort_values(["_loc_clean", "_date_clean", "video_id"]).reset_index(drop=True)
event_ids = []
event_counter = 0
prev_loc = None
event_start_date = None

for _, row in v_sub.iterrows():
    loc = row["_loc_clean"]
    dt = row["_date_clean"]
    if loc == "unknown" or pd.isna(dt):
        event_counter += 1
        event_ids.append(f"EVT_{event_counter:03d}")
        prev_loc = None
        event_start_date = None
    else:
        if loc == prev_loc and event_start_date is not None and (dt - event_start_date).days <= 7:
            event_ids.append(f"EVT_{event_counter:03d}")
        else:
            event_counter += 1
            event_ids.append(f"EVT_{event_counter:03d}")
            prev_loc = loc
            event_start_date = dt

v_sub["event_id"] = event_ids

# Gabungkan event_id & metadata relevan ke df_clips (159 klip)
keep_cols = ["video_id", "event_id"]
if loc_col: keep_cols.append(loc_col)
if date_col: keep_cols.append(date_col)
for extra in ["platform", "source_url", "permission_status"]:
    if extra in v_sub.columns and extra not in keep_cols:
        keep_cols.append(extra)

df_clips_out = df_clips.merge(v_sub[keep_cols], on="video_id", how="left")
df_clips_out.to_csv("clips_with_events.csv", index=False)

all_sheets["Clips"] = df_clips_out
with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    for sname, sdf in all_sheets.items():
        sdf.to_excel(writer, sheet_name=sname, index=False)

print(f"\n=== HASIL PENGELOMPOKAN EVENT ===")
print(f"Total Flood Events [E]    : {df_clips_out['event_id'].nunique()}")
print(f"Total Source Videos [N3]  : {df_clips_out['video_id'].nunique()}")
print(f"Total Final Clips [V]     : {len(df_clips_out)}")
print("\nTop 10 Event dengan klip terbanyak:")
print(df_clips_out.groupby(["event_id"] + ([loc_col] if loc_col else [])).agg(
    videos=("video_id", "nunique"),
    clips=("clip_id", "count")
).sort_values("clips", ascending=False).head(10).to_string())
print("\n[SELESAI] Sheet 'Clips' di Excel dan clips_with_events.csv berhasil diperbarui!")
