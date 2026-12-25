import pandas as pd

excel_path = "protokol_dataset_banjir_gabungan.xlsx"
all_sheets = pd.read_excel(excel_path, sheet_name=None)
df_videos = all_sheets["Videos"].copy()
df_clips = pd.read_csv("final_clips_summary.csv")

# Cek apakah kolom event_id di sheet Videos sudah ada isinya
existing_evt = df_videos["event_id"].dropna().astype(str).str.strip()
existing_evt = existing_evt[~existing_evt.isin(["", "nan", "None"])]
print(f"Jumlah video di sheet Videos yang sudah punya event_id manual: {len(existing_evt)}")

# Gabungkan kembali menggunakan event_id bawaan sheet Videos jika ada, jika kosong pakai hasil group_events.py
df_auto = pd.read_csv("clips_with_events.csv")[["video_id", "event_id"]].drop_duplicates().rename(columns={"event_id": "auto_event_id"})
v_sub = df_videos[df_videos["video_id"].isin(df_clips["video_id"])].merge(df_auto, on="video_id", how="left")

v_sub["final_event_id"] = v_sub["event_id"].fillna(v_sub["auto_event_id"])
v_sub.loc[v_sub["final_event_id"].astype(str).str.strip().isin(["", "nan", "None"]), "final_event_id"] = v_sub["auto_event_id"]

cols = ["video_id", "final_event_id"] + [c for c in ["platform", "url_or_id", "location", "upload_date", "permission", "has_swept"] if c in v_sub.columns]
df_clips_final = df_clips.merge(v_sub[cols], on="video_id", how="left").rename(columns={"final_event_id": "event_id"})

df_clips_final.to_csv("clips_with_events.csv", index=False)
all_sheets["Clips"] = df_clips_final

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    for sname, sdf in all_sheets.items():
        sdf.to_excel(writer, sheet_name=sname, index=False)

print(f"Total Flood Events [E] final : {df_clips_final['event_id'].nunique()}")
print(f"Total Source Videos [N3]     : {df_clips_final['video_id'].nunique()}")
print(f"Total Final Clips [V]        : {len(df_clips_final)}")
print("[OK] Sheet 'Clips' siap untuk tahap anotasi CVAT!")
