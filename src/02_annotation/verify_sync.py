import os, glob
import pandas as pd

df = pd.read_excel("protokol_dataset_banjir_gabungan.xlsx", sheet_name="Videos")
meta = pd.read_csv("native_metadata.csv")

excel_y = set(df[df["include"].astype(str).str.strip().str.upper() == "Y"]["video_id"].str.strip())
trim_files = glob.glob("trimmed_raw/*.mp4")
trim_vids = set(os.path.basename(f).rsplit("_s", 1)[0] for f in trim_files)

missing_in_trim = sorted(excel_y - trim_vids)
extra_in_trim = sorted(trim_vids - excel_y)

print(f"Video unik [N3] di Excel (include=Y) : {len(excel_y)}")
print(f"Total file klip di trimmed_raw       : {len(trim_files)} (dari {len(trim_vids)} video unik)")

if missing_in_trim:
    print(f"[PERHATIAN] Ada {len(missing_in_trim)} video include=Y di Excel tapi belum ada potongannya di trimmed_raw:")
    print(" ", missing_in_trim)
if extra_in_trim:
    print(f"[PERHATIAN] Ada {len(extra_in_trim)} video di trimmed_raw tapi di Excel berstatus N:")
    print(" ", extra_in_trim)

if not missing_in_trim and not extra_in_trim:
    merged = pd.merge(pd.DataFrame({"video_id": list(excel_y)}), meta, on="video_id", how="inner")
    print("\n[OK] Excel dan trimmed_raw sudah 100% sinkron!")
    print(f"=== FINAL [N3]: {len(merged)} video ===")
    print(f"FPS Asli        -> Min: {merged['native_fps'].min()}, Median: {merged['native_fps'].median()}, Max: {merged['native_fps'].max()}")
    print(f"Short Side (px) -> Min: {merged['native_short_side_px'].min()}, Median: {merged['native_short_side_px'].median()}, Max: {merged['native_short_side_px'].max()}")
