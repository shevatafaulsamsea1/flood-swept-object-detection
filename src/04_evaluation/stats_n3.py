import pandas as pd

df = pd.read_excel("protokol_dataset_banjir_gabungan.xlsx", sheet_name="Videos")
meta = pd.read_csv("native_metadata.csv")

uniq = df[df["include"].astype(str).str.strip().str.upper() == "Y"].copy()
merged = pd.merge(uniq[["video_id"]], meta, on="video_id", how="inner")

print(f"=== TOTAL VIDEO UNIK [N3]: {len(merged)} ===")
print(f"FPS Asli        -> Min: {merged['native_fps'].min()}, Median: {merged['native_fps'].median()}, Max: {merged['native_fps'].max()}")
print(f"Short Side (px) -> Min: {merged['native_short_side_px'].min()}, Median: {merged['native_short_side_px'].median()}, Max: {merged['native_short_side_px'].max()}")
