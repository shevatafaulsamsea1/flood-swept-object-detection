import os
import pandas as pd

BASE_DIR = r"D:\dataset_banjir"
CSV_PATH = os.path.join(BASE_DIR, "dataset_annotations_merged.csv")
FRAME_MAP_PATH = os.path.join(BASE_DIR, "cvat_merged_frame_map.xlsx")
NATIVE_META_PATH = os.path.join(BASE_DIR, "native_metadata.xlsx")

df = pd.read_csv(CSV_PATH)

# Gunakan Batch_1 & Batch_2 saja agar 23 klip overlap di Batch_3_Kappa tidak double-count
main_df = df[df["batch"].isin(["Batch_1", "Batch_2"])].copy()

# Buat ID unik per track: (batch, clip_filename, track_id)
main_df["unique_track_id"] = (
    main_df["batch"].astype(str) + "|" +
    main_df["clip_filename"].astype(str) + "|" +
    main_df["track_id"].astype(str)
)

print("=== 1. RINGKASAN KLIP & BOUNDING BOX (Batch_1 + Batch_2) ===")
n_clips = main_df["clip_filename"].nunique()
print(f"Total klip unik       : {n_clips}")
print(f"Total bounding box    : {len(main_df):,}")

# Cek total frame & estimasi durasi dari cvat_merged_frame_map.xlsx (asumsi resampled f=15 fps)
if os.path.exists(FRAME_MAP_PATH):
    fmap = pd.read_excel(FRAME_MAP_PATH)
    fmap_main = fmap[fmap["batch"].isin(["Batch_1", "Batch_2"])].drop_duplicates(subset=["clip_filename"])
    total_frames = fmap_main["num_frames"].sum()
    print(f"Total frame (map)     : {total_frames:,}")
    print(f"Estimasi durasi @15fps: {total_frames / 15 / 3600:.2f} jam ({total_frames / 15 / 60:.1f} menit)")

# 2. Statistik per Track Unik
print("\n=== 2. JUMLAH TRACK UNIK PER KELAS & STATE (MAYORITAS) ===")
track_label = main_df.groupby("unique_track_id")["label"].agg(lambda s: s.mode().iloc[0])
track_state = main_df.groupby("unique_track_id")["state"].agg(lambda s: s.mode().iloc[0])
tracks_df = pd.DataFrame({"label": track_label, "state": track_state})

print(f"Total track unik: {len(tracks_df):,}")
print("\nPer Kelas (label):")
print(tracks_df["label"].value_counts())
print("\nPer State (mayoritas frame per track):")
print(tracks_df["state"].value_counts())

# 3. Track dengan Perubahan State (state change, mengabaikan 'uncertain')
valid_states = main_df[main_df["state"] != "uncertain"]
n_states_per_track = valid_states.groupby("unique_track_id")["state"].nunique()
n_state_change = (n_states_per_track > 1).sum()
print(f"\n=== 3. TRACK DENGAN PERUBAHAN STATE ===")
print(f"Jumlah track berubah state (>1 state valid): {n_state_change:,} ({n_state_change/len(tracks_df)*100:.2f}%)")

# 4. Persentase Segmen / Frame 'uncertain' (keseluruhan & per kelas)
print("\n=== 4. PERSENTASE 'UNCERTAIN' (PER FRAME/BOX) ===")
total_unc = (main_df["state"] == "uncertain").sum()
print(f"Keseluruhan: {total_unc:,} / {len(main_df):,} ({total_unc/len(main_df)*100:.2f}%)")
for lbl in sorted(main_df["label"].unique()):
    sub = main_df[main_df["label"] == lbl]
    u = (sub["state"] == "uncertain").sum()
    print(f"  - {lbl:16s}: {u:,} / {len(sub):,} ({u/len(sub)*100:.2f}%)")

# 5. Native fps & resolusi (jika file native_metadata.xlsx tersedia)
if os.path.exists(NATIVE_META_PATH):
    print("\n=== 5. NATIVE METADATA (FPS & RESOLUSI) ===")
    nm = pd.read_excel(NATIVE_META_PATH)
    print("Kolom tersedia:", list(nm.columns))
    print(nm.describe().T[["min", "50%", "max"]])
else:
    print("\n[INFO] File native_metadata.xlsx tidak ditemukan; lewati statistik fps/resolusi asli.")