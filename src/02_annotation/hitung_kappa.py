import pandas as pd
from sklearn.metrics import cohen_kappa_score

CSV_PATH = r"D:\dataset_banjir\dataset_annotations_merged.csv"
df = pd.read_csv(CSV_PATH)

# Pisahkan dataset utama (Batch_1 & Batch_2) dengan Batch_3_Kappa
b12 = df[df["batch"].isin(["Batch_1", "Batch_2"])]
b3 = df[df["batch"] == "Batch_3_Kappa"]

clips_b12 = set(b12["clip_filename"].unique())
clips_b3 = set(b3["clip_filename"].unique())
overlap_clips = sorted(clips_b12.intersection(clips_b3))

print(f"Jumlah klip unik di Batch_1 & Batch_2 : {len(clips_b12)}")
print(f"Jumlah klip unik di Batch_3_Kappa     : {len(clips_b3)}")
print(f"Jumlah klip yang SAMA (overlap)       : {len(overlap_clips)}")

if len(overlap_clips) == 0:
    print("\n[INFO] Ternyata tidak ada clip_filename yang sama persis antara Batch_1/2 dan Batch_3_Kappa.")
else:
    print("\nContoh klip overlap:", overlap_clips[:5])

    # Cocokkan berdasarkan clip_filename, local_frame, dan label
    # (gunakan state dominan / pertama jika ada >1 box di frame yang sama)
    g12 = (
        b12[b12["clip_filename"].isin(overlap_clips)]
        .groupby(["clip_filename", "local_frame", "label"])["state"]
        .agg(lambda s: s.mode().iloc[0])
        .reset_index()
        .rename(columns={"state": "state_b12"})
    )
    g3 = (
        b3[b3["clip_filename"].isin(overlap_clips)]
        .groupby(["clip_filename", "local_frame", "label"])["state"]
        .agg(lambda s: s.mode().iloc[0])
        .reset_index()
        .rename(columns={"state": "state_b3"})
    )

    merged = pd.merge(g12, g3, on=["clip_filename", "local_frame", "label"], how="inner")
    print(f"Total pasangan (clip, frame, label) yang cocok: {len(merged):,}")

    if len(merged) > 0:
        kappa_all = cohen_kappa_score(merged["state_b12"], merged["state_b3"])
        print(f"\n=== Cohen's Kappa Keseluruhan : {kappa_all:.4f} ===")

        print("\n=== Cohen's Kappa per Label ===")
        for lbl in sorted(merged["label"].unique()):
            sub = merged[merged["label"] == lbl]
            k = cohen_kappa_score(sub["state_b12"], sub["state_b3"])
            print(f"  - {lbl:16s}: {k:.4f} (n={len(sub):,})")