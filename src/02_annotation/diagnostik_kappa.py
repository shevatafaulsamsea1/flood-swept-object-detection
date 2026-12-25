import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score

CSV_PATH = r"D:\dataset_banjir\dataset_annotations_merged.csv"
IOU_THRESHOLD = 0.5  # Minimal 50% tumpang tindih kotak dianggap objek yang sama

df = pd.read_csv(CSV_PATH)
b12 = df[df["batch"].isin(["Batch_1", "Batch_2"])]
b3 = df[df["batch"] == "Batch_3_Kappa"]

overlap_clips = sorted(set(b12["clip_filename"]).intersection(set(b3["clip_filename"])))

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0.0, xB - xA)
    inter_h = max(0.0, yB - yA)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter_area / float(areaA + areaB - inter_area)

matched_rows = []

for clip in overlap_clips:
    sub12 = b12[b12["clip_filename"] == clip]
    sub3 = b3[b3["clip_filename"] == clip]
    common_frames = sorted(set(sub12["local_frame"]).intersection(set(sub3["local_frame"])))

    for f in common_frames:
        f12 = sub12[sub12["local_frame"] == f]
        f3 = sub3[sub3["local_frame"] == f]

        # Cocokkan hanya antar objek dengan label yang sama
        for lbl in set(f12["label"]).intersection(set(f3["label"])):
            rows12 = f12[f12["label"] == lbl].to_dict("records")
            rows3 = f3[f3["label"] == lbl].to_dict("records")

            candidates = []
            for i, r1 in enumerate(rows12):
                box1 = (r1["xtl"], r1["ytl"], r1["xbr"], r1["ybr"])
                for j, r2 in enumerate(rows3):
                    box2 = (r2["xtl"], r2["ytl"], r2["xbr"], r2["ybr"])
                    iou = compute_iou(box1, box2)
                    if iou >= IOU_THRESHOLD:
                        candidates.append((iou, i, j))

            # Greedy matching dari IoU tertinggi
            candidates.sort(reverse=True, key=lambda x: x[0])
            used_i, used_j = set(), set()
            for iou, i, j in candidates:
                if i not in used_i and j not in used_j:
                    used_i.add(i)
                    used_j.add(j)
                    matched_rows.append({
                        "clip_filename": clip,
                        "local_frame": f,
                        "label": lbl,
                        "iou": iou,
                        "state_b12": rows12[i]["state"],
                        "state_b3": rows3[j]["state"],
                    })

m = pd.DataFrame(matched_rows)
print(f"Total objek yang berhasil dicocokkan (IoU >= {IOU_THRESHOLD}): {len(m):,}")

if len(m) > 0:
    k_all = cohen_kappa_score(m["state_b12"], m["state_b3"])
    print(f"\n=== Cohen's Kappa Berbasis IoU (Keseluruhan) : {k_all:.4f} ===")

    print("\n=== Cohen's Kappa per Label (IoU) ===")
    for lbl in sorted(m["label"].unique()):
        sub = m[m["label"] == lbl]
        k = cohen_kappa_score(sub["state_b12"], sub["state_b3"])
        print(f"  - {lbl:16s}: {k:.4f} (n={len(sub):,})")

    print("\n=== Confusion Matrix (Baris = Batch_1/2 | Kolom = Batch_3_Kappa) ===")
    print(pd.crosstab(m["state_b12"], m["state_b3"], margins=True))

    print("\n=== Confusion Matrix khusus PERSON ===")
    mp = m[m["label"] == "person"]
    if not mp.empty:
        print(pd.crosstab(mp["state_b12"], mp["state_b3"], margins=True))