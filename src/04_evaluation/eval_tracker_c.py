import os, time
import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

# ==========================================
# KONFIGURASI
# ==========================================
VIDEO_DIR = "clips_15fps"
ANN_PATH = "dataset_annotations_merged.csv"

clip_list = [
    "hsDfcSLprLs_s71.mp4",
    "56ipHpYnrMs_s28.mp4",
    "xTRF1_-uUYI_s157.mp4",
    "YXTFo68ihBM_s164.mp4",
    "haVwwk6nq9o_s68.mp4",
]

ann = pd.read_csv(ANN_PATH)
ann["clip_id"] = ann["clip_filename"].astype(str).str.replace(r"\.mp4$", "", regex=True)
ann["local_frame"] = ann["local_frame"].astype(int)
ann["label"] = ann["label"].astype(str).str.strip().str.lower()

COCO_TO_DS = {
    0: "person",
    1: "vehicle", 2: "vehicle", 3: "vehicle", 5: "vehicle", 7: "vehicle",
}

def iou_matrix(gt_boxes, pr_boxes):
    if len(gt_boxes) == 0 or len(pr_boxes) == 0:
        return np.zeros((len(gt_boxes), len(pr_boxes)))
    g = np.array(gt_boxes)
    p = np.array(pr_boxes)
    x1 = np.maximum(g[:, None, 0], p[None, :, 0])
    y1 = np.maximum(g[:, None, 1], p[None, :, 1])
    x2 = np.minimum(g[:, None, 2], p[None, :, 2])
    y2 = np.minimum(g[:, None, 3], p[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    ag = np.maximum(0, g[:, 2] - g[:, 0]) * np.maximum(0, g[:, 3] - g[:, 1])
    ap = np.maximum(0, p[:, 2] - p[:, 0]) * np.maximum(0, p[:, 3] - p[:, 1])
    return inter / (ag[:, None] + ap[None, :] - inter + 1e-6)

model = YOLO("yolo11n.pt")

total_gt_objs = 0
total_pr_objs = 0
total_idtp = 0
total_id_switches = 0
IOU_THRESH = 0.50

print(f"Menjalankan evaluasi Tracker (YOLO11n + ByteTrack) pada {len(clip_list)} klip...", flush=True)

for idx, cname in enumerate(clip_list, 1):
    cid = cname.replace(".mp4", "")
    vpath = os.path.join(VIDEO_DIR, cname)
    cap = cv2.VideoCapture(vpath)
    sub_gt = ann[(ann["clip_id"] == cid) & (ann["label"].isin(["person", "vehicle"]))]
    n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[{idx}/{len(clip_list)}] Tracking {cname} (~{n_fr} frames)...", flush=True)
    t_clip = time.perf_counter()

    # Simpan riwayat matching per klip untuk hitung ID Switches & IDF1
    last_match = {}          # gt_track_id -> pred_track_id terakhir
    id_counts = {}           # (gt_track_id, pred_track_id) -> jumlah frame cocok
    gt_len = {}              # gt_track_id -> total frame muncul
    pr_len = {}              # pred_track_id -> total frame muncul

    # Reset state tracker di awal tiap klip
    model.predictor = None
    f_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        # Ground truth person & vehicle pada frame ini
        f_gt = sub_gt[sub_gt["local_frame"] == f_idx]
        gt_ids = f_gt["track_id"].astype(int).tolist()
        gt_boxes = f_gt[["xtl", "ytl", "xbr", "ybr"]].values.tolist()
        for gid in gt_ids:
            gt_len[gid] = gt_len.get(gid, 0) + 1
        total_gt_objs += len(gt_ids)

        # Prediksi tracking ByteTrack
        res = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        pr_ids, pr_boxes = [], []
        if res.boxes is not None and res.boxes.id is not None:
            for b, tid in zip(res.boxes, res.boxes.id.int().cpu().tolist()):
                cls_id = int(b.cls[0])
                if cls_id in COCO_TO_DS:
                    pr_ids.append(tid)
                    pr_boxes.append(b.xyxy[0].cpu().numpy().tolist())
                    pr_len[tid] = pr_len.get(tid, 0) + 1
        total_pr_objs += len(pr_ids)

        # Hungarian matching (IoU >= 0.5)
        if len(gt_ids) > 0 and len(pr_ids) > 0:
            sim = iou_matrix(gt_boxes, pr_boxes)
            row_ind, col_ind = linear_sum_assignment(-sim)
            for r, c in zip(row_ind, col_ind):
                if sim[r, c] >= IOU_THRESH:
                    gid, pid = gt_ids[r], pr_ids[c]
                    id_counts[(gid, pid)] = id_counts.get((gid, pid), 0) + 1
                    if gid in last_match and last_match[gid] != pid:
                        total_id_switches += 1
                    last_match[gid] = pid

        f_idx += 1

    cap.release()

    # Hitung IDTP per klip via global Hungarian matching antar track ID
    u_g = sorted(gt_len.keys())
    u_p = sorted(pr_len.keys())
    if u_g and u_p:
        mat = np.zeros((len(u_g), len(u_p)))
        for i, gid in enumerate(u_g):
            for j, pid in enumerate(u_p):
                mat[i, j] = id_counts.get((gid, pid), 0)
        ri, ci = linear_sum_assignment(-mat)
        clip_idtp = sum(mat[r, c] for r, c in zip(ri, ci))
        total_idtp += clip_idtp

    print(f"    -> Selesai ({f_idx} frames dalam {time.perf_counter() - t_clip:.1f} detik)", flush=True)

idf1 = (2 * total_idtp) / max(total_gt_objs + total_pr_objs, 1)

print("\n=== TABLE IV: TRACKER QUALITY (YOLO11n + ByteTrack, Top 5 Clips) ===")
print(f"IDF1        : {idf1:.4f} ({idf1*100:.2f}%)")
print(f"ID switches : {total_id_switches}")
print(f"Total GT / Pred boxes : {total_gt_objs} / {total_pr_objs}")