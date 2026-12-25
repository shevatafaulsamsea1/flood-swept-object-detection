import os, time
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# ==========================================
# KONFIGURASI
# ==========================================
VIDEO_DIR = "clips_15fps"
ANN_PATH = "dataset_annotations_merged.csv"

# 5 klip terbaik dengan jumlah person & vehicle paling banyak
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

def box_iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
    return inter / (a1 + a2 - inter + 1e-6)

def compute_ap(preds, gts, iou_thresh=0.5):
    if len(gts) == 0 or len(preds) == 0:
        return 0.0
    preds = sorted(preds, key=lambda x: -x[0])
    matched = {k: [False]*len(v) for k, v in gts.items()}
    total_gt = sum(len(v) for v in gts.values())
    tp, fp = np.zeros(len(preds)), np.zeros(len(preds))

    for i, (conf, cid, fr, pbox) in enumerate(preds):
        gt_boxes = gts.get((cid, fr), [])
        best_iou, best_j = 0, -1
        for j, gbox in enumerate(gt_boxes):
            if matched[(cid, fr)][j]: continue
            iou = box_iou(pbox, gbox)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thresh and best_j >= 0:
            tp[i] = 1
            matched[(cid, fr)][best_j] = True
        else:
            fp[i] = 1

    tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
    rec = tp_c / (total_gt + 1e-6)
    prec = tp_c / (tp_c + fp_c + 1e-6)
    return np.trapezoid(np.maximum.accumulate(prec[::-1])[::-1], rec)

model = YOLO("yolo11n.pt")
orb = cv2.ORB_create(1000)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

preds_by_cls = {"person": [], "vehicle": [], "floating_object": []}
gts_by_cls   = {"person": {}, "vehicle": {}, "floating_object": {}}

total_frames = 0
low_conf_homog = 0
runtimes_ms = []

print(f"Total klip yang akan diproses: {len(clip_list)}", flush=True)

for idx, cname in enumerate(clip_list, 1):
    cid = cname.replace(".mp4", "")
    vpath = os.path.join(VIDEO_DIR, cname)
    cap = cv2.VideoCapture(vpath)
    sub_gt = ann[ann["clip_id"] == cid]
    n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[{idx}/{len(clip_list)}] Processing {cname} (~{n_fr} frames)...", flush=True)
    t_clip = time.perf_counter()

    prev_kp, prev_des = None, None
    f_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        t0 = time.perf_counter()

        # 1. Ground truth frame ini
        f_gt = sub_gt[sub_gt["local_frame"] == f_idx]
        for _, r in f_gt.iterrows():
            lbl = r["label"]
            if lbl in gts_by_cls:
                gts_by_cls[lbl].setdefault((cid, f_idx), []).append([r["xtl"], r["ytl"], r["xbr"], r["ybr"]])

        # 2. Deteksi YOLO11n
        res = model(frame, verbose=False)[0]
        for b in res.boxes:
            cls_id = int(b.cls[0])
            conf = float(b.conf[0])
            xyxy = b.xyxy[0].cpu().numpy().tolist()
            if cls_id in COCO_TO_DS:
                preds_by_cls[COCO_TO_DS[cls_id]].append((conf, cid, f_idx, xyxy))

        # 3. Homography check (ORB + RANSAC)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(gray, None)
        if prev_des is not None and des is not None and len(prev_kp) >= 10 and len(kp) >= 10:
            matches = bf.match(prev_des, des)
            if len(matches) >= 8:
                pts1 = np.float32([prev_kp[m.queryIdx].pt for m in matches])
                pts2 = np.float32([kp[m.trainIdx].pt for m in matches])
                H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
                inlier_ratio = mask.mean() if mask is not None else 0.0
                if inlier_ratio < 0.30:
                    low_conf_homog += 1
            else:
                low_conf_homog += 1
        prev_kp, prev_des = kp, des

        runtimes_ms.append((time.perf_counter() - t0) * 1000)
        total_frames += 1
        f_idx += 1

    cap.release()
    print(f"    -> Selesai ({f_idx} frames dalam {time.perf_counter() - t_clip:.1f} detik)", flush=True)

print("\n=== TABLE IV: COMPONENT QUALITY (YOLO11n - Top 5 Clips) ===")
for c in ["person", "vehicle", "floating_object"]:
    ap50 = compute_ap(preds_by_cls[c], gts_by_cls[c], 0.50)
    ap50_95 = np.mean([compute_ap(preds_by_cls[c], gts_by_cls[c], t) for t in np.arange(0.5, 1.0, 0.05)])
    n_gt = sum(len(v) for v in gts_by_cls[c].values())
    n_pr = len(preds_by_cls[c])
    print(f"Detector {c:15s} (GT={n_gt:4d}, Pred={n_pr:4d}) -> mAP@0.5: {ap50:.4f} | mAP@0.5:0.95: {ap50_95:.4f}")

low_conf_share = (low_conf_homog / max(total_frames, 1)) * 100
print(f"Homography low-conf share : {low_conf_share:.2f}% ({low_conf_homog}/{total_frames} frames)")
print(f"Runtime per frame (ms)    : {np.mean(runtimes_ms):.2f} ms")