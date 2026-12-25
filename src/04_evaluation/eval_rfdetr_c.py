import os, time
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from rfdetr import RFDETRBase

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

# COCO class ID mapping ke dataset kamu
COCO_TO_DS = {
    1: "person",
    2: "vehicle", 3: "vehicle", 4: "vehicle", 6: "vehicle", 8: "vehicle",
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

model = RFDETRBase()
preds_by_cls = {"person": [], "vehicle": [], "floating_object": []}
gts_by_cls   = {"person": {}, "vehicle": {}, "floating_object": {}}
runtimes_ms = []

for idx, cname in enumerate(clip_list, 1):
    cid = cname.replace(".mp4", "")
    vpath = os.path.join(VIDEO_DIR, cname)
    cap = cv2.VideoCapture(vpath)
    sub_gt = ann[ann["clip_id"] == cid]
    n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[{idx}/{len(clip_list)}] Processing {cname} (~{n_fr} frames)...", flush=True)
    t_clip = time.perf_counter()

    f_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        t0 = time.perf_counter()

        f_gt = sub_gt[sub_gt["local_frame"] == f_idx]
        for _, r in f_gt.iterrows():
            lbl = r["label"]
            if lbl in gts_by_cls:
                gts_by_cls[lbl].setdefault((cid, f_idx), []).append([r["xtl"], r["ytl"], r["xbr"], r["ybr"]])

        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        dets = model.predict(pil_img, threshold=0.25)
        for box, cls_id, conf in zip(dets.xyxy, dets.class_id, dets.confidence):
            if int(cls_id) in COCO_TO_DS:
                preds_by_cls[COCO_TO_DS[int(cls_id)]].append((float(conf), cid, f_idx, box.tolist()))

        runtimes_ms.append((time.perf_counter() - t0) * 1000)
        f_idx += 1

    cap.release()
    print(f"    -> Selesai ({f_idx} frames dalam {time.perf_counter() - t_clip:.1f} detik)", flush=True)

print("\n=== TABLE IV: COMPONENT QUALITY (RF-DETR - Top 5 Clips) ===")
for c in ["person", "vehicle", "floating_object"]:
    ap50 = compute_ap(preds_by_cls[c], gts_by_cls[c], 0.50)
    ap50_95 = np.mean([compute_ap(preds_by_cls[c], gts_by_cls[c], t) for t in np.arange(0.5, 1.0, 0.05)])
    print(f"Detector {c:15s} -> mAP@0.5: {ap50:.4f} | mAP@0.5:0.95: {ap50_95:.4f}")
print(f"Runtime per frame (ms)    : {np.mean(runtimes_ms):.2f} ms")