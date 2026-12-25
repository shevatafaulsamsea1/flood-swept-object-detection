import argparse
import os
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd

CLIPS_DIR = "clips_15fps"
ANNO_CSV = "dataset_annotations_merged.csv"
EV_CSV = "clips_with_events.csv"

def estimate_cam_shift(prev_gray, curr_gray, prev_boxes, mode):
    scale = 0.5
    pg = cv2.resize(prev_gray, (0, 0), fx=scale, fy=scale)
    cg = cv2.resize(curr_gray, (0, 0), fx=scale, fy=scale)
    h, w = pg.shape

    if mode == "A11":
        flow = cv2.calcOpticalFlowFarneback(pg, cg, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        return float(np.median(flow[..., 0])) / scale, float(np.median(flow[..., 1])) / scale

    mask = np.ones((h, w), dtype=np.uint8) * 255
    if mode != "A2":
        for (x1, y1, x2, y2) in prev_boxes:
            x1s, y1s = max(0, int(x1 * scale)), max(0, int(y1 * scale))
            x2s, y2s = min(w, int(x2 * scale)), min(h, int(y2 * scale))
            mask[y1s:y2s, x1s:x2s] = 0
    if mode != "A3":
        mask[:int(h * 0.2), :] = 0

    if mode == "A6":
        det = cv2.SIFT_create(nfeatures=300)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=300)
        norm = cv2.NORM_HAMMING

    kp1, des1 = det.detectAndCompute(pg, mask)
    kp2, des2 = det.detectAndCompute(cg, mask)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return 0.0, 0.0

    bf = cv2.BFMatcher(norm, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:60]
    if len(matches) < 6:
        return 0.0, 0.0

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    if mode == "A9":
        M, _ = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC)
        if M is None:
            return 0.0, 0.0
        return float(M[0, 2]) / scale, float(M[1, 2]) / scale
    else:
        H, _ = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
        if H is None:
            return 0.0, 0.0
        return float(H[0, 2]) / scale, float(H[1, 2]) / scale

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", required=True, choices=["A2", "A3", "A6", "A9", "A11"])
    args = parser.parse_args()
    mode = args.ablation

    ann = pd.read_csv(ANNO_CSV)
    ev = pd.read_csv(EV_CSV)
    ann["clip_id"] = ann["clip_filename"].astype(str).str.replace(r"\.mp4$", "", regex=True)
    df_raw = ann.merge(ev[["clip_id", "event_id", "fps"]], on="clip_id", how="left")
    CLASSES = ["swept", "stationary", "self_propelled"]
    df_raw["state"] = df_raw["state"].astype(str).str.strip().str.lower()
    df_raw = df_raw[df_raw["state"].isin(CLASSES)].copy()
    df_raw["fps"] = df_raw["fps"].fillna(15.0)

    clips = df_raw["clip_id"].unique()
    cam_rows = []
    print(f"=== Menjalankan {mode} pada {len(clips)} klip ===", flush=True)
    for idx, cid in enumerate(clips, 1):
        vpath = os.path.join(CLIPS_DIR, f"{cid}.mp4")
        if not os.path.exists(vpath):
            print(f"[{idx}/{len(clips)}] SKIP: {cid}", flush=True)
            continue
        cap = cv2.VideoCapture(vpath)
        cdf = df_raw[df_raw["clip_id"] == cid]
        frames_needed = set(cdf["local_frame"].unique())
        prev_gray, prev_f, prev_boxes = None, None, []
        f_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if f_idx in frames_needed:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                boxes = cdf[cdf["local_frame"] == f_idx][["xtl", "ytl", "xbr", "ybr"]].values
                if prev_gray is not None:
                    vx_cam, vy_cam = estimate_cam_shift(prev_gray, gray, prev_boxes, mode)
                    df_f = max(1, f_idx - prev_f)
                    fps_val = cdf["fps"].iloc[0]
                    cam_rows.append({
                        "clip_id": cid,
                        "local_frame": f_idx,
                        "vx_cam": vx_cam / df_f * fps_val,
                        "vy_cam": vy_cam / df_f * fps_val
                    })
                prev_gray, prev_f, prev_boxes = gray, f_idx, boxes
            f_idx += 1
        cap.release()
        print(f"[{idx}/{len(clips)}] selesai: {cid}", flush=True)

    out_csv = f"cam_shift_{mode}.csv"
    pd.DataFrame(cam_rows).to_csv(out_csv, index=False)
    print(f"SELESAI! Saved {out_csv} ({len(cam_rows)} rows)", flush=True)

if __name__ == "__main__":
    main()
