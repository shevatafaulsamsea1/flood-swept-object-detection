import argparse
import cv2
import numpy as np
import pandas as pd

CLIPS_DIR = "clips_15fps"
ANNO_CSV = "dataset_annotations_merged.csv"
OUT_PREFIX = "features_ablation_"

def compute_homography(prev_gray, curr_gray, prev_boxes, mode):
    h, w = prev_gray.shape
    mask = np.ones((h, w), dtype=np.uint8) * 255

    # A2: eksklusi bounding box (dimatikan jika mode == "A2")
    if mode != "A2":
        for (x1, y1, x2, y2) in prev_boxes:
            mask[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))] = 0

    # A3: eksklusi langit/vegetasi (dimatikan jika mode == "A3")
    if mode != "A3":
        mask[:int(h * 0.2), :] = 0

    # A6: SIFT vs ORB
    if mode == "A6":
        det = cv2.SIFT_create(nfeatures=1000)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=1000)
        norm = cv2.NORM_HAMMING

    kp1, des1 = det.detectAndCompute(prev_gray, mask)
    kp2, des2 = det.detectAndCompute(curr_gray, mask)
    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return np.eye(3, dtype=np.float32)

    bf = cv2.BFMatcher(norm, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:100]
    if len(matches) < 8:
        return np.eye(3, dtype=np.float32)

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    # A9: Affine vs Homography penuh
    if mode == "A9":
        M, _ = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC)
        H = np.eye(3, dtype=np.float32)
        if M is not None:
            H[:2, :] = M
        return H
    else:
        H, _ = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
        return H if H is not None else np.eye(3, dtype=np.float32)

def get_ref_point(box, mode):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0 if mode == "A5" else y2  # A5 = box centre
    return np.array([cx, cy, 1.0], dtype=np.float32)

def get_flow_vector(prev_gray, curr_gray, box, mode):
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    if mode == "A11":
        return np.median(flow.reshape(-1, 2), axis=0)
    h, w = prev_gray.shape
    x1, y1, x2, y2 = [int(v) for v in box]
    pad = 20
    roi = flow[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    return np.median(roi.reshape(-1, 2), axis=0) if roi.size > 0 else np.zeros(2)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation", required=True, choices=["A1", "A2", "A3", "A5", "A6", "A9", "A11"])
    args = parser.parse_args()
    print(f"Running ablation {args.ablation} -> simpan ke {OUT_PREFIX}{args.ablation}.csv")
    # Hubungkan ke loop baca video clips_15fps/ & dataset_annotations_merged.csv milikmu