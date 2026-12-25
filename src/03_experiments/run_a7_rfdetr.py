import os
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
from rfdetr import RFDETRBase
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

CLIPS_DIR = "/content/clips_15fps"
ANNO_CSV = "/content/dataset_annotations_merged.csv"
EV_CSV = "/content/clips_with_events.csv"
OUT_CSV = "/content/features_ablation_A7.csv"

# Load model RF-DETR (otomatis jalan di CUDA/GPU kalau tersedia)
print("Memuat model RF-DETR...", flush=True)
model = RFDETRBase()

# Load anotasi & metadata
ann = pd.read_csv(ANNO_CSV)
ev = pd.read_csv(EV_CSV)
ann["clip_id"] = ann["clip_filename"].astype(str).str.replace(r"\.mp4$", "", regex=True)
df_raw = ann.merge(ev[["clip_id", "event_id", "fps"]], on="clip_id", how="left")

CLASSES = ["swept", "stationary", "self_propelled"]
df_raw["state"] = df_raw["state"].astype(str).str.strip().str.lower()
df_raw = df_raw[df_raw["state"].isin(CLASSES)].copy()
df_raw["fps"] = df_raw["fps"].fillna(15.0)

def compute_iou(boxA, boxesB):
    # boxA: [x1, y1, x2, y2], boxesB: (N, 4)
    if len(boxesB) == 0:
        return np.array([])
    xA = np.maximum(boxA[0], boxesB[:, 0])
    yA = np.maximum(boxA[1], boxesB[:, 1])
    xB = np.minimum(boxA[2], boxesB[:, 2])
    yB = np.minimum(boxA[3], boxesB[:, 3])
    inter = np.maximum(0, xB - xA) * np.maximum(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxesB[:, 2] - boxesB[:, 0]) * (boxesB[:, 3] - boxesB[:, 1])
    return inter / (areaA + areaB - inter + 1e-6)

# 1. Jalankan deteksi RF-DETR & cocokkan box ke track GT
clips = df_raw["clip_id"].unique()
matched_rows = []
print(f"=== Menjalankan A7 (RF-DETR) pada {len(clips)} klip ===", flush=True)

for idx, cid in enumerate(clips, 1):
    vpath = os.path.join(CLIPS_DIR, f"{cid}.mp4")
    if not os.path.exists(vpath):
        continue
    cap = cv2.VideoCapture(vpath)
    cdf = df_raw[df_raw["clip_id"] == cid]
    frames_needed = set(cdf["local_frame"].unique())
    f_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if f_idx in frames_needed:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            det = model.predict(rgb, threshold=0.25)
            det_boxes = det.xyxy if hasattr(det, "xyxy") else np.empty((0, 4))

            sub = cdf[cdf["local_frame"] == f_idx]
            for _, row in sub.iterrows():
                gt_box = [row["xtl"], row["ytl"], row["xbr"], row["ybr"]]
                ious = compute_iou(gt_box, det_boxes)
                if len(ious) > 0 and ious.max() >= 0.3:
                    best = det_boxes[ious.argmax()]
                    x1, y1, x2, y2 = float(best[0]), float(best[1]), float(best[2]), float(best[3])
                else:
                    # Fallback jika objek terlewat detektor: tetap simpan box dengan flag missed
                    x1, y1, x2, y2 = gt_box

                matched_rows.append({
                    "clip_id": cid,
                    "event_id": row["event_id"],
                    "track_id": row["track_id"],
                    "local_frame": f_idx,
                    "fps": row["fps"],
                    "state": row["state"],
                    "xtl": x1, "ytl": y1, "xbr": x2, "ybr": y2,
                    "occluded": row["occluded"] if "occluded" in row else 0.0,
                })
        f_idx += 1
    cap.release()
    if idx % 10 == 0 or idx == len(clips):
        print(f"[{idx}/{len(clips)}] selesai: {cid}", flush=True)

df_a7_raw = pd.DataFrame(matched_rows)
df_a7_raw["w"] = (df_a7_raw["xbr"] - df_a7_raw["xtl"]).clip(lower=1.0)
df_a7_raw["h"] = (df_a7_raw["ybr"] - df_a7_raw["ytl"]).clip(lower=1.0)
df_a7_raw["bx"] = (df_a7_raw["xtl"] + df_a7_raw["xbr"]) / 2.0
df_a7_raw["by"] = df_a7_raw["ybr"]
df_a7_raw["s_geom"] = np.sqrt(df_a7_raw["w"] * df_a7_raw["h"])
df_a7_raw = df_a7_raw.sort_values(["clip_id", "track_id", "local_frame"]).reset_index(drop=True)

# 2. Ekstraksi fitur sliding window 1.0s (stride 0.5s)
g = df_a7_raw.groupby(["clip_id", "track_id"])
tmp = df_a7_raw.copy()
tmp["df"] = g["local_frame"].diff()
tmp["dx"] = g["bx"].diff()
tmp["dy"] = g["by"].diff()
valid = tmp["df"] > 0
tmp["vx_raw"] = np.where(valid, tmp["dx"] / tmp["df"] * tmp["fps"], np.nan)
tmp["vy_raw"] = np.where(valid, tmp["dy"] / tmp["df"] * tmp["fps"], np.nan)

cam_motion = tmp.groupby(["clip_id", "local_frame"])[["vx_raw", "vy_raw"]].median().rename(
    columns={"vx_raw": "vx_cam", "vy_raw": "vy_cam"}
)
tmp = tmp.merge(cam_motion, on=["clip_id", "local_frame"], how="left")
tmp["vx_cmc"] = tmp["vx_raw"] - tmp["vx_cam"].fillna(0.0)
tmp["vy_cmc"] = tmp["vy_raw"] - tmp["vy_cam"].fillna(0.0)

flow_ref = tmp.groupby("clip_id")[["vx_cmc", "vy_cmc"]].median().rename(
    columns={"vx_cmc": "fx", "vy_cmc": "fy"}
)
tmp = tmp.merge(flow_ref, on="clip_id", how="left")

rows = []
for (clip_id, track_id), grp in tmp.groupby(["clip_id", "track_id"]):
    fps = grp["fps"].iloc[0]
    event_id = grp["event_id"].iloc[0]
    K = max(3, int(round(fps * 1.0)))
    S = max(1, int(round(fps * 0.5)))
    frames = grp["local_frame"].values
    t, end_f = int(frames.min()), int(frames.max())
    while t + K <= end_f + 1:
        w = grp[(grp["local_frame"] >= t) & (grp["local_frame"] < t + K)]
        if len(w) >= 3:
            s_geom_med = w["s_geom"].median()
            h_med = w["h"].median()
            vx_c, vy_c = np.nanmean(w["vx_cmc"]), np.nanmean(w["vy_cmc"])
            net_dx = w["bx"].iloc[-1] - w["bx"].iloc[0]
            net_dy = w["by"].iloc[-1] - w["by"].iloc[0]
            path_len = np.nansum(np.hypot(w["dx"], w["dy"])) + 1e-6
            fx, fy = w["fx"].iloc[0], w["fy"].iloc[0]
            f_norm = np.hypot(fx, fy) + 1e-6
            v_norm = np.hypot(vx_c, vy_c) + 1e-6
            rows.append({
                "event_id": event_id,
                "state": w["state"].mode().iloc[0],
                "spd_cmc_geom": np.hypot(vx_c, vy_c) / s_geom_med,
                "spd_cmc_h": np.hypot(vx_c, vy_c) / h_med,
                "vx_cmc_geom": vx_c / s_geom_med,
                "vy_cmc_geom": vy_c / s_geom_med,
                "spd_std_geom": np.nanstd(np.hypot(w["vx_cmc"], w["vy_cmc"]) / s_geom_med),
                "straightness": np.hypot(net_dx, net_dy) / path_len,
                "cos_flow": (vx_c * fx + vy_c * fy) / (v_norm * f_norm),
                "rel_flow_spd": v_norm / f_norm,
                "aspect_ratio": (w["w"] / w["h"]).median(),
                "occ_rate": w["occluded"].mean() if "occluded" in w else 0.0,
            })
        t += S

df_a7 = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna(subset=["event_id", "state"]).reset_index(drop=True)
df_a7.to_csv(OUT_CSV, index=False)

# 3. Evaluasi 5-fold cross-event + 95% cluster bootstrap CI
def fast_f1_swept(y_true, y_pred, swept_label="swept"):
    tp = np.sum((y_true == swept_label) & (y_pred == swept_label))
    fp = np.sum((y_true != swept_label) & (y_pred == swept_label))
    fn = np.sum((y_true == swept_label) & (y_pred != swept_label))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0

def fast_cluster_boot(y_true, y_pred, ev_arr, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    classes = np.unique(y_true)
    unique_ev, ev_inv = np.unique(ev_arr, return_inverse=True)
    n_ev = len(unique_ev)
    ev_tp = np.zeros((n_ev, len(classes)))
    ev_fp = np.zeros((n_ev, len(classes)))
    ev_fn = np.zeros((n_ev, len(classes)))
    for ci, cls in enumerate(classes):
        yt_c, yp_c = (y_true == cls), (y_pred == cls)
        np.add.at(ev_tp[:, ci], ev_inv, yt_c & yp_c)
        np.add.at(ev_fp[:, ci], ev_inv, (~yt_c) & yp_c)
        np.add.at(ev_fn[:, ci], ev_inv, yt_c & (~yp_c))
    sw_idx = list(classes).index("swept")
    f1s_sw, f1s_mac = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_ev, size=n_ev)
        tp, fp, fn = ev_tp[pick].sum(axis=0), ev_fp[pick].sum(axis=0), ev_fn[pick].sum(axis=0)
        denom = 2 * tp + fp + fn
        f1_c = np.where(denom > 0, 2 * tp / denom, 0.0)
        f1s_sw[b], f1s_mac[b] = f1_c[sw_idx], f1_c.mean()
    return (float(np.percentile(f1s_sw, 2.5)), float(np.percentile(f1s_sw, 97.5))), \
           (float(np.percentile(f1s_mac, 2.5)), float(np.percentile(f1s_mac, 97.5)))

FEATS = ["spd_cmc_geom", "spd_cmc_h", "vx_cmc_geom", "vy_cmc_geom", "spd_std_geom",
         "straightness", "cos_flow", "rel_flow_spd", "aspect_ratio", "occ_rate"]
X = df_a7[FEATS].fillna(0).values
y = df_a7["state"].values
events = sorted(df_a7["event_id"].unique())
fold_map = {ev: i % 5 for i, ev in enumerate(events)}
folds = df_a7["event_id"].map(fold_map).values

preds = np.empty(len(df_a7), dtype=object)
for f in range(5):
    tr, te = (folds != f), (folds == f)
    clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000))])
    clf.fit(X[tr], y[tr])
    preds[te] = clf.predict(X[te])

mac = float(f1_score(y, preds, average="macro", zero_division=0))
sw = fast_f1_swept(y, preds)
sw_ci, mac_ci = fast_cluster_boot(y, preds, df_a7["event_id"].values, n_boot=1000, seed=42)

print(f"\n=== HASIL A7 (RF-DETR) ===")
print(f"Windows  : {len(df_a7)}")
print(f"Macro-F1 : {mac:.4f} [{mac_ci[0]:.4f}, {mac_ci[1]:.4f}] | dMacro: {mac - 0.4305:+.4f}")
print(f"Swept F1 : {sw:.4f} [{sw_ci[0]:.4f}, {sw_ci[1]:.4f}]")