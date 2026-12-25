import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from ultralytics import YOLO
from sklearn.metrics import precision_recall_fscore_support, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ==========================================================
# 1. KONFIGURASI
# ==========================================================
MODEL_PATH = "yolo11n.pt"               # lebih cepat di CPU; bisa ganti yolo11s.pt
ANNOT_PATH = "dataset_annotations_merged.csv"
CLIPS_EVENTS_PATH = "clips_with_events.csv"
VIDEO_DIRS = ["clips_15fps", "trimmed_raw"]
OUTPUT_FEAT_PATH = "features_b2_botsort.csv"

FPS = 15.0
WINDOW_FRAMES = 15        # 1.0 detik @ 15 fps
IOU_MATCH_THRESH = 0.30
SWEPT_CLASS = "swept"
N_BOOT = 1000
RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

# ==========================================================
# 2. LOAD ANOTASI & MAPPING EVENT_ID
# ==========================================================
df = pd.read_csv(ANNOT_PATH)
event_map = {}
if os.path.exists(CLIPS_EVENTS_PATH):
    ce = pd.read_csv(CLIPS_EVENTS_PATH)
    clip_col = next((c for c in ["clip_filename", "clip_id", "filename"] if c in ce.columns), None)
    ev_col = next((c for c in ["event_id", "event"] if c in ce.columns), None)
    if clip_col and ev_col:
        for _, row in ce.iterrows():
            event_map[str(row[clip_col])] = str(row[ev_col])
            event_map[os.path.splitext(str(row[clip_col]))[0]] = str(row[ev_col])

def find_video_path(clip_name):
    for d in VIDEO_DIRS:
        p = os.path.join(d, clip_name)
        if os.path.exists(p):
            return p
    return None

def get_event_id(clip_name):
    if clip_name in event_map:
        return event_map[clip_name]
    stem = os.path.splitext(clip_name)[0]
    if stem in event_map:
        return event_map[stem]
    return stem.rsplit("_s", 1)[0]

def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

# ==========================================================
# 3. JALANKAN YOLO11 + BoT-SORT PER KLIP
# ==========================================================
model = YOLO(MODEL_PATH)
clips = sorted(df["clip_filename"].unique())
print(f"Total klip unik di anotasi: {len(clips)} | Model: {MODEL_PATH}")

window_rows = []
missing_videos = 0

for idx, clip in enumerate(clips, 1):
    vpath = find_video_path(clip)
    if vpath is None:
        missing_videos += 1
        continue

    sub = df[df["clip_filename"] == clip]
    gt_by_frame = {}
    for f, fdf in sub.groupby("local_frame"):
        gt_by_frame[int(f)] = fdf[["xtl", "ytl", "xbr", "ybr", "state"]].to_dict("records")

    # Jalankan BoT-SORT streaming biar hemat RAM
    matched_tracks = []
    try:
        results = model.track(
            source=vpath,
            tracker="botsort.yaml",
            imgsz=320,
            conf=0.20,
            verbose=False,
            stream=True
        )
        for f_idx, r in enumerate(results):
            if f_idx not in gt_by_frame:
                continue
            if r.boxes is None or r.boxes.id is None:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.int().cpu().numpy()
            gt_list = gt_by_frame[f_idx]

            for box, tid in zip(boxes, ids):
                best_iou, best_state = 0.0, None
                for g in gt_list:
                    iou = compute_iou(box, (g["xtl"], g["ytl"], g["xbr"], g["ybr"]))
                    if iou > best_iou:
                        best_iou = iou
                        best_state = g["state"]
                if best_iou >= IOU_MATCH_THRESH and best_state is not None:
                    w = max(float(box[2] - box[0]), 1.0)
                    h = max(float(box[3] - box[1]), 1.0)
                    matched_tracks.append({
                        "local_frame": f_idx,
                        "track_id": int(tid),
                        "state": best_state,
                        "cx": float((box[0] + box[2]) / 2.0),
                        "cy": float((box[1] + box[3]) / 2.0),
                        "h": h,
                        "geom": float(np.sqrt(w * h)),
                        "aspect_ratio": w / h,
                    })
    except Exception as e:
        print(f"Skip {clip} (error: {e})")
        continue

    if not matched_tracks:
        if idx % 10 == 0 or idx == len(clips):
            print(f"Progress: {idx}/{len(clips)} klip | Windows terkumpul: {len(window_rows)}")
        continue

    tdf_all = pd.DataFrame(matched_tracks)
    ev_id = get_event_id(clip)

    for tid, tdf in tdf_all.groupby("track_id"):
        tdf = tdf.sort_values("local_frame").reset_index(drop=True)
        if len(tdf) < 2:
            continue
        tdf["win"] = (tdf["local_frame"] // WINDOW_FRAMES).astype(int)
        for win_id, wdf in tdf.groupby("win"):
            if len(wdf) < 2:
                continue
            wdf = wdf.sort_values("local_frame").reset_index(drop=True)
            vxs, vys, spds_geom, spds_h = [], [], [], []
            for k in range(1, len(wdf)):
                dt = max((wdf.loc[k, "local_frame"] - wdf.loc[k - 1, "local_frame"]) / FPS, 1e-6)
                dx = wdf.loc[k, "cx"] - wdf.loc[k - 1, "cx"]
                dy = wdf.loc[k, "cy"] - wdf.loc[k - 1, "cy"]
                geom = max(wdf.loc[k, "geom"], 1.0)
                h = max(wdf.loc[k, "h"], 1.0)
                vx = (dx / geom) / dt
                vy = (dy / geom) / dt
                vxs.append(vx)
                vys.append(vy)
                spds_geom.append(np.hypot(vx, vy))
                spds_h.append((np.hypot(dx, dy) / h) / dt)

            path_len = float(np.sum(spds_geom))
            net_disp = float(np.hypot(np.sum(vxs), np.sum(vys)))
            straightness = net_disp / path_len if path_len > 1e-6 else 0.0

            window_rows.append({
                "clip_id": clip,
                "event_id": ev_id,
                "track_id": tid,
                "state": wdf["state"].mode()[0],
                "spd_bot_geom": float(np.mean(spds_geom)),
                "spd_bot_h": float(np.mean(spds_h)),
                "vx_bot_geom": float(np.mean(vxs)),
                "vy_bot_geom": float(np.mean(vys)),
                "spd_std_bot": float(np.std(spds_geom)),
                "straightness_bot": straightness,
                "aspect_ratio": float(wdf["aspect_ratio"].mean()),
            })

    if idx % 10 == 0 or idx == len(clips):
        print(f"Progress: {idx}/{len(clips)} klip | Windows terkumpul: {len(window_rows)}")

feat_df = pd.DataFrame(window_rows)
feat_df.to_csv(OUTPUT_FEAT_PATH, index=False)
print(f"\nSaved {OUTPUT_FEAT_PATH} | Shape: {feat_df.shape} | Video tidak ditemukan: {missing_videos}")

# ==========================================================
# 4. EVALUASI 5-FOLD CROSS-EVENT UNTUK B2 (BoT-SORT)
# ==========================================================
FEATURES_BOT = [
    "spd_bot_geom", "spd_bot_h", "vx_bot_geom", "vy_bot_geom",
    "spd_std_bot", "straightness_bot", "aspect_ratio"
]

events = sorted(feat_df["event_id"].unique())
n_folds = min(5, len(events))
fold_map = {ev: i % n_folds for i, ev in enumerate(events)}
feat_df["fold"] = feat_df["event_id"].map(fold_map)

y_all = feat_df["state"].values
X_all = feat_df[FEATURES_BOT].fillna(0).values
y_pred = np.empty(len(feat_df), dtype=object)

for f in range(n_folds):
    tr = (feat_df["fold"] != f).values
    te = (feat_df["fold"] == f).values
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=1000))
    ])
    clf.fit(X_all[tr], y_all[tr])
    y_pred[te] = clf.predict(X_all[te])

p, r, f1, _ = precision_recall_fscore_support(
    y_all, y_pred, labels=[SWEPT_CLASS], average=None, zero_division=0
)
macro_f1 = f1_score(y_all, y_pred, average="macro", zero_division=0)

unique_ev = np.unique(feat_df["event_id"].values)
ev_indices = [np.where(feat_df["event_id"].values == e)[0] for e in unique_ev]
f1s = np.empty(N_BOOT)
for b in range(N_BOOT):
    pick = rng.integers(0, len(ev_indices), size=len(ev_indices))
    idxs = np.concatenate([ev_indices[i] for i in pick])
    yt, yp = y_all[idxs], y_pred[idxs]
    tp = np.sum((yt == SWEPT_CLASS) & (yp == SWEPT_CLASS))
    fp = np.sum((yt != SWEPT_CLASS) & (yp == SWEPT_CLASS))
    fn = np.sum((yt == SWEPT_CLASS) & (yp != SWEPT_CLASS))
    denom = 2 * tp + fp + fn
    f1s[b] = float(2 * tp / denom) if denom > 0 else 0.0

ci_lo, ci_hi = np.percentile(f1s, 2.5), np.percentile(f1s, 97.5)

print("\n=== HASIL B2 (BoT-SORT comp.) — TABEL V ===")
print(f"Precision : {p[0]:.4f}")
print(f"Recall    : {r[0]:.4f}")
print(f"F1 (swept): {f1[0]:.4f} [{ci_lo:.4f}, {ci_hi:.4f}]")
print(f"Macro-F1  : {macro_f1:.4f}")