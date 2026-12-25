import os
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ==========================================================
# 1. KONFIGURASI
# ==========================================================
ANNOT_PATH = "dataset_annotations_merged.csv"
CLIPS_EVENTS_PATH = "clips_with_events.csv"
VIDEO_DIRS = ["clips_15fps", "trimmed_raw"]
OUTPUT_FEAT_PATH = "features_b4_ecc.csv"

FPS = 15.0
WINDOW_FRAMES = 15        # 1.0 detik @ 15 fps
ECC_WIDTH = 320           # downscale biar cepat di CPU
ECC_ITERS = 30
ECC_EPS = 1e-3
SWEPT_CLASS = "swept"
N_BOOT = 1000
RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

# ==========================================================
# 2. LOAD ANOTASI & MAPPING EVENT_ID
# ==========================================================
df = pd.read_csv(ANNOT_PATH)
df["cx"] = (df["xtl"] + df["xbr"]) / 2.0
df["cy"] = (df["ytl"] + df["ybr"]) / 2.0
df["w"] = np.maximum(df["xbr"] - df["xtl"], 1.0)
df["h"] = np.maximum(df["ybr"] - df["ytl"], 1.0)
df["geom"] = np.sqrt(df["w"] * df["h"])
df["aspect_ratio"] = df["w"] / df["h"]

# Coba ambil mapping event_id dari clips_with_events.csv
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
    # Fallback: gunakan ID video YouTube (bagian sebelum _sXX)
    return stem.rsplit("_s", 1)[0]

# ==========================================================
# 3. FUNGSI ECC PER PASANG FRAME
# ==========================================================
criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, ECC_ITERS, ECC_EPS)

def estimate_ecc_warp(prev_gray_small, curr_gray_small):
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            prev_gray_small, curr_gray_small, warp,
            cv2.MOTION_EUCLIDEAN, criteria, None, 1
        )
    except cv2.error:
        pass
    return warp

def to_small_gray(frame, target_w=ECC_WIDTH):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = target_w / float(w)
    if scale < 1.0:
        gray_small = cv2.resize(gray, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        gray_small = gray
    return gray_small, scale

# ==========================================================
# 4. EKSTRAKSI FITUR B4 (ECC) PER KLIP
# ==========================================================
clips = sorted(df["clip_filename"].unique())
print(f"Total klip unik di anotasi: {len(clips)}")

window_rows = []
missing_videos = 0

for idx, clip in enumerate(clips, 1):
    vpath = find_video_path(clip)
    if vpath is None:
        missing_videos += 1
        continue

    sub = df[df["clip_filename"] == clip].sort_values(["local_frame", "track_id"])
    needed_frames = set(sub["local_frame"].astype(int).tolist())
    max_f = max(needed_frames)

    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        missing_videos += 1
        continue

    # Hitung warp ECC dari frame t-1 -> t untuk frame yang ada di anotasi
    warps = {}  # warps[t] = (2x3 matrix in original pixel space)
    prev_small = None
    prev_idx = -1
    f_idx = 0
    while f_idx <= max_f:
        ret, frame = cap.read()
        if not ret:
            break
        if f_idx in needed_frames or (f_idx + 1) in needed_frames:
            curr_small, scale = to_small_gray(frame)
            if prev_small is not None and f_idx == prev_idx + 1:
                w_small = estimate_ecc_warp(prev_small, curr_small)
                # Skalakan translasi (tx, ty) kembali ke resolusi asli
                w_orig = w_small.copy()
                w_orig[0, 2] /= scale
                w_orig[1, 2] /= scale
                warps[f_idx] = w_orig
            prev_small = curr_small
            prev_idx = f_idx
        else:
            prev_small = None
        f_idx += 1
    cap.release()

    # Hitung perpindahan terkompensasi ECC per track
    ev_id = get_event_id(clip)
    for tid, tdf in sub.groupby("track_id"):
        tdf = tdf.sort_values("local_frame").reset_index(drop=True)
        if len(tdf) < 2:
            continue

        # Bagi per window 1.0 detik (WINDOW_FRAMES)
        tdf["win"] = (tdf["local_frame"] // WINDOW_FRAMES).astype(int)
        for win_id, wdf in tdf.groupby("win"):
            if len(wdf) < 2:
                continue
            wdf = wdf.sort_values("local_frame").reset_index(drop=True)
            vxs, vys, spds_geom, spds_h = [], [], [], []
            for k in range(1, len(wdf)):
                f_prev = int(wdf.loc[k - 1, "local_frame"])
                f_curr = int(wdf.loc[k, "local_frame"])
                dt = max((f_curr - f_prev) / FPS, 1e-6)

                px, py = wdf.loc[k - 1, "cx"], wdf.loc[k - 1, "cy"]
                cx, cy = wdf.loc[k, "cx"], wdf.loc[k, "cy"]

                # Proyeksikan posisi t-1 ke frame t menggunakan ECC warp
                if f_curr == f_prev + 1 and f_curr in warps:
                    M = warps[f_curr]
                    px_warp = M[0, 0] * px + M[0, 1] * py + M[0, 2]
                    py_warp = M[1, 0] * px + M[1, 1] * py + M[1, 2]
                else:
                    px_warp, py_warp = px, py

                dx = cx - px_warp
                dy = cy - py_warp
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
            label_mode = wdf["state"].mode()[0]

            window_rows.append({
                "clip_id": clip,
                "event_id": ev_id,
                "track_id": tid,
                "state": label_mode,
                "spd_ecc_geom": float(np.mean(spds_geom)),
                "spd_ecc_h": float(np.mean(spds_h)),
                "vx_ecc_geom": float(np.mean(vxs)),
                "vy_ecc_geom": float(np.mean(vys)),
                "spd_std_ecc": float(np.std(spds_geom)),
                "straightness_ecc": straightness,
                "aspect_ratio": float(wdf["aspect_ratio"].mean()),
                "occ_rate": float(wdf["occluded"].mean()),
            })

    if idx % 10 == 0 or idx == len(clips):
        print(f"Progress: {idx}/{len(clips)} klip | Windows terkumpul: {len(window_rows)}")

feat_df = pd.DataFrame(window_rows)
feat_df.to_csv(OUTPUT_FEAT_PATH, index=False)
print(f"\nSaved {OUTPUT_FEAT_PATH} | Shape: {feat_df.shape} | Video tidak ditemukan: {missing_videos}")

# ==========================================================
# 5. EVALUASI 5-FOLD CROSS-EVENT UNTUK B4 ECC
# ==========================================================
FEATURES_ECC = [
    "spd_ecc_geom", "spd_ecc_h", "vx_ecc_geom", "vy_ecc_geom",
    "spd_std_ecc", "straightness_ecc", "aspect_ratio", "occ_rate"
]

events = sorted(feat_df["event_id"].unique())
n_folds = min(5, len(events))
fold_map = {ev: i % n_folds for i, ev in enumerate(events)}
feat_df["fold"] = feat_df["event_id"].map(fold_map)

y_all = feat_df["state"].values
X_all = feat_df[FEATURES_ECC].fillna(0).values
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

# Fast event-cluster bootstrap 95% CI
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

print("\n=== HASIL B4 (ECC) — TABEL V ===")
print(f"Precision : {p[0]:.4f}")
print(f"Recall    : {r[0]:.4f}")
print(f"F1 (swept): {f1[0]:.4f} [{ci_lo:.4f}, {ci_hi:.4f}]")
print(f"Macro-F1  : {macro_f1:.4f}")