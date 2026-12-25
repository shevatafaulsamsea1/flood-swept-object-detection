!pip install -q torch torchvision
!git clone -q https://github.com/facebookresearch/co-tracker.git
%cd co-tracker
!pip install -q -e .

!unzip -q /content/clips_15fps.zip -d /content/
!ls /content/clips_15fps | head -5

import os
import warnings
warnings.filterwarnings("ignore")

import cv2
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ==========================================================
# 1. KONFIGURASI PATH (Sesuaikan jika pakai Google Drive)
# ==========================================================
ANNOT_PATH = "/content/dataset_annotations_merged.csv"
CLIPS_EVENTS_PATH = "/content/clips_with_events.csv"
VIDEO_DIR = "/content/clips_15fps"          # folder hasil unzip
OUTPUT_FEAT_PATH = "/content/features_b6_cotracker.csv"

FPS = 15.0
WINDOW_FRAMES = 15
GRID_SIZE = 10            # 10x10 titik background per window
RESIZE_W = 320            # downscale biar cepat & hemat VRAM di T4
SWEPT_CLASS = "swept"
N_BOOT = 1000
RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# ==========================================================
# 2. LOAD MODEL COTRACKER2 & DATA
# ==========================================================
model = torch.hub.load("facebookresearch/co-tracker", "cotracker2").to(device)
model.eval()

df = pd.read_csv(ANNOT_PATH)
df["cx"] = (df["xtl"] + df["xbr"]) / 2.0
df["cy"] = (df["ytl"] + df["ybr"]) / 2.0
df["w"] = np.maximum(df["xbr"] - df["xtl"], 1.0)
df["h"] = np.maximum(df["ybr"] - df["ytl"], 1.0)
df["geom"] = np.sqrt(df["w"] * df["h"])
df["aspect_ratio"] = df["w"] / df["h"]

event_map = {}
if os.path.exists(CLIPS_EVENTS_PATH):
    ce = pd.read_csv(CLIPS_EVENTS_PATH)
    clip_col = next((c for c in ["clip_filename", "clip_id", "filename"] if c in ce.columns), None)
    ev_col = next((c for c in ["event_id", "event"] if c in ce.columns), None)
    if clip_col and ev_col:
        for _, row in ce.iterrows():
            event_map[str(row[clip_col])] = str(row[ev_col])
            event_map[os.path.splitext(str(row[clip_col]))[0]] = str(row[ev_col])

def get_event_id(clip_name):
    if clip_name in event_map:
        return event_map[clip_name]
    stem = os.path.splitext(clip_name)[0]
    if stem in event_map:
        return event_map[stem]
    return stem.rsplit("_s", 1)[0]

def load_video_frames(vpath, target_w=RESIZE_W):
    cap = cv2.VideoCapture(vpath)
    frames = []
    scale = 1.0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = rgb.shape
        scale = target_w / float(w)
        if scale < 1.0:
            rgb = cv2.resize(rgb, (target_w, int(h * scale)), interpolation=cv2.INTER_AREA)
        else:
            scale = 1.0
        frames.append(rgb)
    cap.release()
    return frames, scale

# ==========================================================
# 3. EKSTRAKSI FITUR B6 (COTRACKER) PER KLIP
# ==========================================================
clips = sorted(df["clip_filename"].unique())
print(f"Total klip unik di anotasi: {len(clips)}")

window_rows = []
missing_videos = 0

for idx, clip in enumerate(clips, 1):
    vpath = os.path.join(VIDEO_DIR, clip)
    if not os.path.exists(vpath):
        missing_videos += 1
        continue

    frames, scale = load_video_frames(vpath)
    if len(frames) < 2:
        continue

    # Estimasi pergeseran kamera per frame via median flow CoTracker
    T_total = len(frames)
    cam_dx = np.zeros(T_total, dtype=np.float32)
    cam_dy = np.zeros(T_total, dtype=np.float32)

    # Proses per chunk 16 frame agar hemat VRAM T4
    chunk_len = 16
    for start in range(0, T_total - 1, chunk_len - 1):
        end = min(start + chunk_len, T_total)
        if end - start < 2:
            break
        chunk = np.stack(frames[start:end], axis=0)  # (T, H, W, 3)
        video_tensor = torch.from_numpy(chunk).permute(0, 3, 1, 2)[None].float().to(device)
        with torch.no_grad():
            pred_tracks, _ = model(video_tensor, grid_size=GRID_SIZE)
        # pred_tracks: (1, T, N, 2) dalam piksel frame resized
        tracks = pred_tracks[0].cpu().numpy()
        disp = np.diff(tracks, axis=0)  # (T-1, N, 2)
        med_dx = np.median(disp[:, :, 0], axis=1) / scale
        med_dy = np.median(disp[:, :, 1], axis=1) / scale
        for k in range(len(med_dx)):
            cam_dx[start + 1 + k] = med_dx[k]
            cam_dy[start + 1 + k] = med_dy[k]

    sub = df[df["clip_filename"] == clip]
    ev_id = get_event_id(clip)

    for tid, tdf in sub.groupby("track_id"):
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
                f_prev = int(wdf.loc[k - 1, "local_frame"])
                f_curr = int(wdf.loc[k, "local_frame"])
                if f_curr >= T_total or f_prev >= T_total:
                    continue
                dt = max((f_curr - f_prev) / FPS, 1e-6)
                raw_dx = wdf.loc[k, "cx"] - wdf.loc[k - 1, "cx"]
                raw_dy = wdf.loc[k, "cy"] - wdf.loc[k - 1, "cy"]
                # Kompensasi gerak kamera dengan akumulasi median flow CoTracker
                bg_dx = float(np.sum(cam_dx[f_prev + 1 : f_curr + 1]))
                bg_dy = float(np.sum(cam_dy[f_prev + 1 : f_curr + 1]))
                dx = raw_dx - bg_dx
                dy = raw_dy - bg_dy

                geom = max(wdf.loc[k, "geom"], 1.0)
                h = max(wdf.loc[k, "h"], 1.0)
                vx = (dx / geom) / dt
                vy = (dy / geom) / dt
                vxs.append(vx)
                vys.append(vy)
                spds_geom.append(np.hypot(vx, vy))
                spds_h.append((np.hypot(dx, dy) / h) / dt)

            if not spds_geom:
                continue
            path_len = float(np.sum(spds_geom))
            net_disp = float(np.hypot(np.sum(vxs), np.sum(vys)))
            straightness = net_disp / path_len if path_len > 1e-6 else 0.0

            window_rows.append({
                "clip_id": clip,
                "event_id": ev_id,
                "track_id": tid,
                "state": wdf["state"].mode()[0],
                "spd_ct_geom": float(np.mean(spds_geom)),
                "spd_ct_h": float(np.mean(spds_h)),
                "vx_ct_geom": float(np.mean(vxs)),
                "vy_ct_geom": float(np.mean(vys)),
                "spd_std_ct": float(np.std(spds_geom)),
                "straightness_ct": straightness,
                "aspect_ratio": float(wdf["aspect_ratio"].mean()),
                "occ_rate": float(wdf["occluded"].mean()),
            })

    if idx % 10 == 0 or idx == len(clips):
        print(f"Progress: {idx}/{len(clips)} klip | Windows terkumpul: {len(window_rows)}")

feat_df = pd.DataFrame(window_rows)
feat_df.to_csv(OUTPUT_FEAT_PATH, index=False)
print(f"\nSaved {OUTPUT_FEAT_PATH} | Shape: {feat_df.shape} | Video tidak ditemukan: {missing_videos}")

# ==========================================================
# 4. EVALUASI 5-FOLD CROSS-EVENT UNTUK B6 (COTRACKER)
# ==========================================================
FEATURES_CT = [
    "spd_ct_geom", "spd_ct_h", "vx_ct_geom", "vy_ct_geom",
    "spd_std_ct", "straightness_ct", "aspect_ratio", "occ_rate"
]

events = sorted(feat_df["event_id"].unique())
n_folds = min(5, len(events))
fold_map = {ev: i % n_folds for i, ev in enumerate(events)}
feat_df["fold"] = feat_df["event_id"].map(fold_map)

y_all = feat_df["state"].values
X_all = feat_df[FEATURES_CT].fillna(0).values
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

print("\n=== HASIL B6 (CoTracker) — TABEL V ===")
print(f"Precision : {p[0]:.4f}")
print(f"Recall    : {r[0]:.4f}")
print(f"F1 (swept): {f1[0]:.4f} [{ci_lo:.4f}, {ci_hi:.4f}]")
print(f"Macro-F1  : {macro_f1:.4f}")