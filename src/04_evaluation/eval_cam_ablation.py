import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam_csv", required=True, help="Contoh: cam_shift_A9.csv")
    args = parser.parse_args()

    # 1. Load anotasi & metadata
    ann = pd.read_csv("dataset_annotations_merged.csv")
    ev  = pd.read_csv("clips_with_events.csv")
    cam = pd.read_csv(args.cam_csv)

    ann["clip_id"] = ann["clip_filename"].astype(str).str.replace(r"\.mp4$", "", regex=True)
    df_raw = ann.merge(ev[["clip_id", "event_id", "fps"]], on="clip_id", how="left")

    CLASSES = ["swept", "stationary", "self_propelled"]
    df_raw["state"] = df_raw["state"].astype(str).str.strip().str.lower()
    df_raw = df_raw[df_raw["state"].isin(CLASSES)].copy()
    df_raw["fps"] = df_raw["fps"].fillna(15.0)

    df_raw["w"] = (df_raw["xbr"] - df_raw["xtl"]).clip(lower=1.0)
    df_raw["h"] = (df_raw["ybr"] - df_raw["ytl"]).clip(lower=1.0)
    df_raw["bx"] = (df_raw["xtl"] + df_raw["xbr"]) / 2.0
    df_raw["by"] = df_raw["ybr"]
    df_raw["s_geom"] = np.sqrt(df_raw["w"] * df_raw["h"])
    df_raw = df_raw.sort_values(["clip_id", "track_id", "local_frame"]).reset_index(drop=True)

    # 2. Gabungkan dengan cam_shift dari OpenCV
    g = df_raw.groupby(["clip_id", "track_id"])
    tmp = df_raw.copy()
    tmp["df"] = g["local_frame"].diff()
    tmp["dx"] = g["bx"].diff()
    tmp["dy"] = g["by"].diff()
    valid = tmp["df"] > 0
    tmp["vx_raw"] = np.where(valid, tmp["dx"] / tmp["df"] * tmp["fps"], np.nan)
    tmp["vy_raw"] = np.where(valid, tmp["dy"] / tmp["df"] * tmp["fps"], np.nan)

    tmp = tmp.merge(cam[["clip_id", "local_frame", "vx_cam", "vy_cam"]], on=["clip_id", "local_frame"], how="left")
    tmp["vx_cmc"] = tmp["vx_raw"] - tmp["vx_cam"].fillna(0.0)
    tmp["vy_cmc"] = tmp["vy_raw"] - tmp["vy_cam"].fillna(0.0)

    flow_ref = tmp.groupby("clip_id")[["vx_cmc", "vy_cmc"]].median().rename(
        columns={"vx_cmc": "fx", "vy_cmc": "fy"}
    )
    tmp = tmp.merge(flow_ref, on="clip_id", how="left")

    # 3. Ekstraksi window 1.0s (stride 0.5s)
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

    df_w = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan).dropna(subset=["event_id", "state"]).reset_index(drop=True)

    # 4. Evaluasi 5-fold cross-event + 95% CI
    FEATS = ["spd_cmc_geom", "spd_cmc_h", "vx_cmc_geom", "vy_cmc_geom", "spd_std_geom",
             "straightness", "cos_flow", "rel_flow_spd", "aspect_ratio", "occ_rate"]
    X = df_w[FEATS].fillna(0).values
    y = df_w["state"].values
    events = sorted(df_w["event_id"].unique())
    fold_map = {ev: i % 5 for i, ev in enumerate(events)}
    folds = df_w["event_id"].map(fold_map).values

    preds = np.empty(len(df_w), dtype=object)
    for f in range(5):
        tr, te = (folds != f), (folds == f)
        clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000))])
        clf.fit(X[tr], y[tr])
        preds[te] = clf.predict(X[te])

    mac = float(f1_score(y, preds, average="macro", zero_division=0))
    sw = fast_f1_swept(y, preds)
    sw_ci, mac_ci = fast_cluster_boot(y, preds, df_w["event_id"].values, n_boot=1000, seed=42)

    print(f"\n=== HASIL {args.cam_csv} ===")
    print(f"Windows  : {len(df_w)}")
    print(f"Macro-F1 : {mac:.4f} [{mac_ci[0]:.4f}, {mac_ci[1]:.4f}] | dMacro: {mac - 0.4305:+.4f}")
    print(f"Swept F1 : {sw:.4f} [{sw_ci[0]:.4f}, {sw_ci[1]:.4f}]")

if __name__ == "__main__":
    main()