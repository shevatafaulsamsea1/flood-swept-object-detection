import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

df_a5 = pd.read_csv("features_ablation_A5.csv").dropna(subset=["event_id", "state"]).reset_index(drop=True)
FEATS = ["spd_cmc_geom", "spd_cmc_h", "vx_cmc_geom", "vy_cmc_geom", "spd_std_geom",
         "straightness", "cos_flow", "rel_flow_spd", "aspect_ratio", "occ_rate"]
X = df_a5[FEATS].fillna(0).values
y = df_a5["state"].values
events = sorted(df_a5["event_id"].unique())
fold_map = {ev: i % 5 for i, ev in enumerate(events)}
folds = df_a5["event_id"].map(fold_map).values

preds = np.empty(len(df_a5), dtype=object)
for f in range(5):
    tr, te = (folds != f), (folds == f)
    clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=10.0, class_weight="balanced", max_iter=1000))])
    clf.fit(X[tr], y[tr])
    preds[te] = clf.predict(X[te])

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

mac = float(f1_score(y, preds, average="macro", zero_division=0))
sw = float(f1_score(y == "swept", preds == "swept", average="binary", zero_division=0))
sw_ci, mac_ci = fast_cluster_boot(y, preds, df_a5["event_id"].values, n_boot=1000, seed=42)

print(f"A5 (box centre) | Macro-F1: {mac:.4f} [{mac_ci[0]:.4f}, {mac_ci[1]:.4f}] | Swept F1: {sw:.4f} [{sw_ci[0]:.4f}, {sw_ci[1]:.4f}] | dMacro: {mac - 0.4305:+.4f}")