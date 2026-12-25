import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from scipy.stats import chi2

# ==========================================================
# 1. KONFIGURASI SESUAI KOLOM ASLI CSV
# ==========================================================
DATA_PATH = "features_windows_1.0s.csv"
EVENT_COL = "event_id"
LABEL_COL = "state"
SWEPT_CLASS = "swept"
N_BOOT = 1000
RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)

df = pd.read_csv(DATA_PATH).dropna(subset=[EVENT_COL, LABEL_COL]).reset_index(drop=True)
print(f"Loaded {DATA_PATH} | Shape: {df.shape} | Kelas: {df[LABEL_COL].unique().tolist()}")

FEATURES_RAW = [
    "spd_raw_geom", "spd_raw_h", "vx_raw_geom", "vy_raw_geom",
    "spd_std_geom", "straightness", "cos_flow", "rel_flow_spd",
    "aspect_ratio", "occ_rate"
]
FEATURES_CMC = [
    "spd_cmc_geom", "spd_cmc_h", "vx_cmc_geom", "vy_cmc_geom",
    "spd_std_geom", "straightness", "cos_flow", "rel_flow_spd",
    "aspect_ratio", "occ_rate"
]

# ==========================================================
# 2. METRIK & FAST NUMPY BOOTSTRAP
# ==========================================================
def compute_metrics(y_true, y_pred, swept_label=SWEPT_CLASS):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[swept_label], average=None, zero_division=0
    )
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return float(p[0]), float(r[0]), float(f1[0]), float(macro_f1)

def fast_f1_swept(y_true, y_pred, swept_label=SWEPT_CLASS):
    tp = np.sum((y_true == swept_label) & (y_pred == swept_label))
    fp = np.sum((y_true != swept_label) & (y_pred == swept_label))
    fn = np.sum((y_true == swept_label) & (y_pred != swept_label))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0

def build_event_indices(event_arr):
    unique_ev = np.unique(event_arr)
    return [np.where(event_arr == e)[0] for e in unique_ev]

def fast_bootstrap_ci(y_true, y_pred, ev_indices, n_boot=N_BOOT):
    n_ev = len(ev_indices)
    f1s = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_ev, size=n_ev)
        idx = np.concatenate([ev_indices[i] for i in pick])
        f1s[b] = fast_f1_swept(y_true[idx], y_pred[idx])
    return float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))

def fast_paired_bootstrap(y_true, pred_a, pred_b, ev_indices, n_boot=N_BOOT):
    n_ev = len(ev_indices)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n_ev, size=n_ev)
        idx = np.concatenate([ev_indices[i] for i in pick])
        diffs[b] = fast_f1_swept(y_true[idx], pred_a[idx]) - fast_f1_swept(y_true[idx], pred_b[idx])
    p_one = float(np.mean(diffs <= 0))
    p_two = float(min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))))
    return p_one, p_two

def mcnemar_test(y_true, pred_a, pred_b):
    a_ok = (y_true == pred_a)
    b_ok = (y_true == pred_b)
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return 0.0, 1.0, b, c
    stat = ((abs(b - c) - 1) ** 2) / (b + c)
    pval = 1.0 - chi2.cdf(stat, df=1)
    return float(stat), float(pval), b, c

# ==========================================================
# 3. 5-FOLD CROSS-EVENT
# ==========================================================
events = sorted(df[EVENT_COL].unique())
n_folds = min(5, len(events))
fold_map = {ev: i % n_folds for i, ev in enumerate(events)}
df["fold"] = df[EVENT_COL].map(fold_map)

y_all = df[LABEL_COL].values
non_swept_fallback = df[df[LABEL_COL] != SWEPT_CLASS][LABEL_COL].mode()[0]
ev_indices = build_event_indices(df[EVENT_COL].values)

preds = {
    "B0_Majority": np.full(len(df), df[LABEL_COL].mode()[0], dtype=object),
    "B1_Uncompensated": np.empty(len(df), dtype=object),
    "B3_Flow_mag": np.empty(len(df), dtype=object),
    "B5_HistGBDT": np.empty(len(df), dtype=object),
    "Rule_ours": np.empty(len(df), dtype=object),
    "LogReg_ours": np.empty(len(df), dtype=object),
}

X_raw = df[FEATURES_RAW].fillna(0).values
X_cmc = df[FEATURES_CMC].fillna(0).values
flow_spd = df["rel_flow_spd"].fillna(0).values
spd_cmc = df["spd_cmc_geom"].fillna(0).values
cos_f = df["cos_flow"].fillna(0).values

chosen_C = []
chosen_rule = []

for f in range(n_folds):
    print(f"Running fold {f+1}/{n_folds}...")
    tr = (df["fold"] != f).values
    te = (df["fold"] == f).values

    # B1 Uncompensated
    clf_b1 = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(class_weight="balanced", max_iter=1000))])
    clf_b1.fit(X_raw[tr], y_all[tr])
    preds["B1_Uncompensated"][te] = clf_b1.predict(X_raw[te])

    # B3 Flow magnitude (threshold pada rel_flow_spd di train fold)
    best_th_f, best_f1_f = 0.0, -1.0
    for th in np.quantile(flow_spd[tr], np.linspace(0.05, 0.85, 17)):
        p_tr = np.where(flow_spd[tr] >= th, SWEPT_CLASS, non_swept_fallback)
        score = fast_f1_swept(y_all[tr], p_tr)
        if score > best_f1_f:
            best_f1_f, best_th_f = score, th
    preds["B3_Flow_mag"][te] = np.where(flow_spd[te] >= best_th_f, SWEPT_CLASS, non_swept_fallback)

    # B5 HistGradientBoosting
    clf_b5 = HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    clf_b5.fit(X_cmc[tr], y_all[tr])
    preds["B5_HistGBDT"][te] = clf_b5.predict(X_cmc[te])

    # Rule (ours): spd_cmc_geom >= tau & cos_flow >= theta
    best_tau, best_theta, best_r_f1 = 0.0, -1.0, -1.0
    for tau in np.quantile(spd_cmc[tr], np.linspace(0.05, 0.7, 14)):
        for theta in np.linspace(-0.2, 0.8, 11):
            p_tr = np.where((spd_cmc[tr] >= tau) & (cos_f[tr] >= theta), SWEPT_CLASS, non_swept_fallback)
            score = fast_f1_swept(y_all[tr], p_tr)
            if score > best_r_f1:
                best_r_f1, best_tau, best_theta = score, tau, theta
    preds["Rule_ours"][te] = np.where((spd_cmc[te] >= best_tau) & (cos_f[te] >= best_theta), SWEPT_CLASS, non_swept_fallback)
    chosen_rule.append((round(float(best_tau), 4), round(float(best_theta), 4)))

    # LogReg (ours) — tune C
    best_c, best_f1_tr = 1.0, -1.0
    for c_val in [0.01, 0.1, 1.0, 10.0]:
        clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000))])
        clf.fit(X_cmc[tr], y_all[tr])
        score = fast_f1_swept(y_all[tr], clf.predict(X_cmc[tr]))
        if score > best_f1_tr:
            best_f1_tr, best_c = score, c_val
    clf_lr = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=best_c, class_weight="balanced", max_iter=1000))])
    clf_lr.fit(X_cmc[tr], y_all[tr])
    preds["LogReg_ours"][te] = clf_lr.predict(X_cmc[te])
    chosen_C.append(best_c)

# ==========================================================
# 4. HASIL TABEL V + UJI H1
# ==========================================================
print("\nMenghitung Bootstrap 95% CI...")
rows = []
for m, y_p in preds.items():
    p, r, f1_s, macro = compute_metrics(y_all, y_p)
    ci_lo, ci_hi = fast_bootstrap_ci(y_all, y_p, ev_indices)
    rows.append({
        "Method": m,
        "Precision": round(p, 4),
        "Recall": round(r, 4),
        "F1_swept": round(f1_s, 4),
        "CI_95_low": round(ci_lo, 4),
        "CI_95_high": round(ci_hi, 4),
        "Macro_F1": round(macro, 4),
    })

res_df = pd.DataFrame(rows)
print("\n=== TABEL V: CROSS-EVENT 5-FOLD ===")
print(res_df.to_string(index=False))

# Bandingkan metode terbaik kamu vs baseline terbaik (berdasarkan F1_swept)
ours_candidates = ["Rule_ours", "LogReg_ours"]
best_ours = max(ours_candidates, key=lambda m: res_df.loc[res_df["Method"] == m, "F1_swept"].values[0])
baselines = [m for m in preds.keys() if m not in ours_candidates]
best_base = max(baselines, key=lambda m: res_df.loc[res_df["Method"] == m, "F1_swept"].values[0])

p_one, p_two = fast_paired_bootstrap(y_all, preds[best_ours], preds[best_base], ev_indices)
chi2_stat, mcnemar_p, b_cnt, c_cnt = mcnemar_test(y_all, preds[best_ours], preds[best_base])

print(f"\n=== UJI HIPOTESIS H1 ({best_ours} vs {best_base}) ===")
print(f"Paired bootstrap p-value (1-sided / 2-sided): {p_one:.4f} / {p_two:.4f}")
print(f"McNemar chi2 = {chi2_stat:.4f}, p-value = {mcnemar_p:.4f} (b={b_cnt}, c={c_cnt})")

best_row = res_df.loc[res_df["Method"] == best_ours].iloc[0]
print(f"\n=== EVALUASI TARGET H1 ({best_ours}: F1={best_row['F1_swept']:.4f} [{best_row['CI_95_low']:.4f}, {best_row['CI_95_high']:.4f}]) ===")
for tgt in [0.75, 0.78, 0.80]:
    status = "TERCAPAI (point >= target)" if best_row["F1_swept"] >= tgt else ("MUNGKIN (target dalam CI)" if best_row["CI_95_high"] >= tgt else "BELUM TERCAPAI")
    print(f"Target {tgt:.2f}: {status}")

print(f"\nChosen C per fold (LogReg_ours): {chosen_C}")
print(f"Chosen (tau, theta) per fold (Rule_ours): {chosen_rule}")

res_df.to_csv("table5_results.csv", index=False)
print("\nSaved to table5_results.csv")