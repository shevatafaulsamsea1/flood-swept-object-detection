import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

# ==========================================
# 1. LOAD DATA
# ==========================================
FILE_PATH = "features_windows_1.0s.csv"
df = pd.read_csv(FILE_PATH)

COL_CLIP = "clip_id"
COL_TRACK = "track_id"
COL_TRUE = "state"
COL_SPD = "spd_cmc_geom"   # skala data: 0.00 - 0.25 (median 0.02 - 0.09)

# Bersihkan data (pastikan tanpa uncertain)
df_valid = df[df[COL_TRUE] != "uncertain"].copy()
df_valid["win_idx"] = df_valid.groupby([COL_CLIP, COL_TRACK]).cumcount() + 1

# Grid tau sesuai rentang asli spd_cmc_geom
GRID_TAU = np.linspace(0.0, 0.25, 26)

# Aturan sederhana berbasis kecepatan saja (karena cos_flow == 0 semua di file ini):
# Jika spd_cmc_geom <= tau -> swept (pada datamu, median swept lebih rendah: 0.0206)
# Jika spd_cmc_geom > tau  -> self_propelled
def predict_tau_only(sub_df, tau):
    return np.where(sub_df[COL_SPD] <= tau, "swept", "self_propelled")

# ==========================================
# 2. PLOT SENSITIVITAS TERHADAP tau
# ==========================================
f1_swept_tau, f1_macro_tau = [], []
for t in GRID_TAU:
    y_pred = predict_tau_only(df_valid, t)
    f1_swept_tau.append(f1_score(df_valid[COL_TRUE], y_pred, labels=["swept"], average="macro", zero_division=0))
    f1_macro_tau.append(f1_score(df_valid[COL_TRUE], y_pred, labels=["swept", "stationary", "self_propelled"], average="macro", zero_division=0))

best_idx = int(np.argmax(f1_macro_tau))
BEST_TAU = float(GRID_TAU[best_idx])

plt.figure(figsize=(6.5, 4))
plt.plot(GRID_TAU, f1_swept_tau, marker="o", label="Swept F1")
plt.plot(GRID_TAU, f1_macro_tau, marker="s", label="Macro-F1")
plt.axvline(BEST_TAU, color="red", linestyle="--", label=f"Best τ={BEST_TAU:.2f}")
plt.xlabel("τ (spd_cmc_geom threshold)")
plt.ylabel("F1 Score")
plt.title("Sensitivity to τ (spd_cmc_geom)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fig_sensitivity_tau.png", dpi=300)
plt.show()

print(f"Best τ = {BEST_TAU:.2f} -> Swept F1 = {f1_swept_tau[best_idx]:.4f} | Macro-F1 = {f1_macro_tau[best_idx]:.4f}")

# ==========================================
# 3. KURVA WINDOWS-TO-DECISION (Latensi)
# ==========================================
df_valid["y_pred"] = predict_tau_only(df_valid, BEST_TAU)

swept_windows = []
for (cid, tid), grp in df_valid[df_valid[COL_TRUE] == "swept"].groupby([COL_CLIP, COL_TRACK]):
    preds = grp["y_pred"].values
    if np.mean(preds == "swept") >= 0.5:
        cum_swept = np.cumsum(preds == "swept")
        n_obs = np.arange(1, len(preds) + 1)
        stable_idx = np.where((cum_swept / n_obs) >= 0.5)[0]
        if len(stable_idx) > 0:
            swept_windows.append(int(stable_idx[0] + 1))

med_w = np.median(swept_windows)
q1, q3 = np.percentile(swept_windows, [25, 75])
print("\n=== WINDOWS TO DECISION (Swept Tracks) ===")
print(f"Jumlah track benar : {len(swept_windows)}")
print(f"Median             : {med_w:.1f} windows ({med_w:.1f} s)")
print(f"IQR (Q1 - Q3)      : {q1:.1f} - {q3:.1f} windows")

max_n = min(20, int(df_valid["win_idx"].max()))
n_values = list(range(1, max_n + 1))
f1_vs_n = []
for n in n_values:
    sub_n = df_valid[df_valid["win_idx"] <= n]
    f1_vs_n.append(f1_score(sub_n[COL_TRUE], sub_n["y_pred"], labels=["swept"], average="macro", zero_division=0))

plt.figure(figsize=(6.5, 4))
plt.plot(n_values, f1_vs_n, marker="o", color="tab:blue", linewidth=2, label="Swept F1")
plt.axvline(med_w, color="red", linestyle="--", label=f"Median = {med_w:.1f} windows")
plt.xlabel("Observed 1.0s Windows (n)")
plt.ylabel("Swept-class F1")
plt.title("Windows-to-Decision Curve")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("fig_frames_to_decision.png", dpi=300)
plt.show()