"""
SPC-Driven Machine Learning Pipeline for Early Process Drift Detection in Fabs
Hybrid framework: U-chart SPC + Linear Regression (yield) + Random Forest (risk).
Run:  python spc_ml_pipeline.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (r2_score, mean_squared_error, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

rng = np.random.default_rng(42)

# ---------------------------------------------------------------- 1. SIMULATE FAB DATA
N_LOTS, DRIFT_START = 400, 250          # drift injected at lot 250
df = pd.DataFrame({"lot": np.arange(N_LOTS)})
df["units"] = rng.integers(80, 160, N_LOTS)                 # wafers per lot (varies -> U-chart)

df["temperature"] = rng.normal(350, 1.5, N_LOTS)
df["pressure"]    = rng.normal(2.0, 0.05, N_LOTS)
df["etch_time"]   = rng.normal(60, 1.0, N_LOTS)
df["gas_flow"]    = rng.normal(100, 2.0, N_LOTS)
# slow upward drift in temperature + mild pressure drift after DRIFT_START
k = np.clip(np.arange(N_LOTS) - DRIFT_START, 0, None)
df["temperature"] += 0.04 * k
df["pressure"]    += 0.0006 * k

# defect rate per unit depends on deviation from nominal (quadratic) + noise
dev = ((df.temperature - 350) / 1.5) ** 2 * 0.05 \
    + ((df.pressure - 2.0) / 0.05) ** 2 * 0.03 \
    + ((df.etch_time - 60) / 1.0) ** 2 * 0.02 \
    + ((df.gas_flow - 100) / 2.0) ** 2 * 0.01
df["true_rate"] = 0.8 + dev
df["defects"] = rng.poisson(df.true_rate * df.units)
df["yield"] = np.clip(1 - df.defects / (df.units * 4), 0, 1) * 100   # % yield proxy

# ---------------------------------------------------------------- 2. SPC: U-CHART
BASELINE = 100                                           # Phase I: first 100 lots set the limits
u_bar = df.defects[:BASELINE].sum() / df.units[:BASELINE].sum()
df["u"]   = df.defects / df.units
df["ucl"] = u_bar + 3 * np.sqrt(u_bar / df.units)
df["lcl"] = np.maximum(u_bar - 3 * np.sqrt(u_bar / df.units), 0)
df["z"]   = (df.u - u_bar) / np.sqrt(u_bar / df.units)   # distance from centre line in sigmas
df["ooc"] = ((df.u > df.ucl) | (df.u < df.lcl)).astype(int)

def run_rule(side, length=8):
    """1 where the last `length` points are all on the same side of the centre line."""
    return (side.rolling(length).sum().abs() == length).astype(int)
df["run8"] = run_rule(np.sign(df.u - u_bar))
df["spc_alarm"] = ((df.ooc == 1) | (df.run8 == 1)).astype(int)

# ---------------------------------------------------------------- 3. FEATURES (hybrid SPC + sensors)
sensors = ["temperature", "pressure", "etch_time", "gas_flow"]
feat = pd.DataFrame(index=df.index)
for s_ in sensors:                       # standardise against the in-control baseline (Phase I)
    z_ = (df[s_] - df[s_][:BASELINE].mean()) / df[s_][:BASELINE].std()
    feat[f"{s_}_z"]    = z_
    feat[f"{s_}_z2"]   = z_ ** 2         # quadratic effect on defects; also lets models extrapolate
    feat[f"{s_}_z2_rm5"] = (z_ ** 2).rolling(5).mean()
# SPC features use only PAST lots (shift) -> no leakage from the current lot's defects
feat["u_z_prev"]        = df.z.shift(1)
feat["u_z_rm5_prev"]    = df.z.rolling(5).mean().shift(1)
feat["ooc_cnt10_prev"]  = df.ooc.rolling(10).sum().shift(1)
feat["run8_prev"]       = df.run8.shift(1)

# high-risk = yield more than 1 sigma below the in-control baseline mean
RISK_THR = df["yield"][:BASELINE].mean() - 1 * df["yield"][:BASELINE].std()
y_reg = df["yield"]
y_clf = (df["yield"] < RISK_THR).astype(int)

valid = feat.dropna().index
X, yr, yc = feat.loc[valid], y_reg.loc[valid], y_clf.loc[valid]

# ---------------------------------------------------------------- 4. TIME-BASED SPLIT + MODELS
# Train on early in-control lots, test on later lots (which contain the drift).
TRAIN_END = 200
split = int((X.index < TRAIN_END).sum())
Xtr, Xte = X.iloc[:split], X.iloc[split:]
lin = LinearRegression().fit(Xtr, yr.iloc[:split])
pred = lin.predict(Xte)
r2, rmse = r2_score(yr.iloc[split:], pred), mean_squared_error(yr.iloc[split:], pred) ** 0.5

rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=3, random_state=0)
rf.fit(Xtr, yc.iloc[:split])
prob = rf.predict_proba(Xte)[:, 1]
clf_pred = (prob > 0.5).astype(int)

print(f"Risk threshold (yield < {RISK_THR:.2f}%)  | high-risk lots in train/test: "
      f"{yc.iloc[:split].sum()}/{yc.iloc[split:].sum()}")
print(f"\nLinear Regression  R2={r2:.3f}  RMSE={rmse:.3f} yield-points")
print("\nRandom Forest risk classifier:\n",
      classification_report(yc.iloc[split:], clf_pred, zero_division=0))

# ---------------------------------------------------------------- 5. EARLY DRIFT DETECTION
def first_alarm(flags, lots, after, persist=3):
    """first lot >= `after` where `persist` consecutive alarms occur."""
    f = pd.Series(flags, index=lots)
    f = f[f.index >= after]
    hit = f.rolling(persist).sum() == persist
    return int(hit[hit].index[0] - (persist - 1)) if hit.any() else None

# fair baseline: classic Shewhart rule only (point outside 3-sigma limits)
shewhart = first_alarm(df.ooc.loc[Xte.index].values, Xte.index, DRIFT_START)
spc_full = first_alarm(df.spc_alarm.loc[Xte.index].values, Xte.index, DRIFT_START)
# ML alarm rule: 5-lot moving average of the RF risk probability above 0.4
ml_flags = (pd.Series(prob, index=Xte.index).rolling(5).mean() > 0.4).astype(int).values
ml       = first_alarm(ml_flags, Xte.index, DRIFT_START, persist=1)
# false alarms before drift (test period)
pre = Xte.index < DRIFT_START
fa_ml = int(ml_flags[pre].sum()); fa_spc = int(df.ooc.loc[Xte.index][pre].sum())
print(f"Drift starts at lot {DRIFT_START}")
print(f"First alarm -> Shewhart U-chart: {shewhart} | U-chart + run rule: {spc_full} | ML: {ml}")
if ml and shewhart:
    print(f"ML flagged the drift {shewhart - ml} lots earlier than the plain U-chart")
print(f"Pre-drift false alarms in test window -> U-chart: {fa_spc}, ML: {fa_ml}")

# ---------------------------------------------------------------- 6. PLOTS
fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(df.lot, df.u, marker="o", ms=3, lw=1, label="u = defects/unit")
ax.axhline(u_bar, color="g", label="Centre line")
ax.step(df.lot, df.ucl, color="r", ls="--", label="UCL"); ax.step(df.lot, df.lcl, color="r", ls="--", label="LCL")
ax.scatter(df.lot[df.ooc == 1], df.u[df.ooc == 1], color="red", zorder=5, label="Out of control")
ax.axvline(DRIFT_START, color="k", ls=":", label="True drift start")
ax.set(title="U-chart of defects per unit", xlabel="Lot", ylabel="Defects / unit"); ax.legend(ncol=3, fontsize=8)
plt.tight_layout(); plt.savefig("/mnt/user-data/outputs/1_u_chart.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(Xte.index, yr.iloc[split:], label="Actual yield"); ax.plot(Xte.index, pred, label="Predicted (Linear Reg.)")
ax.axvline(DRIFT_START, color="k", ls=":"); ax.set(title=f"Yield prediction (R²={r2:.2f}, RMSE={rmse:.2f})", xlabel="Lot", ylabel="Yield %"); ax.legend()
plt.tight_layout(); plt.savefig("/mnt/user-data/outputs/2_yield_prediction.png", dpi=130); plt.close()

ConfusionMatrixDisplay(confusion_matrix(yc.iloc[split:], clf_pred, labels=[0, 1]),
                       display_labels=["OK", "High risk"]).plot(cmap="Blues")
plt.title("Random Forest risk classification (test set)"); plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/3_confusion_matrix.png", dpi=130); plt.close()

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values().tail(10)
imp.plot.barh(figsize=(8, 4), title="Top feature importances (Random Forest)")
plt.tight_layout(); plt.savefig("/mnt/user-data/outputs/4_feature_importance.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(Xte.index, prob, label="ML risk probability")
ax.axhline(0.5, color="gray", ls="--"); ax.axvline(DRIFT_START, color="k", ls=":", label="True drift start")
if ml: ax.axvline(ml, color="orange", label=f"First ML alarm (lot {ml})")
if shewhart: ax.axvline(shewhart, color="red", label=f"First U-chart alarm (lot {shewhart})")
ax.set(title="Early drift detection: ML vs U-chart", xlabel="Lot"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig("/mnt/user-data/outputs/5_early_detection.png", dpi=130); plt.close()
print("\nSaved plots to /mnt/user-data/outputs/")
