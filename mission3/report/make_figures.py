import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/tmp/claude-0/-home-user-hit-factors/4b221db1-7f65-5c36-9283-7b24881116df/scratchpad/real/outputs/"
o = json.load(open("results.json")); c = np.load("curves.npz")
TEAL, PURPLE, GREY, INK, MUTED = "#1f9e89", "#7b5ccc", "#b8b8b8", "#222222", "#555555"
plt.rcParams.update({"font.family": "Inter", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 13, "figure.dpi": 200, "savefig.bbox": "tight"})
def lab(ax, bars, fmt="{:.2f}", dy=0.01):
    for b in bars: ax.text(b.get_x()+b.get_width()/2, b.get_height()+dy, fmt.format(b.get_height()), ha="center", va="bottom", color=MUTED, fontsize=10)

# F1: model comparison
cv = pd.read_csv(O + "cv_model_comparison.csv").set_index("model")
names = {"baseline_prior": "Baseline\n(prior)", "baseline_stratified": "Baseline\n(random)", "logreg": "Logistic\nregression", "random_forest": "Random\nforest", "xgboost": "XGBoost"}
cols = [GREY, GREY, TEAL, PURPLE, TEAL]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, m, t, base in [(axes[0], "roc_auc", "ROC-AUC (ranking quality)", .5), (axes[1], "pr_auc", "PR-AUC (precision on rare hits)", .048)]:
    bars = ax.bar([names[i] for i in cv.index], cv[m], yerr=cv[m+"_sd"], color=cols, width=.65, capsize=3, error_kw={"ecolor": "#666"})
    lab(ax, bars, dy=.012 if m == "roc_auc" else .006); ax.set_title(t)
    ax.axhline(base, ls="--", color="#888", lw=1.2); ax.text(4.42, base, f"random ({base})", va="bottom", ha="right", fontsize=9, color="#888")
    ax.tick_params(axis="x", labelsize=9.5)
axes[0].set_ylim(.4, .9); axes[1].set_ylim(0, .25); axes[0].set_ylabel("score (5-fold CV, mean ± sd)")
fig.tight_layout(); fig.savefig("fig/f1_models.png"); plt.close()

# F2: ROC & PR curves on test
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
ax = axes[0]; ax.plot(c["fpr"], c["tpr"], color=PURPLE, lw=2, label="Random forest (AUC = 0.795)")
ax.plot([0, 1], [0, 1], ls="--", color="#888", lw=1.2, label="Random (AUC = 0.5)")
ax.set_xlabel("False positive rate (non-hits flagged)"); ax.set_ylabel("True positive rate (hits found)"); ax.set_title("ROC curve"); ax.legend(frameon=False, loc="lower right"); ax.grid(True)
ax = axes[1]; ax.plot(c["rc"], c["pr"], color=PURPLE, lw=2, label="Random forest (AP = 0.197)")
ax.axhline(.048, ls="--", color="#888", lw=1.2, label="Random (AP = 0.048)")
ax.set_xlabel("Recall (share of hits found)"); ax.set_ylabel("Precision (share of flagged songs that are hits)"); ax.set_title("Precision-recall curve"); ax.legend(frameon=False); ax.set_ylim(0, 1); ax.grid(True)
fig.tight_layout(); fig.savefig("fig/f2_curves.png"); plt.close()

# F3: deciles
d = np.array(o["decile_hit_rate"]) * 100
fig, ax = plt.subplots(figsize=(9, 3.8))
bars = ax.bar(range(1, 11), d, color=[TEAL]*9 + [PURPLE], width=.7); lab(ax, bars, "{:.1f}%", .3)
ax.axhline(4.8, ls="--", color="#888", lw=1.2); ax.text(.5, 5.1, "average hit rate (4.8%)", fontsize=9, color="#888")
ax.set_xticks(range(1, 11), [f"D{i}" for i in range(1, 11)]); ax.set_xlabel("Decile of model score (D1 = lowest 10 %, D10 = highest 10 %)")
ax.set_ylabel("Share of hits (%)"); ax.set_title("Hit rate by model score decile (test set)")
fig.tight_layout(); fig.savefig("fig/f3_deciles.png"); plt.close()

# F4: permutation importance
pi = pd.read_csv(O + "permutation_importance.csv").iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.grid(True, axis="x"); ax.grid(False, axis="y")
bars = ax.barh(pi.variable, pi.importance, xerr=pi.sd, color=[PURPLE if v >= .02 else TEAL for v in pi.importance], capsize=2, error_kw={"ecolor": "#666"})
for b in bars: ax.text(b.get_width()+.002, b.get_y()+b.get_height()/2, f"{b.get_width():.3f}", va="center", fontsize=9, color=MUTED)
ax.set_xlabel("Drop in PR-AUC when the variable is shuffled"); ax.set_title("Which variables the model relies on")
fig.tight_layout(); fig.savefig("fig/f4_importance.png"); plt.close()

# F5: partial dependence
pdp = o["pdp"]; feats = ["acousticness", "loudness", "energy", "instrumentalness", "duration_min", "valence"]
units = {"loudness": "dB", "duration_min": "minutes"}
fig, axes = plt.subplots(2, 4, figsize=(13, 5.8)); axes = axes.ravel()
for ax, f in zip(axes, feats):
    ax.plot(pdp[f]["x"], pdp[f]["y"], color=PURPLE, lw=2.2); ax.set_title(f, fontsize=11.5); ax.set_ylim(.1, .34); ax.grid(True)
    if f in units: ax.set_xlabel(units[f], fontsize=9)
for ax, f in zip(axes[6:], ["explicit", "mode"]):
    v = pdp[f]; bars = ax.bar(["0 (no)" if f == "explicit" else "0 (minor)", "1 (yes)" if f == "explicit" else "1 (major)"], [v["0"], v["1"]], color=[TEAL, PURPLE], width=.55)
    lab(ax, bars, dy=.008); ax.set_title(f, fontsize=11.5); ax.set_ylim(0, .55)
for ax in (axes[0], axes[4]): ax.set_ylabel("average model score")
fig.suptitle("Direction of the effects: average model score when one variable changes (partial dependence)", fontweight="bold", fontsize=13)
fig.tight_layout(); fig.savefig("fig/f5_pdp.png"); plt.close()

# F6: robustness and genre
rb = pd.read_csv(O + "robustness.csv").set_index("model"); gn = pd.read_csv(O + "cv_audio_vs_genre.csv").set_index("model")
items = [("All songs\n(stratified CV)", rb.loc["stratified CV", "roc_auc"], PURPLE), ("Artist-grouped\nCV", rb.loc["artist-grouped CV", "roc_auc"], PURPLE),
         ("2000-2011\nonly", rb.loc["era 2000-2011", "roc_auc"], TEAL), ("2012-2020\nonly", rb.loc["era 2012-2020", "roc_auc"], TEAL),
         ("XGBoost\naudio", gn.loc["xgboost | audio", "roc_auc"], GREY), ("XGBoost\naudio + genre", gn.loc["xgboost | audio+genre", "roc_auc"], "#d08c2c")]
fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar([i[0] for i in items], [i[1] for i in items], color=[i[2] for i in items], width=.62); lab(ax, bars, dy=.006)
ax.axvline(3.5, color="#ccc", lw=1); ax.set_ylim(.6, .93); ax.set_ylabel("ROC-AUC (5-fold CV)")
ax.text(1.5, .912, "Random forest, audio only", ha="center", fontsize=10, color=MUTED); ax.text(4.5, .912, "Effect of adding genre", ha="center", fontsize=10, color=MUTED)
ax.set_title("Robustness checks", pad=18); ax.tick_params(axis="x", labelsize=9.5)
fig.tight_layout(); fig.savefig("fig/f6_robustness.png"); plt.close()
print("ok")
