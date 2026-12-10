import sys, json, joblib, numpy as np, pandas as pd
sys.path.insert(0, "/home/user/hit-factors/mission3")
import hit_model as hm
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
from sklearn.inspection import partial_dependence
R = "/tmp/claude-0/-home-user-hit-factors/4b221db1-7f65-5c36-9283-7b24881116df/scratchpad/real/"
df = hm.load_base(R + "base_clean.csv"); y = df.is_hit
X = hm.select_features(df, "audio"); Xg = hm.select_features(df, "audio+genre")
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
b = joblib.load(R + "outputs/best_model.joblib"); pipe = b["pipeline"]
p = pipe.predict_proba(X_te)[:, 1]
out = {"thr": b["threshold"]}
fpr, tpr, _ = roc_curve(y_te, p); pr, rc, _ = precision_recall_curve(y_te, p)
np.savez("curves.npz", fpr=fpr, tpr=tpr, pr=pr, rc=rc)
# hit rate by score decile
dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
out["decile_hit_rate"] = pd.Series(y_te.to_numpy()).groupby(dec.to_numpy()).mean().tolist()
# partial dependence (sample of training data)
Xs = X_tr.sample(8000, random_state=0)
pdp = {}
for f in ["acousticness", "loudness", "energy", "instrumentalness", "duration_min", "valence", "danceability", "speechiness"]:
    r = partial_dependence(pipe, Xs, [f], grid_resolution=30, percentiles=(0.02, 0.98))
    pdp[f] = {"x": r["grid_values"][0].tolist(), "y": r["average"][0].tolist()}
for f in ["explicit", "mode"]:
    pdp[f] = {v: float(pipe.predict_proba(Xs.assign(**{f: v}))[:, 1].mean()) for v in [0, 1]}
out["pdp"] = pdp
# raw hit rates for context
out["explicit_rate"] = df.groupby("explicit").is_hit.mean().to_dict()
# genre check: is the genre gain only the 'unknown' category?
cv = StratifiedKFold(5, shuffle=True, random_state=42)
m = (df.genre != "unknown").to_numpy()
g = {}
for name, XX in [("audio", X[m]), ("audio+genre", Xg[m])]:
    fs = "audio" if name == "audio" else "audio+genre"
    pp = hm.build_pipeline("xgboost", fs, y=y[m], df=XX)
    g[name] = float(cross_val_score(pp, XX, y[m], cv=cv, scoring="roc_auc").mean())
out["genre_without_unknown"] = g
out["genre_rates"] = pd.crosstab(df.genre, df.is_hit, normalize="columns").round(4).to_dict()
out["hit_rate_by_genre"] = df.groupby("genre").is_hit.mean().round(4).to_dict()
json.dump(out, open("results.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "pdp"}, indent=1, default=float))
