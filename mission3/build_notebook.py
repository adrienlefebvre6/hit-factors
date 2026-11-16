"""Generates mission3_classification.ipynb (run once; edit the notebook afterwards if you prefer)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Mission 3 - Hit prediction model (part 1: classification)

**Question:** from a song's own characteristics, can we predict whether it enters the Billboard Hot 100 (`is_hit`)?

What this notebook does:
1. picks the input variables and checks that nothing derived from success gets in;
2. sets up a **reusable scikit-learn pipeline** (`hit_model.py`), which missions 4 and 5 import as is;
3. compares **logistic regression, random forest and XGBoost** against **simple baselines**, with **stratified 5-fold cross-validation**, class weights and F1 / precision / recall / ROC-AUC (+ PR-AUC);
4. keeps the best model, picks a decision threshold, evaluates it once on a held-out test set;
5. reports the **most important variables** (permutation importance, model importance, coefficients, partial dependence);
6. checks robustness (artist-grouped CV, model per era).

Input: `base_clean.csv` (read-only, never modified). Put it next to this notebook or set `DATA_PATH`.
""")

code("""
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             average_precision_score, classification_report, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)

import hit_model as hm

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")
pd.set_option("display.float_format", "{:.3f}".format)

DATA_PATH = Path("base_clean.csv") if Path("base_clean.csv").exists() else Path("../base_clean.csv")
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
SEED = hm.RANDOM_STATE
N_FOLDS = 5
""")

md("## 1. Data")
code("""
df = hm.load_base(DATA_PATH)
y = df[hm.TARGET].astype(int)
print(f"{len(df):,} songs, {y.sum():,} hits ({y.mean():.2%})")
if "era" in df:
    display(df.groupby("era")[hm.TARGET].agg(songs="size", hits="sum", hit_rate="mean"))
""")

md("""
## 2. Input variables

| Kept (v1: audio features) | Why |
|---|---|
| `danceability`, `energy`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo` | Spotify audio features, intrinsic to the song |
| `duration_min` | duration (from `duration_ms`) |
| `mode`, `explicit` | binary |
| `key`, `time_signature` | categorical, one-hot encoded (key 0-11 is not an ordered scale) |
| `genre` | **only in the `audio+genre` variant** (see section 5) |

| Excluded | Why |
|---|---|
| `peak_position`, `wks_on_chart`, `first_chart_week`, `days_to_chart`, `still_charting` | consequences of success = leakage |
| `popularity`, `views` | measured after success |
| release month / weekday, `release_date`, `release_precision` | dates missing for 44 % of hits vs 0 % of non-hits: even "date is missing" would reveal the class |
| `lyrics`, `language_ft`, `lyr_*` | lyrics missing for 49 % of non-hits vs 9 % of hits (same problem); lyrics features come from missions 6-7 on the subset with lyrics |
| `relabeled_hit`, `spotify_genres` | cleaning flag / raw text (the grouped `genre` is used instead) |
| `year` | definition differs between hits (chart year) and non-hits (release year), and the hit rate per year is a sampling artefact, not a song property |
| `id`, `song`, `artist`, raw `genres` | identifiers / raw text. Artist effect = mission 8 |

Variables from missions 6-8 (lyrics, featured artists, artist history) will go into `hm.NUMERIC_EXTRA` / `hm.CATEGORICAL_EXTRA`.
""")
code("""
FEATURE_SET = "audio"
X = hm.select_features(df, FEATURE_SET)
X_genre = hm.select_features(df, "audio+genre")

# safety net: no leakage column can be in X
assert not set(X_genre.columns) & set(hm.LEAKAGE + hm.EXCLUDED), "leakage!"
print("Inputs:", list(X.columns))
display(X.describe(include="all").T[["count", "mean", "std", "min", "max"]])
print("Missing values per column:"); print(X.isna().mean()[X.isna().any()].round(4))
""")

md("""
## 3. Split and validation scheme

- **Held-out test set (20 %, stratified)**: touched only once, at the very end.
- On the remaining 80 %: **stratified 5-fold CV** to compare models (each fold keeps the ~5 % hit rate).
- Imbalance: `class_weight="balanced"` (logistic regression, random forest) and `scale_pos_weight = n_neg / n_pos` (XGBoost). No resampling, so the probabilities stay interpretable up to a monotonic rescaling.
- Metrics: **ROC-AUC** (ranking quality, threshold-free), **PR-AUC** (average precision, more informative than ROC-AUC when positives are rare: baseline = hit rate), **F1, precision, recall** at the 0.5 threshold. Accuracy is useless here (95 % by always saying "no").
""")
code("""
X_tr, X_te, y_tr, y_te, X_tr_g, X_te_g = train_test_split(
    X, y, X_genre, test_size=0.2, stratify=y, random_state=SEED)
idx_tr = X_tr.index
print(f"train: {len(X_tr):,} ({y_tr.mean():.2%} hits) | test: {len(X_te):,} ({y_te.mean():.2%} hits)")

cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
           "f1": "f1", "precision": "precision", "recall": "recall"}


def run_cv(model, Xd, yd, feature_set=FEATURE_SET, cv=cv, groups=None):
    pipe = hm.build_pipeline(model, feature_set, y=yd, df=Xd)
    r = cross_validate(pipe, Xd, yd, cv=cv, groups=groups, scoring=SCORING, n_jobs=1)
    return {m: r[f"test_{m}"] for m in SCORING} | {"fit_time": r["fit_time"]}
""")

md("## 4. Baselines and model comparison (5-fold CV on the training set)")
md("""
Two baselines put the scores in context:
- `baseline_prior`: always predicts the hit rate → ROC-AUC = 0.5, PR-AUC = hit rate, F1 = 0;
- `baseline_stratified`: says "hit" at random with probability = hit rate → F1 ≈ precision ≈ recall ≈ 5 %.

A model is useful only if it is clearly above these.
""")
code("""
MODELS = ["baseline_prior", "baseline_stratified", "logreg", "random_forest", "xgboost"]
cv_raw = {}
for m in MODELS:
    cv_raw[m] = run_cv(m, X_tr, y_tr)
    print(f"{m:20s} ROC-AUC {cv_raw[m]['roc_auc'].mean():.3f} | PR-AUC {cv_raw[m]['pr_auc'].mean():.3f}"
          f" | F1 {cv_raw[m]['f1'].mean():.3f}  ({cv_raw[m]['fit_time'].mean():.1f}s/fold)")


def summarize(raw):
    rows = []
    for name, r in raw.items():
        row = {"model": name}
        for k in SCORING:
            row[k] = r[k].mean(); row[k + "_sd"] = r[k].std()
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


cv_table = summarize(cv_raw)
cv_table.to_csv(OUT / "cv_model_comparison.csv")
display(cv_table[list(SCORING)].style.format("{:.3f}").background_gradient(cmap="Greens", axis=0))
""")
code("""
long = pd.concat([pd.DataFrame({"model": m, "metric": k, "score": v[k]})
                  for m, v in cv_raw.items() for k in SCORING])
plt.figure(figsize=(11, 4.5))
sns.barplot(data=long, x="metric", y="score", hue="model", errorbar="sd")
plt.axhline(y_tr.mean(), ls=":", c="grey", label="hit rate")
plt.title(f"Stratified {N_FOLDS}-fold CV (train set), mean ± sd"); plt.legend(bbox_to_anchor=(1, 1))
plt.tight_layout(); plt.savefig(OUT / "cv_model_comparison.png", dpi=150); plt.show()
""")

md("""
## 5. Does adding genre help?

`genre` comes from the **artist's** Spotify genres, and for hits and non-hits the genres come from two different sources (TidyTuesday vs. Kaggle `artists.csv`).
The share of `unknown` can therefore differ between the two groups for reasons unrelated to success. If adding genre gives a big jump, check first how much of it comes from the `unknown` category (the model may be recognising the *source*, not the genre).
""")
code("""
display(pd.crosstab(df["genre"], df[hm.TARGET], normalize="columns").rename(columns={0: "non-hits", 1: "hits"})
        .style.format("{:.1%}"))

genre_raw = {}
for m in ["logreg", "xgboost"]:
    genre_raw[f"{m} | audio"] = cv_raw[m]
    genre_raw[f"{m} | audio+genre"] = run_cv(m, X_tr_g, y_tr, feature_set="audio+genre")
genre_table = summarize(genre_raw)
genre_table.to_csv(OUT / "cv_audio_vs_genre.csv")
display(genre_table[list(SCORING)])
""")

md("""
## 6. Best model

Selection criterion: **PR-AUC** in CV (the most relevant metric for a rare positive class), ROC-AUC as tie-breaker.
F1 / precision / recall at 0.5 depend on the threshold, so they are not used to choose the model: the threshold is set in section 7.
""")
code("""
candidates = cv_table.drop(index=["baseline_prior", "baseline_stratified"])
BEST = candidates.sort_values(["pr_auc", "roc_auc"], ascending=False).index[0]
print("Best model:", BEST)
display(candidates.loc[[BEST], list(SCORING)])
""")

md("""
### 6b. Light tuning (optional)

A small random search on the best model, 3-fold CV, scored on PR-AUC. Set `TUNE = False` to skip (≈ a few minutes on the full data).
""")
code("""
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform, randint, uniform

TUNE = True
GRIDS = {
    "xgboost": {"model__max_depth": randint(3, 9), "model__learning_rate": loguniform(0.02, 0.2),
                "model__n_estimators": randint(200, 800), "model__min_child_weight": randint(1, 20),
                "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.5, 0.5)},
    "random_forest": {"model__min_samples_leaf": randint(5, 60), "model__max_features": ["sqrt", 0.3, 0.5],
                      "model__n_estimators": [200, 400]},
    "logreg": {"model__C": loguniform(1e-3, 10)},
}
best_pipe = hm.build_pipeline(BEST, FEATURE_SET, y=y_tr, df=X_tr)
if TUNE:
    search = RandomizedSearchCV(best_pipe, GRIDS[BEST], n_iter=15 if BEST != "logreg" else 10,
                                scoring="average_precision", cv=StratifiedKFold(3, shuffle=True, random_state=SEED),
                                random_state=SEED, n_jobs=1, refit=False)
    search.fit(X_tr, y_tr)
    print(f"default PR-AUC (5-fold): {cv_table.loc[BEST, 'pr_auc']:.3f} | best tuned (3-fold): {search.best_score_:.3f}")
    print(search.best_params_)
    best_pipe.set_params(**search.best_params_)
""")

md("""
## 7. Decision threshold

With 5 % of hits, a 0.5 threshold on class-weighted probabilities is arbitrary. We pick the threshold that **maximises F1 on out-of-fold predictions of the training set** (never on the test set), then apply it unchanged to the test set.
""")
code("""
oof = cross_val_predict(best_pipe, X_tr, y_tr, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
prec, rec, thr = precision_recall_curve(y_tr, oof)
f1s = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
THRESHOLD = float(thr[np.nanargmax(f1s)])
print(f"Threshold maximising OOF F1: {THRESHOLD:.3f} (F1 = {np.nanmax(f1s):.3f}) vs F1 at 0.5 = {f1_score(y_tr, oof >= .5):.3f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(thr, prec[:-1], label="precision"); ax.plot(thr, rec[:-1], label="recall"); ax.plot(thr, f1s, label="F1")
ax.axvline(THRESHOLD, c="k", ls="--", lw=1); ax.set_xlabel("threshold"); ax.legend(); ax.set_title("OOF, training set")
plt.tight_layout(); plt.savefig(OUT / "threshold.png", dpi=150); plt.show()
""")

md("## 8. Final evaluation on the held-out test set")
code("""
final = clone(best_pipe).fit(X_tr, y_tr)
p_te = final.predict_proba(X_te)[:, 1]
pred_te = (p_te >= THRESHOLD).astype(int)

base_prior = hm.build_pipeline("baseline_prior", FEATURE_SET, df=X_tr).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
rng = np.random.default_rng(SEED); base_rand = (rng.random(len(y_te)) < y_tr.mean()).astype(int)


def scores(y_true, proba, pred):
    return {"roc_auc": roc_auc_score(y_true, proba), "pr_auc": average_precision_score(y_true, proba),
            "f1": f1_score(y_true, pred, zero_division=0), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0)}


test_table = pd.DataFrame({
    f"{BEST} (threshold {THRESHOLD:.2f})": scores(y_te, p_te, pred_te),
    f"{BEST} (threshold 0.50)": scores(y_te, p_te, (p_te >= .5).astype(int)),
    "baseline_prior": scores(y_te, base_prior, np.zeros_like(y_te)),
    "baseline_stratified": scores(y_te, base_rand, base_rand),
}).T
test_table.to_csv(OUT / "test_scores.csv")
display(test_table)
print(classification_report(y_te, pred_te, target_names=["non-hit", "hit"], digits=3))
""")
code("""
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
RocCurveDisplay.from_predictions(y_te, p_te, ax=axes[0], name=BEST); axes[0].plot([0, 1], [0, 1], "k:")
PrecisionRecallDisplay.from_predictions(y_te, p_te, ax=axes[1], name=BEST)
axes[1].axhline(y_te.mean(), c="grey", ls=":", label="baseline (hit rate)"); axes[1].legend()
ConfusionMatrixDisplay.from_predictions(y_te, pred_te, display_labels=["non-hit", "hit"], ax=axes[2], cmap="Blues", colorbar=False)
axes[2].set_title(f"threshold = {THRESHOLD:.2f}")
plt.tight_layout(); plt.savefig(OUT / "test_curves.png", dpi=150); plt.show()
""")
md("""
**Lift: an easier number to explain.** Rank the test songs by predicted probability: what share of the top 1 % / 5 % / 10 % are real hits, compared with the 5 % base rate?
""")
code("""
order = np.argsort(-p_te); yt = y_te.to_numpy()[order]
lift = pd.DataFrame([{"top": f"{q:.0%}", "songs": int(len(yt) * q), "hit_rate": yt[:int(len(yt) * q)].mean(),
                      "lift_vs_random": yt[:int(len(yt) * q)].mean() / y_te.mean(),
                      "share_of_all_hits_found": yt[:int(len(yt) * q)].sum() / yt.sum()}
                     for q in [.01, .05, .10, .20]])
lift.to_csv(OUT / "test_lift.csv", index=False); display(lift)
""")

md("""
## 9. Most important variables

Three complementary views:
1. **Permutation importance on the test set** (PR-AUC drop when a column is shuffled): model-agnostic, on the original variables, our main ranking;
2. **Built-in importance** of the fitted model (gain for XGBoost, impurity for RF, |coefficient| for logistic regression);
3. **Direction** of the effect: logistic-regression coefficients (standardised variables) and partial dependence plots of the best model.
""")
code("""
perm = permutation_importance(final, X_te, y_te, scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1)
perm_df = (pd.DataFrame({"variable": X_te.columns, "importance": perm.importances_mean, "sd": perm.importances_std})
           .sort_values("importance", ascending=False))
perm_df.to_csv(OUT / "permutation_importance.csv", index=False)

plt.figure(figsize=(7, 5))
plt.barh(perm_df["variable"][::-1], perm_df["importance"][::-1], xerr=perm_df["sd"][::-1], color="#4C72B0")
plt.xlabel("PR-AUC drop when shuffled (test set)"); plt.title(f"Permutation importance, {BEST}")
plt.tight_layout(); plt.savefig(OUT / "permutation_importance.png", dpi=150); plt.show()
display(perm_df)
""")
code("""
model = final.named_steps["model"]; names = hm.feature_names(final)
if hasattr(model, "feature_importances_"):
    imp = pd.Series(model.feature_importances_, index=names).sort_values(ascending=False)
    imp.head(15)[::-1].plot.barh(figsize=(7, 5), title=f"Built-in importance, {BEST}"); plt.tight_layout(); plt.show()

# logistic regression, always fitted for the direction of effects (standardised => comparable)
lr = hm.build_pipeline("logreg", FEATURE_SET, y=y_tr, df=X_tr).fit(X_tr, y_tr)
coef = pd.Series(lr.named_steps["model"].coef_[0], index=hm.feature_names(lr))
coef = coef.reindex(coef.abs().sort_values(ascending=False).index)
coef.to_csv(OUT / "logreg_coefficients.csv", header=["coef"])
plt.figure(figsize=(7, 6))
top = coef.head(15)[::-1]; plt.barh(top.index, top.values, color=np.where(top.values > 0, "#55A868", "#C44E52"))
plt.axvline(0, c="k", lw=.8); plt.xlabel("coefficient (per 1 sd, log-odds)"); plt.title("Logistic regression: direction of effects")
plt.tight_layout(); plt.savefig(OUT / "logreg_coefficients.png", dpi=150); plt.show()
display(pd.DataFrame({"coef": coef, "odds_ratio_per_sd": np.exp(coef)}).head(15))
""")
code("""
num_cols = [c for c in perm_df["variable"] if c in hm.AUDIO_NUMERIC][:6]
sample = X_te.sample(min(5000, len(X_te)), random_state=SEED)
fig, ax = plt.subplots(figsize=(15, 7))
PartialDependenceDisplay.from_estimator(final, sample, num_cols, ax=ax, n_cols=3, grid_resolution=30)
fig.suptitle(f"Partial dependence: predicted hit probability, {BEST}"); plt.tight_layout()
plt.savefig(OUT / "partial_dependence.png", dpi=150); plt.show()
""")

md("""
## 10. Robustness checks

**a) Artist-grouped CV.** The same artist has many songs; if their songs fall in both train and validation, the model can learn the artist's "sound" rather than general hit factors. `StratifiedGroupKFold` keeps each artist in a single fold. A big drop means the model partly memorises artists.

**b) One model per era.** Quick preview for mission 4: same pipeline fitted separately on 2000-2011 and 2012-2020.
""")
code("""
robust = {"stratified CV": cv_raw[BEST]}
if "artist" in df:
    groups = df.loc[idx_tr, "artist"].fillna("unknown").to_numpy()
    robust["artist-grouped CV"] = run_cv(BEST, X_tr, y_tr, cv=StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED),
                                         groups=groups)
if "era" in df:
    for era in sorted(df["era"].unique()):
        m = (df.loc[idx_tr, "era"] == era).to_numpy()
        robust[f"era {era}"] = run_cv(BEST, X_tr[m], y_tr[m])
robust_table = summarize(robust)
robust_table.to_csv(OUT / "robustness.csv"); display(robust_table[list(SCORING)])
""")

md("## 11. Save the model and a summary")
code("""
joblib.dump({"pipeline": final, "threshold": THRESHOLD, "features": list(X.columns), "model": BEST,
             "feature_set": FEATURE_SET}, OUT / "best_model.joblib")
t = test_table.iloc[0]
print(f'''SUMMARY (test set, {len(y_te):,} songs, {y_te.mean():.1%} hits)
- Best model: {BEST} on {FEATURE_SET} features, threshold {THRESHOLD:.2f}
- ROC-AUC {t.roc_auc:.3f} | PR-AUC {t.pr_auc:.3f} (random = {y_te.mean():.3f}) | F1 {t.f1:.3f} | precision {t.precision:.3f} | recall {t.recall:.3f}
- Top 5 % of songs by score: {lift.loc[1, 'hit_rate']:.1%} hits ({lift.loc[1, 'lift_vs_random']:.1f}x random)
- Top variables (permutation): {', '.join(perm_df['variable'].head(5))}
- Artist-grouped CV ROC-AUC: {robust_table.loc['artist-grouped CV', 'roc_auc'] if 'artist-grouped CV' in robust_table.index else float('nan'):.3f}''')
""")

md("""
## 12. How to read the results / for missions 4 and 5

**Interpretation guide** (to finalise once run on the real data):
- *ROC-AUC*: probability that a random hit gets a higher score than a random non-hit. 0.5 = chance; around 0.7-0.8 = audio carries a real but partial signal.
- *PR-AUC* should be compared with the hit rate (≈ 0.05), not with 0: a PR-AUC of 0.20 means the ranking is ~4x better than random.
- Low precision is expected: audio features alone cannot know about marketing, label, artist fame, etc. The goal is **which characteristics matter**, not a perfect predictor.
- Read importance (permutation) **together with** direction (coefficients / partial dependence): e.g. "loudness is the 1st factor, louder songs are more likely to chart".
- Caveat: hit audio features come from the TidyTuesday Billboard file, non-hit ones from the Kaggle 600k file. Both are Spotify API values, but any systematic difference between the two extractions would be learnt as a "hit signal". The `unknown` genre share is the most visible symptom (section 5).

**Reusing the pipeline (missions 4 and 5):**
```python
import hit_model as hm
df = hm.load_base("base_clean.csv")
X = hm.select_features(df, "audio")
pipe = hm.build_pipeline("xgboost", "audio", y=df.is_hit, df=X)   # same preparation
# Mission 4: fit on df[df.era == "2000-2011"] and df[df.era == "2012-2020"]
# Mission 5: replace the "model" step with a regressor, e.g.
#   pipe.set_params(model=XGBRegressor(...)) on hits only, target peak_position
```
Adding mission 6-8 variables: `hm.build_pipeline(..., extra_num=["lyrics_sentiment", "n_artists"], extra_cat=["theme"])` and `hm.select_features(df, extra_num=..., extra_cat=...)`.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "mission3_classification.ipynb")
print("written", len(C), "cells")
