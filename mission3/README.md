# Mission 3 - Hit prediction (classification)

| File | Role |
|---|---|
| `hit_model.py` | Shared module: variable lists, leakage guard, preprocessing + model pipeline. **Missions 4 and 5 import it.** |
| `mission3_classification.ipynb` | The deliverable: baselines vs logistic regression / random forest / XGBoost, stratified 5-fold CV, class weights, F1 / precision / recall / ROC-AUC / PR-AUC, threshold choice, held-out test, variable importance, robustness (artist-grouped CV, per era). |
| `build_notebook.py` | Regenerates the notebook from source (`python build_notebook.py`). |

## Run
1. Put `base_clean.csv` in this folder (or in the repo root). It is read-only and never modified, and it is git-ignored.
2. `pip install pandas scikit-learn xgboost matplotlib seaborn joblib`
3. Run the notebook top to bottom. Figures and tables go to `outputs/`, and the fitted best model goes to `outputs/best_model.joblib`.

## Inputs used
Audio features (`danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration`, `key`, `mode`, `time_signature`), `explicit`, plus a variant with `genre_family`.
Excluded: anything derived from success (`peak_position`, `wks_on_chart`, `first_chart_week`, `days_to_chart`, `still_charting`; an assert enforces it), release month/weekday (not reliable yet), `year`, identifiers and text.

## Reuse (missions 4, 5, 6-8)
```python
import hit_model as hm
df = hm.load_base("base_clean.csv")
X = hm.select_features(df, "audio", extra_num=["lyrics_sentiment"])        # add mission 6-8 columns here
pipe = hm.build_pipeline("xgboost", "audio", y=df.is_hit, df=X, extra_num=["lyrics_sentiment"])
```

## Results on base_clean.csv (160,206 songs, 7,703 hits)
Stratified 5-fold CV, audio features only:

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| Baseline (prior) | 0.50 | 0.048 | 0.00 | 0.00 | 0.00 |
| Baseline (stratified random) | 0.50 | 0.048 | 0.05 | 0.05 | 0.05 |
| Logistic regression | 0.77 | 0.15 | 0.18 | 0.10 | 0.72 |
| **Random forest (kept)** | **0.80** | **0.20** | **0.26** | 0.19 | 0.42 |
| XGBoost | 0.80 | 0.20 | 0.22 | 0.13 | 0.65 |

- Held-out test (32,042 songs, threshold 0.57): ROC-AUC 0.795, PR-AUC 0.197 (random 0.048), F1 0.265, precision 0.215, recall 0.343. The top 5 % of songs by score are 24.6 % hits (5.1x random).
- Most important variables (permutation importance): explicit, acousticness, loudness, energy, instrumentalness, duration, valence. Direction (logistic regression): explicit, louder and major-mode songs are more likely to be hits; acoustic, high-energy, instrumental songs and songs in 3/4 are less likely (energy is negative once loudness is held fixed).
- Robust: artist-grouped CV gives 0.797 (the model is not memorising artists); 2000-2011 gives 0.809 and 2012-2020 gives 0.806.
- Adding `genre`: XGBoost ROC-AUC goes from 0.80 to 0.86. Part of that gain may come from data sources: `unknown` covers 10 % of non-hits vs 2 % of hits, because genres come from two different files. Treat it with caution.
