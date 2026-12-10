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
