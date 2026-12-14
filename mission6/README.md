# Mission 6 - Lyrics 1: cleaning and sentiment

| File | Role |
|---|---|
| `lyrics_clean.py` | Shared cleaning: `clean_lyrics(text)` and `english_subset(df)`. **Mission 7 imports it**, so that all lyrics variables are computed on the same text. |
| `mission6_lyrics_sentiment.ipynb` | The deliverable: English subset, cleaning checks, VADER sentiment (line by line), comparison with musical valence, hits vs non-hits, RoBERTa check, audio vs audio + sentiment model. |
| `build_notebook.py` | Regenerates the notebook from source (`python build_notebook.py`). |
| `roberta_colab.py` | Second sentiment score with a transformer (RoBERTa), to run on a GPU (local CUDA or Colab). Writes `outputs/lyrics_sentiment_roberta.csv`. |
| `outputs/lyrics_sentiment.csv` | One row per song of the subset: `id`, `lyrics_sentiment_vader`, `lyrics_sentiment_roberta`, `vader_pos_share`, `vader_neg_share`, `n_words`, `n_lines`. |
| `outputs/*.csv`, `outputs/*.png` | Result tables and figures (correlations, quadrants, yearly trends, hits vs non-hits, VADER vs RoBERTa, model comparison). `key_numbers.csv` feeds the report. |
| `report/` | Report section "6. Lyrics sentiment" (`mission6_report.docx` / `.pdf`), built from `outputs/` by `build_report.py`. |

## Run
1. Put `base_clean.csv` in this folder, in the repo root or in `CSV/`. It is read-only, never modified, and git-ignored.
2. `pip install pandas numpy scipy matplotlib seaborn scikit-learn vaderSentiment ftfy`
3. Optional, RoBERTa (needs `pip install transformers torch`, and a GPU):
   `python roberta_colab.py --prepare` then `python roberta_colab.py` (about 7 minutes on an RTX 4050; instructions for Colab in the script).
   Without `outputs/lyrics_sentiment_roberta.csv`, the notebook skips the RoBERTa parts.
4. Run the notebook top to bottom (about 4 minutes). It imports `../mission3/hit_model.py` (`load_base`, `era`, `build_pipeline`) without modifying it.
5. Report: `cd report && python build_report.py` (`pip install python-docx docx2pdf`; the PDF needs Microsoft Word, use `--no-pdf` otherwise).

## Reuse (Missions 7, 3-5)
```python
import sys; sys.path.append("../mission6")
from lyrics_clean import clean_lyrics, english_subset
sub = english_subset(df)          # lyrics present and language_ft == "en", adds `lyrics_clean`

# join the scores: songs outside the subset stay NaN (never fill them with 0)
df = df.merge(pd.read_csv("../mission6/outputs/lyrics_sentiment.csv"), on="id", how="left")
```

## Method
- **Subset:** lyrics present and `language_ft == "en"`: 33,710 songs, 6,874 hits (20.4%, against 4.8% in the full base). 89% of hits but only 18% of non-hits are kept, because many non-hits have no lyrics or lyrics in another language. All results hold for this subset only.
- **Cleaning:** `ftfy`, Genius tags `[...]` removed (including nested and multi-line ones), spaces and blank lines collapsed. Capitals, punctuation and line breaks are kept for VADER. No text becomes empty; median length 281 words.
- **Sentiment:** VADER `compound` for each non-empty line, then the mean over the lines. On a whole text, `compound` saturates (74% of texts beyond ±0.9 against 0% for the line mean).
- **Check:** RoBERTa (`cardiffnlp/twitter-roberta-base-sentiment-latest`), P(positive) − P(negative), averaged over chunks of at most 512 tokens made of whole lines.
- **Model:** Mission 3 random forest, same split and CV, **on the subset only** for every variant (otherwise "lyrics present" would leak the class).

## Key results
| | Value |
|---|---|
| Median sentiment, hits / non-hits | 0.054 / 0.047 (rank-biserial r = +0.03: negligible) |
| Spearman sentiment × valence | 0.049 [0.039, 0.059]: lyrics mood and music mood are almost independent |
| Spearman, hits / non-hits | 0.063 / 0.045 (difference not significant) |
| Strongest correlations of the sentiment | explicit (−0.21), speechiness (−0.16), acousticness (+0.15), energy (−0.12) |
| "Happy lyrics, happy music", hits / non-hits | 37.1% / 32.0%: Cramér's V = 0.045, a negligible effect (V = 0.078 in 2000-2011, 0.026 in 2012-2020). χ² p = 6e-15, but with 33,710 songs almost any gap is significant |
| Trend over time, hits | lyrics sentiment −0.018 per decade (95% CI −0.023 to −0.013) and valence −0.067 per decade (−0.076 to −0.059), both p < 0.001. Over 20 years: about −0.6 SD for valence, −0.3 SD for lyrics, so the music darkened clearly and the words slightly. Non-hit lyrics do not change (−0.0004 per decade, p = 0.75) |
| Hits vs non-hits over time (lead only) | Hit lyrics look happier than non-hit lyrics until 2016 and sadder since 2017. This is only a lead: `year` is the chart year for hits and the release year for non-hits |
| VADER vs RoBERTa | Spearman 0.49, same sign for 66% of songs. The main results hold with both tools |
| Model, audio vs audio + VADER (CV) | ROC-AUC 0.765 → 0.767, PR-AUC 0.443 → 0.449 (random 0.204); test gain +0.001 [−0.001, +0.004], not significant; sentiment ranks 12th of 15 inputs |

Limits: both tools were built for social-media text, not poetry or slang, and agree only moderately; VADER counts swear words as negative (hence the link with `explicit`); the subset is not representative of the base; `year` is the chart year for hits and the release year for non-hits, which weakens any hit vs non-hit comparison over time. Explicit vs non-explicit songs: with VADER, the hit / non-hit gap is larger among non-explicit songs (r = +0.11 vs +0.06); RoBERTa gives the reverse (+0.06 vs +0.20), so this split is not interpreted.
