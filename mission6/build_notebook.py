"""Generates mission6_lyrics_sentiment.ipynb (run once; edit the notebook afterwards if you prefer).

    python build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace mission6_lyrics_sentiment.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Mission 6 - Lyrics 1: cleaning and sentiment

**Question:** are hit lyrics happier or sadder than non-hit lyrics, and does the mood of the words match the mood of the music (Spotify `valence`)?

What this notebook does:
1. keeps the songs that have **English lyrics** (`language_ft == "en"`) and checks the counts;
2. **cleans** the lyrics with `lyrics_clean.py` (shared with Mission 7): `[Chorus]`-type tags removed, capitals and punctuation kept;
3. computes a **lyrics sentiment score with VADER**, line by line, then averaged over the lines;
4. compares lyrics sentiment with **musical valence** (Spearman correlations, four mood quadrants, trends by year);
5. compares **hits and non-hits** (Mann-Whitney, effect size);
6. checks the results with a second, independent tool (**RoBERTa** transformer), when its scores are available;
7. tests whether lyrics sentiment **adds anything to the Mission 3 hit model** (audio vs audio + sentiment).

**Songs without English lyrics get no score**: they stay NaN in `outputs/lyrics_sentiment.csv` (they are simply absent from it), never 0. Lyrics are copyrighted: only a few lines are shown, for the cleaning check.

Input: `base_clean.csv` (read-only, never modified). Put it next to this notebook, in the repo root, or in `CSV/`.
""")

code("""
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

sys.path.append("../mission3")
import hit_model as hm  # shared module of Mission 3 (load_base, era, leakage guard)
from lyrics_clean import clean_lyrics, english_subset, lyric_lines

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")
pd.set_option("display.float_format", "{:.3f}".format)

CANDIDATES = [Path("base_clean.csv"), Path("../base_clean.csv"), Path("../CSV/base_clean.csv")]
DATA_PATH = next(p for p in CANDIDATES if p.exists())
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
SEED = hm.RANDOM_STATE
rng = np.random.default_rng(SEED)
N_BOOT = 1000

HIT_COLOR, NONHIT_COLOR = "#7B5CD0", "#1F9E89"   # same roles as in the Mission 3 figures
GROUP_COLORS = {"Hits": HIT_COLOR, "Non-hits": NONHIT_COLOR}
""")

md("## 1. Data and subset")
code("""
df = hm.load_base(DATA_PATH)
df["group"] = np.where(df[hm.TARGET] == 1, "Hits", "Non-hits")
print(f"{len(df):,} songs, {df[hm.TARGET].sum():,} hits ({df[hm.TARGET].mean():.1%})")

has_lyrics = df["lyrics"].notna()
print("\\nShare of songs with lyrics:")
display(has_lyrics.groupby(df["group"]).mean().rename("share_with_lyrics").to_frame())
print("Languages among songs with lyrics (top 6):")
display(df.loc[has_lyrics, "language_ft"].value_counts().head(6).to_frame())
""")

code("""
sub = english_subset(df)   # lyrics present and language_ft == "en", adds `lyrics_clean`
counts = sub.groupby(["era", "group"]).size().unstack()
counts.loc["Total"] = counts.sum()
counts["hit_rate"] = counts["Hits"] / (counts["Hits"] + counts["Non-hits"])
display(counts)
print(f"Subset: {len(sub):,} songs, {sub[hm.TARGET].sum():,} hits ({sub[hm.TARGET].mean():.1%}) "
      f"vs {df[hm.TARGET].mean():.1%} in the full base")
kept = sub.groupby("group").size() / df.groupby("group").size()
print(f"Share of each group kept in the subset: hits {kept['Hits']:.1%}, non-hits {kept['Non-hits']:.1%}")

# Control figures checked beforehand on base_clean.csv
assert len(sub) == 33_710 and sub[hm.TARGET].sum() == 6_874
assert counts.loc["2000-2011", "Hits"] == 3_547 and counts.loc["2000-2011", "Non-hits"] == 14_181
assert counts.loc["2012-2020", "Hits"] == 3_327 and counts.loc["2012-2020", "Non-hits"] == 12_655
assert sub["id"].is_unique and sub["valence"].notna().all()
""")

md("""
**The subset is not a random sample of the base.** 91% of hits have lyrics against 51% of non-hits, and many non-hits have lyrics in another language (Spanish, Portuguese, French...). Only 18% of non-hits remain, so the subset has about 20% hits against 4.8% in the full base. All the comparisons below are made **within** this subset; they say nothing about songs without English lyrics.
""")

md("""
## 2. Cleaning (`lyrics_clean.py`)

`clean_lyrics(text)`:
- `ftfy.fix_text` (safety net for encoding; in practice it mostly turns curly apostrophes `’` into `'`, which helps VADER recognise words like *don't*);
- removes Genius section tags `[...]`, including multi-line and nested ones (`[Verse 2: Jay-Z [Uh] & Cam'ron]`);
- collapses repeated spaces and blank lines, strips each line.

It does **not** lowercase and does **not** remove punctuation: VADER uses capitals ("LOVE" > "love"), exclamation marks and "but". Line breaks are kept: the sentiment is computed line by line.
""")

code("""
raw_words = sub["lyrics"].str.split().str.len()
sub["n_words"] = sub["lyrics_clean"].str.split().str.len()
sub["n_lines"] = sub["lyrics_clean"].map(lambda t: len(lyric_lines(t)))

checks = pd.Series({
    "texts with a [...] tag before cleaning": sub["lyrics"].str.contains(r"\\[[^\\]]*\\]", regex=True).mean(),
    "texts still containing '[' or ']' after cleaning": sub["lyrics_clean"].str.contains(r"[\\[\\]]", regex=True).sum(),
    "empty texts after cleaning": (sub["lyrics_clean"].str.len() == 0).sum(),
    "median words, raw": raw_words.median(),
    "median words, cleaned": sub["n_words"].median(),
    "min words, cleaned": sub["n_words"].min(),
    "texts with < 20 words": (sub["n_words"] < 20).sum(),
    "median non-empty lines": sub["n_lines"].median(),
    "texts with <= 3 lines (no line breaks in the source)": (sub["n_lines"] <= 3).sum(),
})
display(checks.to_frame("value"))
assert (sub["lyrics_clean"].str.len() > 0).all(), "a text became empty after cleaning"
""")

md("The few texts that still contain a bracket have an **unclosed** tag in the source (e.g. `[Bridge:` with no `]`); they are left as they are (a few dozen texts out of 33,710). Before / after, on the first lines of three songs:")

code("""
def first_lines(text, n=6):
    return "\\n".join(str(text).split("\\n")[:n])

examples = sub[sub["lyrics"].str.contains(r"\\[", regex=True)].sample(3, random_state=SEED)
for _, r in examples.iterrows():
    print(f"=== {r['song']} - {r['artist']} ({r['year']}, {r['group']}) ===")
    print("--- before ---"); print(first_lines(r["lyrics"]))
    print("--- after ----"); print(first_lines(r["lyrics_clean"]))
    print()
""")

md("""
## 3. Sentiment with VADER

VADER (Hutto & Gilbert, 2014) is a lexicon and rule-based sentiment tool built for short social-media texts. Each text gets a `compound` score between -1 (very negative) and +1 (very positive).

**Why line by line?** On a whole song, `compound` adds up the evidence of hundreds of words and almost always saturates at -1 or +1, so it no longer separates songs. We therefore score each non-empty line and take the mean:
- `lyrics_sentiment_vader`: mean `compound` of the lines (-1 to 1);
- `vader_pos_share` / `vader_neg_share`: share of lines with compound >= 0.05 / <= -0.05 (VADER's usual thresholds);
- `n_words`, `n_lines`: size of the cleaned text, for control.
""")

code("""
analyzer = SentimentIntensityAnalyzer()

@lru_cache(maxsize=None)          # choruses repeat: many lines are scored only once
def line_compound(line):
    return analyzer.polarity_scores(line)["compound"]

def vader_scores(text):
    c = np.array([line_compound(l) for l in lyric_lines(text)])
    return c.mean(), (c >= 0.05).mean(), (c <= -0.05).mean()

scores = np.array([vader_scores(t) for t in sub["lyrics_clean"]])
sub["lyrics_sentiment_vader"], sub["vader_pos_share"], sub["vader_neg_share"] = scores.T
print(f"{line_compound.cache_info().currsize:,} distinct lines scored for {sub['n_lines'].sum():,} lines")
display(sub[["lyrics_sentiment_vader", "vader_pos_share", "vader_neg_share", "n_words", "n_lines"]].describe().T)
""")

code("""
# Why not the whole text: compound saturates
sample = sub.sample(2000, random_state=SEED)
whole = sample["lyrics_clean"].map(lambda t: analyzer.polarity_scores(t)["compound"])
print(f"Whole-text compound: {(whole.abs() > 0.9).mean():.0%} of texts beyond +-0.9 (sample of 2,000)")
print(f"Line mean:           {(sample['lyrics_sentiment_vader'].abs() > 0.9).mean():.0%} of texts beyond +-0.9")
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
bins = np.linspace(-1, 1, 41)
ax = axes[0]
ax.hist(whole, bins=bins, color="#9a9a9a", edgecolor="white", linewidth=0.8)
ax.set(title="Whole text (sample of 2,000): saturates at -1 / +1", xlabel="VADER compound", ylabel="songs")
ax = axes[1]
bins = np.linspace(-0.6, 0.8, 57)
for g in ["Non-hits", "Hits"]:
    v = sub.loc[sub["group"] == g, "lyrics_sentiment_vader"]
    ax.hist(v, bins=bins, density=True, histtype="step", color=GROUP_COLORS[g], linewidth=2,
            label=f"{g} (n={len(v):,}, median {v.median():.3f})")
ax.axvline(0, color="#666666", lw=1, ls="--")
ax.set(title="Mean of the lines (score used)", xlabel="lyrics_sentiment_vader", ylabel="density")
ax.legend(frameon=False, loc="upper right", fontsize=9)
plt.tight_layout(); plt.savefig(OUT / "sentiment_distribution.png", dpi=150); plt.show()
""")

code("""
# RoBERTa scores (computed on a GPU with roberta_colab.py, see section 7), if available
ROBERTA_FILE = OUT / "lyrics_sentiment_roberta.csv"
HAS_ROBERTA = False
if ROBERTA_FILE.exists():
    rob = pd.read_csv(ROBERTA_FILE)
    missing = (~sub["id"].isin(rob["id"])).sum()
    if missing == 0:
        sub = sub.merge(rob[["id", "lyrics_sentiment_roberta"]], on="id", how="left")
        HAS_ROBERTA = True
    else:
        print(f"{ROBERTA_FILE} is incomplete ({missing:,} songs missing): RoBERTa is skipped")
print("RoBERTa scores available:", HAS_ROBERTA)

# Export: one row per song of the subset only. Other missions join on `id`; absent songs stay NaN.
cols = ["id", "lyrics_sentiment_vader"] + (["lyrics_sentiment_roberta"] if HAS_ROBERTA else []) \
     + ["vader_pos_share", "vader_neg_share", "n_words", "n_lines"]
sub[cols].to_csv(OUT / "lyrics_sentiment.csv", index=False, float_format="%.5f")

check = df[["id"]].merge(pd.read_csv(OUT / "lyrics_sentiment.csv"), on="id", how="left")
n_nan = check["lyrics_sentiment_vader"].isna().sum()
print(f"Joined on the full base: {check['lyrics_sentiment_vader'].notna().sum():,} scores, {n_nan:,} NaN (never 0)")
assert n_nan == len(df) - len(sub)
""")

md("""
## 4. Lyrics sentiment vs musical valence

Spotify `valence` (0 to 1) describes how positive the **music** sounds; `lyrics_sentiment_vader` describes the **words**. Do they go together?

We use **Spearman** correlation (rank-based: no assumption of linearity, robust to the skewed distributions), with a 95% **bootstrap** confidence interval (1,000 resamples) and the p-value.
""")

code("""
def spearman_ci(x, y, n_boot=N_BOOT, rng=rng):
    x, y = np.asarray(x), np.asarray(y)
    rho, p = stats.spearmanr(x, y)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    boot = np.array([stats.spearmanr(x[i], y[i])[0] for i in idx])
    return rho, *np.percentile(boot, [2.5, 97.5]), p, boot

rows, boots = [], {}
groups = {"All songs": sub}
groups.update({f"Era {e}": d for e, d in sub.groupby("era")})
groups.update({g: d for g, d in sub.groupby("group")})
groups.update({f"{g}, {e}": d for (g, e), d in sub.groupby(["group", "era"])})
for name, d in groups.items():
    rho, lo, hi, p, boot = spearman_ci(d["lyrics_sentiment_vader"], d["valence"])
    boots[name] = boot
    rows.append(dict(group=name, n=len(d), spearman_rho=rho, ci_low=lo, ci_high=hi, p_value=p))
corr = pd.DataFrame(rows).set_index("group")
diff = boots["Hits"] - boots["Non-hits"]
print(f"Difference hits - non-hits: {corr.loc['Hits','spearman_rho'] - corr.loc['Non-hits','spearman_rho']:+.3f} "
      f"(95% CI {np.percentile(diff, 2.5):+.3f} to {np.percentile(diff, 97.5):+.3f})")
corr.to_csv(OUT / "spearman_sentiment_valence.csv")
display(corr.style.format({"n": "{:,}", "p_value": "{:.1e}", "spearman_rho": "{:.3f}", "ci_low": "{:.3f}", "ci_high": "{:.3f}"}))
""")

code("""
# Other sentiment variables vs valence, and vs the other audio features (all songs of the subset)
audio = ["valence", "energy", "danceability", "loudness", "acousticness", "speechiness", "mode", "explicit"]
sent_vars = ["lyrics_sentiment_vader", "vader_pos_share", "vader_neg_share"]
rho_table = sub[sent_vars + audio].corr(method="spearman").loc[sent_vars, audio]
rho_table.to_csv(OUT / "spearman_sentiment_audio.csv")
display(rho_table)
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
vbins = np.linspace(0, 1, 11)
for ax, g in zip(axes, ["Non-hits", "Hits"]):
    d = sub[sub["group"] == g]
    hb = ax.hexbin(d["valence"], d["lyrics_sentiment_vader"], gridsize=40, cmap="Greys", mincnt=1,
                   extent=(0, 1, -0.6, 0.8), linewidths=0)
    # trend: mean sentiment by valence decile-width bin, with 95% CI
    b = pd.cut(d["valence"], vbins, include_lowest=True)
    m = d.groupby(b, observed=True)["lyrics_sentiment_vader"].agg(["mean", "sem", "size"])
    mids = [iv.mid for iv in m.index]
    ax.errorbar(mids, m["mean"], yerr=1.96 * m["sem"], color=GROUP_COLORS[g], lw=2, marker="o", ms=5,
                capsize=3, label="mean by valence bin (95% CI)")
    ax.grid(False)
    ax.axhline(0, color="#666666", lw=1, ls="--"); ax.axvline(0.5, color="#666666", lw=1, ls="--")
    rho = corr.loc[g, "spearman_rho"]
    ax.set(title=f"{g} (n={len(d):,}, Spearman rho = {rho:.2f})", xlabel="musical valence (Spotify)",
           ylim=(-0.6, 0.8), xlim=(0, 1))
    ax.legend(frameon=False, loc="upper left")
axes[0].set_ylabel("lyrics sentiment (VADER)")
plt.colorbar(hb, ax=axes, label="songs per cell", fraction=0.025, pad=0.02)
plt.savefig(OUT / "sentiment_vs_valence.png", dpi=150, bbox_inches="tight"); plt.show()
""")

md("""
### Four mood quadrants

Simple thresholds: lyrics sentiment < 0 or >= 0, valence < 0.5 or >= 0.5. The interesting cases are the **mismatches**: sad lyrics on happy-sounding music, and happy lyrics on sad-sounding music. Hits and non-hits are compared first with **Cramér's V** (effect size, from 0 to 1; below 0.1 the association is negligible), then with a **chi-squared test**. With about 33,000 songs, even a negligible gap gives a very small p-value, so the effect size is what should be read.
""")

code("""
QUADS = ["Sad lyrics, sad music", "Sad lyrics, happy music", "Happy lyrics, sad music", "Happy lyrics, happy music"]
lyr = np.where(sub["lyrics_sentiment_vader"] >= 0, "Happy lyrics", "Sad lyrics")
mus = np.where(sub["valence"] >= 0.5, "happy music", "sad music")
sub["quadrant"] = pd.Categorical(pd.Series(lyr, index=sub.index) + ", " + mus, categories=QUADS)

def quad_test(d):
    tab = pd.crosstab(d["group"], d["quadrant"]).reindex(columns=QUADS, fill_value=0)
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
    return tab, chi2, p, v

rows, tests = [], []
for name, d in [("All", sub)] + [(e, x) for e, x in sub.groupby("era")]:
    tab, chi2, p, v = quad_test(d)
    share = tab.div(tab.sum(axis=1), axis=0)
    for g in share.index:
        rows.append(dict(scope=name, group=g, n=tab.loc[g].sum(), **share.loc[g].to_dict()))
    tests.append(dict(scope=name, n=tab.values.sum(), cramers_v=v, chi2=chi2, p_value=p))
    print(f"{name:10s} Cramer's V = {v:.3f} | chi2 = {chi2:7.1f}, p = {p:.1e} (n = {tab.values.sum():,})")
quad = pd.DataFrame(rows).set_index(["scope", "group"])
quad.to_csv(OUT / "quadrants.csv")
pd.DataFrame(tests).to_csv(OUT / "quadrant_tests.csv", index=False)
display(quad.style.format({q: "{:.1%}" for q in QUADS} | {"n": "{:,}"}))
""")

code("""
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(QUADS)); w = 0.38
for i, g in enumerate(["Hits", "Non-hits"]):
    vals = quad.loc[("All", g), QUADS].values * 100
    bars = ax.bar(x + (i - 0.5) * w, vals, w - 0.02, color=GROUP_COLORS[g], label=g)
    ax.bar_label(bars, fmt="%.1f%%", fontsize=9, padding=2)
ax.set_xticks(x, [q.replace(", ", ",\\n") for q in QUADS])
ax.set(ylabel="share of songs (%)", title="Mood quadrants: lyrics sentiment (< 0 / >= 0) x valence (< 0.5 / >= 0.5)")
ax.legend(frameon=False)
plt.tight_layout(); plt.savefig(OUT / "quadrants.png", dpi=150); plt.show()
""")

code("""
# Evolution of the quadrant shares by year
qy = (sub.groupby(["year", "group"])["quadrant"].value_counts(normalize=True)
         .rename("share").reset_index())
qy.to_csv(OUT / "quadrants_by_year.csv", index=False)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
for ax, q in zip(axes, QUADS):
    for g in ["Hits", "Non-hits"]:
        s = qy[(qy["quadrant"] == q) & (qy["group"] == g)]
        ax.plot(s["year"], s["share"] * 100, color=GROUP_COLORS[g], lw=2, label=g)
    ax.axvline(2011.5, color="#666666", lw=1, ls=":")
    ax.set(title=q, xlabel="year", xticks=range(2000, 2021, 5))
axes[0].set_ylabel("share of songs (%)"); axes[0].legend(frameon=False)
plt.tight_layout(); plt.savefig(OUT / "quadrants_by_year.png", dpi=150); plt.show()
""")

md("""
## 5. Trends by year: are hits getting darker?

Mean lyrics sentiment and mean valence per year, for hits and non-hits (95% confidence interval of the mean). Two separate panels, because the two measures are on different scales. Note: `year` is the chart year for hits and the release year for non-hits (see Mission 3).
""")

code("""
yearly = (sub.groupby(["year", "group"])
             .agg(n=("id", "size"),
                  sentiment_mean=("lyrics_sentiment_vader", "mean"), sentiment_sem=("lyrics_sentiment_vader", "sem"),
                  valence_mean=("valence", "mean"), valence_sem=("valence", "sem"))
             .reset_index())
yearly.to_csv(OUT / "yearly_means.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, var, label in [(axes[0], "sentiment", "mean lyrics sentiment (VADER)"), (axes[1], "valence", "mean musical valence")]:
    for g in ["Hits", "Non-hits"]:
        s = yearly[yearly["group"] == g]
        ax.plot(s["year"], s[f"{var}_mean"], color=GROUP_COLORS[g], lw=2, marker="o", ms=4, label=g)
        ax.fill_between(s["year"], s[f"{var}_mean"] - 1.96 * s[f"{var}_sem"], s[f"{var}_mean"] + 1.96 * s[f"{var}_sem"],
                        color=GROUP_COLORS[g], alpha=0.15, lw=0)
    ax.axvline(2011.5, color="#666666", lw=1, ls=":")
    ax.set(xlabel="year", ylabel=label, xticks=range(2000, 2021, 4))
    ax.legend(frameon=False)
axes[0].set_title("Lyrics sentiment by year"); axes[1].set_title("Musical valence by year")
plt.tight_layout(); plt.savefig(OUT / "yearly_trends.png", dpi=150); plt.show()

# Linear trend over time: OLS slope on the songs (per decade) with its 95% CI and p-value,
# plus the Spearman correlation with the year
trend = []
for g in ["Hits", "Non-hits"]:
    d = sub[sub["group"] == g]
    for var in ["lyrics_sentiment_vader", "valence"]:
        rho, p = stats.spearmanr(d["year"], d[var])
        lr = stats.linregress(d["year"], d[var])
        half = stats.t.ppf(0.975, len(d) - 2) * lr.stderr
        trend.append(dict(group=g, variable=var, n=len(d), slope_per_decade=10 * lr.slope,
                          slope_ci_low=10 * (lr.slope - half), slope_ci_high=10 * (lr.slope + half),
                          slope_p_value=lr.pvalue, spearman_rho_with_year=rho, spearman_p_value=p))
trend = pd.DataFrame(trend)
trend.to_csv(OUT / "yearly_trend_tests.csv", index=False)
display(trend)
""")

md("""
**Hits vs non-hits over time: a lead, not an established result.** On the left panel, hit lyrics are happier than non-hit lyrics until 2016 and sadder from 2017. This comparison is fragile: `year` is the **chart year** for hits and the **release year** for non-hits, so the two curves are not on exactly the same time axis. The trend *within* hits (one definition of `year`) is more reliable than the gap *between* hits and non-hits.
""")

md("""
## 6. Hits vs non-hits

**Mann-Whitney U test** (no normality assumption) and its effect size, the **rank-biserial correlation** r = 2U / (n1 n2) - 1 (equal to Cliff's delta): the probability that a random hit has a higher score than a random non-hit, minus the reverse. |r| < 0.11 is usually read as negligible, < 0.28 small, < 0.43 medium.

**Profanity check.** VADER counts swear words as negative, and hits are much more often explicit (Mission 3). The comparison is therefore repeated **within** explicit and non-explicit songs, to see whether the gap is only an explicit-content effect.
""")

code("""
def mw(d, var):
    a = d.loc[d["group"] == "Hits", var]; b = d.loc[d["group"] == "Non-hits", var]
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return dict(n_hits=len(a), n_nonhits=len(b), median_hits=a.median(), median_nonhits=b.median(),
                mean_hits=a.mean(), mean_nonhits=b.mean(), U=u, p_value=p, rank_biserial=2 * u / (len(a) * len(b)) - 1)

rows = []
scopes = [("All", sub)] + [(f"Era {e}", d) for e, d in sub.groupby("era")] \\
       + [(("Explicit" if k else "Not explicit"), d) for k, d in sub.groupby("explicit")]
for name, d in scopes:
    for var in ["lyrics_sentiment_vader", "vader_pos_share", "vader_neg_share", "valence"]:
        rows.append(dict(scope=name, variable=var, **mw(d, var)))
hvn = pd.DataFrame(rows).set_index(["scope", "variable"])
hvn.to_csv(OUT / "hits_vs_nonhits.csv")
print("Share of explicit songs:", sub.groupby("group")["explicit"].mean().round(3).to_dict())
display(hvn.drop(columns=["U"]).style.format({"p_value": "{:.1e}", "n_hits": "{:,}", "n_nonhits": "{:,}"}, precision=3))
""")

md("""
**Explicit vs non-explicit: not interpreted.** With VADER, the gap between hits and non-hits is larger among non-explicit songs than among explicit ones. RoBERTa gives the reverse (section 7, `vader_vs_roberta_results.csv`): the split depends on the tool, so it is reported as a limit and not interpreted.
""")

md("""
## 7. Robustness check: a second sentiment tool (RoBERTa)

VADER counts words from a fixed lexicon. `cardiffnlp/twitter-roberta-base-sentiment-latest` is a transformer trained on about 124M tweets and fine-tuned for sentiment: it reads words in context (negation, irony, slang). The texts are cut into chunks of at most 512 tokens made of whole lines, and the chunk probabilities are averaged (weighted by chunk length). Score: `lyrics_sentiment_roberta` = P(positive) - P(negative), from -1 to 1.

It runs on a GPU with `roberta_colab.py` (see the README). If both tools agree, the VADER results above do not depend on the choice of tool.
""")

code("""
if not HAS_ROBERTA:
    print("outputs/lyrics_sentiment_roberta.csv not found: run roberta_colab.py on a GPU, then re-run this notebook.")
else:
    rho, lo, hi, p, _ = spearman_ci(sub["lyrics_sentiment_vader"], sub["lyrics_sentiment_roberta"])
    same_sign = (np.sign(sub["lyrics_sentiment_vader"]) == np.sign(sub["lyrics_sentiment_roberta"])).mean()
    print(f"Spearman VADER x RoBERTa: {rho:.3f} [{lo:.3f}, {hi:.3f}], same sign for {same_sign:.1%} of songs")
    ROB = dict(rho=rho, ci_low=lo, ci_high=hi, same_sign=same_sign)
    display(sub[["lyrics_sentiment_vader", "lyrics_sentiment_roberta"]].describe().T)

    fig, ax = plt.subplots(figsize=(6.2, 5))
    hb = ax.hexbin(sub["lyrics_sentiment_vader"], sub["lyrics_sentiment_roberta"], gridsize=45, cmap="Greys",
                   mincnt=1, linewidths=0, extent=(-0.6, 0.8, -1, 1))
    ax.grid(False)
    ax.axhline(0, color="#666666", lw=1, ls="--"); ax.axvline(0, color="#666666", lw=1, ls="--")
    ax.set(xlabel="lyrics_sentiment_vader", ylabel="lyrics_sentiment_roberta",
           title=f"VADER vs RoBERTa (n={len(sub):,}, Spearman rho = {rho:.2f})", xlim=(-0.6, 0.8), ylim=(-1, 1))
    plt.colorbar(hb, ax=ax, label="songs per cell")
    plt.tight_layout(); plt.savefig(OUT / "vader_vs_roberta.png", dpi=150); plt.show()
""")

code("""
# The main results, with each tool
if HAS_ROBERTA:
    rows = []
    for var in ["lyrics_sentiment_vader", "lyrics_sentiment_roberta"]:
        r = {"tool": var.split("_")[-1].upper()}
        for name in ["All songs", "Hits", "Non-hits"]:
            r[f"rho_valence_{name}"] = stats.spearmanr(groups[name][var], groups[name]["valence"])[0]
        for name, d in [("all", sub)] + [(("explicit" if k else "not_explicit"), x) for k, x in sub.groupby("explicit")]:
            r[f"rank_biserial_{name}"] = mw(d, var)["rank_biserial"]
        r["rho_year_hits"] = stats.spearmanr(groups["Hits"]["year"], groups["Hits"][var])[0]
        happy = (sub[var] >= 0) & (sub["valence"] >= 0.5)
        r["happy_happy_hits"] = happy[sub["group"] == "Hits"].mean()
        r["happy_happy_nonhits"] = happy[sub["group"] == "Non-hits"].mean()
        rows.append(r)
    robust = pd.DataFrame(rows).set_index("tool").T
    robust.to_csv(OUT / "vader_vs_roberta_results.csv")
    display(robust)
""")

md("""
## 8. Does lyrics sentiment add anything to the Mission 3 model?

Same pipeline as Mission 3 (`hit_model.build_pipeline`, random forest, class weights), same validation scheme (20% stratified test set, `StratifiedKFold(5, shuffle=True, random_state=42)`), same metrics (ROC-AUC, PR-AUC). The sentiment columns are added by name with `extra_num=[...]`; `mission3/hit_model.py` is not modified.

**Only the songs of the subset are used**, for every variant, including the audio-only one. Otherwise the model would compare songs with and without lyrics and learn that "lyrics present" means "hit" (91% of hits have lyrics against 51% of non-hits). The audio-only score here is therefore not the Mission 3 score: the subset has 20% hits, so the random level of PR-AUC is 0.20, not 0.048.
""")

code("""
y_sub = sub[hm.TARGET].astype(int)
VARIANTS = {"audio": [],
            "audio + VADER sentiment": ["lyrics_sentiment_vader"],
            "audio + VADER sentiment + pos/neg shares": ["lyrics_sentiment_vader", "vader_pos_share", "vader_neg_share"]}
if HAS_ROBERTA:
    VARIANTS["audio + RoBERTa sentiment"] = ["lyrics_sentiment_roberta"]

X_all = hm.select_features(sub, "audio", extra_num=sorted({c for v in VARIANTS.values() for c in v}))
assert not set(X_all.columns) & set(hm.LEAKAGE + hm.EXCLUDED), "leakage!"
X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_sub, test_size=0.2, stratify=y_sub, random_state=SEED)
print(f"train: {len(X_tr):,} ({y_tr.mean():.1%} hits) | test: {len(X_te):,} ({y_te.mean():.1%} hits)")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision"}

def cols_for(extra):
    num, cat, binary = hm.feature_lists("audio", X_all, extra_num=extra)
    return num + cat + binary

def pipe_for(extra, y):
    return hm.build_pipeline("random_forest", "audio", y=y, df=X_all, extra_num=extra)

cv_res, test_res, fitted = {}, [], {}
for name, extra in VARIANTS.items():
    c = cols_for(extra)
    r = cross_validate(pipe_for(extra, y_tr), X_tr[c], y_tr, cv=cv, scoring=SCORING, n_jobs=1)
    cv_res[name] = {m: r[f"test_{m}"] for m in SCORING}
    pipe = pipe_for(extra, y_tr).fit(X_tr[c], y_tr); fitted[name] = pipe
    proba = pipe.predict_proba(X_te[c])[:, 1]
    test_res.append(dict(variant=name, test_roc_auc=roc_auc_score(y_te, proba), test_pr_auc=average_precision_score(y_te, proba)))
    print(f"{name:42s} CV ROC-AUC {r['test_roc_auc'].mean():.3f} ± {r['test_roc_auc'].std():.3f} | "
          f"PR-AUC {r['test_pr_auc'].mean():.3f} ± {r['test_pr_auc'].std():.3f}")

base = cv_res["audio"]
model_table = pd.DataFrame([
    dict(variant=n, cv_roc_auc=v["roc_auc"].mean(), cv_roc_auc_sd=v["roc_auc"].std(),
         cv_pr_auc=v["pr_auc"].mean(), cv_pr_auc_sd=v["pr_auc"].std(),
         gain_roc_auc=(v["roc_auc"] - base["roc_auc"]).mean(), gain_roc_auc_sd=(v["roc_auc"] - base["roc_auc"]).std(),
         gain_pr_auc=(v["pr_auc"] - base["pr_auc"]).mean(), gain_pr_auc_sd=(v["pr_auc"] - base["pr_auc"]).std())
    for n, v in cv_res.items()]).merge(pd.DataFrame(test_res), on="variant").set_index("variant")
model_table.to_csv(OUT / "model_audio_vs_sentiment.csv")
print(f"\\nRandom level: ROC-AUC 0.5, PR-AUC {y_tr.mean():.3f}. Gains are paired by fold (same folds for every variant).")
display(model_table)
""")

code("""
# Paired bootstrap on the test set: gain of audio + VADER over audio alone
p_a = fitted["audio"].predict_proba(X_te[cols_for([])])[:, 1]
c_s = cols_for(["lyrics_sentiment_vader"])
p_s = fitted["audio + VADER sentiment"].predict_proba(X_te[c_s])[:, 1]
yt = y_te.to_numpy(); gains = []
for _ in range(N_BOOT):
    i = rng.integers(0, len(yt), len(yt))
    gains.append((roc_auc_score(yt[i], p_s[i]) - roc_auc_score(yt[i], p_a[i]),
                  average_precision_score(yt[i], p_s[i]) - average_precision_score(yt[i], p_a[i])))
gains = np.array(gains)
for k, m in enumerate(["ROC-AUC", "PR-AUC"]):
    print(f"Test gain in {m}: {gains[:, k].mean():+.4f} (95% CI {np.percentile(gains[:, k], 2.5):+.4f} to {np.percentile(gains[:, k], 97.5):+.4f})")

# Where does the sentiment rank among the inputs? (permutation importance, drop in PR-AUC, test set)
pi = permutation_importance(fitted["audio + VADER sentiment"], X_te[c_s], y_te, scoring="average_precision",
                            n_repeats=5, random_state=SEED, n_jobs=1)
imp = pd.DataFrame({"importance": pi.importances_mean, "sd": pi.importances_std}, index=c_s).sort_values("importance", ascending=False)
imp.to_csv(OUT / "permutation_importance_with_sentiment.csv")
print(f"\\nlyrics_sentiment_vader ranks {imp.index.get_loc('lyrics_sentiment_vader') + 1} of {len(imp)} inputs")
display(imp.head(8))
""")

code("""
# Gain over audio alone, fold by fold (paired: same folds for every variant)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
names = [n for n in cv_res if n != "audio"]
short = [n.replace("audio + ", "+ ").replace(" sentiment", "").replace(" + pos/neg shares", "\\n+ pos/neg shares") for n in names]
for ax, m, title in [(axes[0], "roc_auc", "ROC-AUC"), (axes[1], "pr_auc", "PR-AUC")]:
    for k, n in enumerate(names):
        g = cv_res[n][m] - cv_res["audio"][m]
        ax.scatter(np.full(len(g), k) + np.linspace(-0.12, 0.12, len(g)), g, s=36, color=HIT_COLOR, alpha=0.6,
                   edgecolor="white", linewidth=1, label="one fold" if k == 0 else None)
        ax.errorbar(k + 0.28, g.mean(), yerr=g.std(), fmt="o", ms=8, color="#222222", capsize=4,
                    label="mean ± sd" if k == 0 else None)
        ax.annotate(f"{g.mean():+.3f}", (k + 0.36, g.mean()), va="center", fontsize=9, color="#444444")
    ax.axhline(0, color="#666666", lw=1, ls="--")
    ax.set_xticks(range(len(names)), short, fontsize=9); ax.set_xlim(-0.5, len(names) - 0.2)
    ax.set(title=f"Gain in {title} over audio alone (5-fold CV)", ylabel=f"{title} gain")
axes[0].legend(frameon=False, loc="upper left")
plt.tight_layout(); plt.savefig(OUT / "model_audio_vs_sentiment.png", dpi=150); plt.show()
""")

md("""
## 9. Key figures

The numbers below feed the README and the report (section 6).
""")

code("""
g = sub.groupby("group")["lyrics_sentiment_vader"]
key = {
    "songs in the subset": f"{len(sub):,} ({sub[hm.TARGET].sum():,} hits, {sub[hm.TARGET].mean():.1%})",
    "median sentiment hits / non-hits": f"{g.median()['Hits']:.3f} / {g.median()['Non-hits']:.3f}",
    "rank-biserial hits vs non-hits (all)": f"{hvn.loc[('All', 'lyrics_sentiment_vader'), 'rank_biserial']:+.3f}",
    "Spearman sentiment x valence (all)":
        f"{corr.loc['All songs', 'spearman_rho']:.3f} [{corr.loc['All songs', 'ci_low']:.3f}, {corr.loc['All songs', 'ci_high']:.3f}]",
    "Spearman hits / non-hits":
        f"{corr.loc['Hits', 'spearman_rho']:.3f} / {corr.loc['Non-hits', 'spearman_rho']:.3f}",
    "share 'sad lyrics, happy music' hits / non-hits":
        f"{quad.loc[('All', 'Hits'), 'Sad lyrics, happy music']:.1%} / {quad.loc[('All', 'Non-hits'), 'Sad lyrics, happy music']:.1%}",
    "model CV ROC-AUC audio / audio + VADER":
        f"{model_table.loc['audio', 'cv_roc_auc']:.3f} / {model_table.loc['audio + VADER sentiment', 'cv_roc_auc']:.3f}",
    "model CV PR-AUC audio / audio + VADER":
        f"{model_table.loc['audio', 'cv_pr_auc']:.3f} / {model_table.loc['audio + VADER sentiment', 'cv_pr_auc']:.3f}",
}
if HAS_ROBERTA:
    key["Spearman VADER x RoBERTa"] = f"{ROB['rho']:.3f} [{ROB['ci_low']:.3f}, {ROB['ci_high']:.3f}], same sign {ROB['same_sign']:.1%}"
display(pd.Series(key).to_frame("value"))

# Numbers that are not in the other tables (read by report/build_report.py)
extra = {"whole_text_saturated": (whole.abs() > 0.9).mean(),
         "line_mean_saturated": (sample["lyrics_sentiment_vader"].abs() > 0.9).mean(),
         "rho_diff_hits_nonhits": corr.loc["Hits", "spearman_rho"] - corr.loc["Non-hits", "spearman_rho"],
         "rho_diff_ci_low": np.percentile(diff, 2.5), "rho_diff_ci_high": np.percentile(diff, 97.5),
         "test_gain_roc": gains[:, 0].mean(), "test_gain_roc_ci_low": np.percentile(gains[:, 0], 2.5),
         "test_gain_roc_ci_high": np.percentile(gains[:, 0], 97.5),
         "test_gain_pr": gains[:, 1].mean(), "test_gain_pr_ci_low": np.percentile(gains[:, 1], 2.5),
         "test_gain_pr_ci_high": np.percentile(gains[:, 1], 97.5),
         "vader_importance_rank": imp.index.get_loc("lyrics_sentiment_vader") + 1, "n_inputs": len(imp),
         "share_explicit_hits": sub.loc[sub["group"] == "Hits", "explicit"].mean(),
         "share_explicit_nonhits": sub.loc[sub["group"] == "Non-hits", "explicit"].mean(),
         "median_words": sub["n_words"].median(), "residual_brackets": int(sub["lyrics_clean"].str.contains(r"[\\[\\]]", regex=True).sum())}
if HAS_ROBERTA:
    extra |= {f"roberta_{k}": v for k, v in ROB.items()}
pd.Series(extra).to_csv(OUT / "key_numbers.csv", header=["value"])
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "mission6_lyrics_sentiment.ipynb")
print("written mission6_lyrics_sentiment.ipynb")
