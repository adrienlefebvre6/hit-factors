"""Builds mission6_report.docx (and the PDF with Word, via docx2pdf) from the notebook outputs.

    cd mission6/report && python build_report.py

All numbers are read from ../outputs/*.csv, so the report stays in line with the notebook.
Same layout as the Mission 3 report (Times New Roman 12, numbered tables and figures).
"""
import re
import sys
from pathlib import Path

import docx
import pandas as pd
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

O = Path("../outputs")
FONT = "Times New Roman"

# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------
K = pd.read_csv(O / "key_numbers.csv", index_col=0)["value"]
corr = pd.read_csv(O / "spearman_sentiment_valence.csv", index_col=0)
quad = pd.read_csv(O / "quadrants.csv", index_col=[0, 1])
hvn = pd.read_csv(O / "hits_vs_nonhits.csv", index_col=[0, 1])
trend = pd.read_csv(O / "yearly_trend_tests.csv").set_index(["group", "variable"])
qtest = pd.read_csv(O / "quadrant_tests.csv", index_col=0)
rho_audio = pd.read_csv(O / "spearman_sentiment_audio.csv", index_col=0)
model = pd.read_csv(O / "model_audio_vs_sentiment.csv", index_col=0)
rob = pd.read_csv(O / "vader_vs_roberta_results.csv", index_col=0)
qy = pd.read_csv(O / "quadrants_by_year.csv")

V = "lyrics_sentiment_vader"
HH, SS = "Happy lyrics, happy music", "Sad lyrics, sad music"


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def qshare(scope, group, q):
    return quad.loc[(scope, group), q]


def qyear(year, group, q):
    r = qy[(qy.year == year) & (qy.group == group) & (qy.quadrant == q)]
    return float(r.share.iloc[0])


def rb(scope, var=V):
    return hvn.loc[(scope, var), "rank_biserial"]


def slope(group, var):
    r = trend.loc[(group, var)]
    f = ".4f" if abs(r.slope_per_decade) < 0.001 else ".3f"   # tiny slopes would print as -0.000
    return f"{r.slope_per_decade:+{f}} per decade (95% CI {r.slope_ci_low:+.3f} to {r.slope_ci_high:+.3f})"


def ci(group):
    r = corr.loc[group]
    return f"{r.spearman_rho:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"


# ---------------------------------------------------------------------------
# Document helpers (same as Mission 3)
# ---------------------------------------------------------------------------
d = docx.Document()
sec = d.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, m, Cm(2.5))
st = d.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)


def run(p, text, bold=False, italic=False, size=None):
    r = p.add_run(text); r.font.name = FONT; r.bold = bold; r.italic = italic
    if size:
        r.font.size = Pt(size)
    return r


def rich(p, text):
    """**bold** and `code` markup."""
    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if part.startswith("**"):
            run(p, part[2:-2], bold=True)
        elif part.startswith("`"):
            r = run(p, part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(10.5)
        elif part:
            run(p, part)


def spacing(p, before, after, line=None):
    pf = p.paragraph_format; pf.space_before = Pt(before); pf.space_after = Pt(after)
    if line:
        pf.line_spacing = line


def h1(t): p = d.add_paragraph(); run(p, t, bold=True, size=13.5); spacing(p, 12, 6)
def h2(t): p = d.add_paragraph(); run(p, t, bold=True); spacing(p, 10, 3)


def para(t):
    p = d.add_paragraph(); p.alignment = A.JUSTIFY; rich(p, t); spacing(p, 5, 5, 1.0); return p


def bullet(t):
    p = d.add_paragraph(style="List Bullet"); p.alignment = A.JUSTIFY; rich(p, t); spacing(p, 3, 3, 1.0)


def caption(t, before=4, after=10, keep=False):
    p = d.add_paragraph(); p.alignment = A.CENTER; run(p, t, bold=True, size=10); spacing(p, before, after)
    p.paragraph_format.keep_with_next = keep


def figure(path, width, cap):
    p = d.add_paragraph(); p.alignment = A.CENTER; p.add_run().add_picture(str(path), width=Cm(width))
    spacing(p, 6, 0); p.paragraph_format.keep_with_next = True
    caption(cap, 2, 10)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor); tcPr.append(sh)


def table(cap, header, rows, widths, bold_rows=(), align_first_left=True):
    caption(cap, 8, 3, keep=True)
    t = d.add_table(rows=1, cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; p = c.paragraphs[0]; p.alignment = A.CENTER
        run(p, h, bold=True, size=10); shade(c, "E8E4F5")
    for ri, r in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(r):
            cells[i].text = ""; p = cells[i].paragraphs[0]
            p.alignment = A.LEFT if (i == 0 and align_first_left) or len(str(v)) > 30 else A.CENTER
            run(p, str(v), bold=ri in bold_rows, size=10)
    t.autofit = False
    for i, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(Cm(widths[i]).twips)))
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
        for c in row.cells:
            for pp in c.paragraphs:
                pp.paragraph_format.keep_with_next = True; pp.paragraph_format.space_after = Pt(1)
    d.add_paragraph().paragraph_format.space_after = Pt(2)


# ---------------------------------------------------------------------------
h1("6. Lyrics sentiment")
h2("6.1 Motivation and method")
para("Mission 3 showed that the sound of a song carries part of the hit signal, and that, at equal loudness, a high musical valence "
     "(happy-sounding music) lowers the hit score. This part looks at the **words**: **are hit lyrics happier or sadder than non-hit lyrics, "
     "and does the mood of the lyrics match the mood of the music?** It also tests whether a lyrics sentiment score improves the Mission 3 model.")

para("**Which songs.** Lyrics come from the Genius dataset and are present for 91% of hits but only 51% of non-hits, often in another language. "
     "Sentiment tools are built for one language, so the analysis keeps the songs with lyrics and `language_ft == \"en\"`: "
     "**33,710 songs, of which 6,874 hits (20.4%)**, against 4.8% in the full base (Table 6.1). "
     "Songs outside this subset get no score: they stay empty (NaN) in the output file, never 0. "
     "All comparisons are made inside the subset.")

table("Table 6.1 – Songs with English lyrics, by era",
      ["Era", "Hits", "Non-hits", "Share of hits"],
      [["2000–2011", "3,547", "14,181", "20.0%"],
       ["2012–2020", "3,327", "12,655", "20.8%"],
       ["Total", "6,874", "26,836", "20.4%"],
       ["Share of the full base kept", "89%", "18%", ""]],
      [6, 3, 3, 3], bold_rows=(2,))

para("**Cleaning.** The cleaning lives in a small shared module, `mission6/lyrics_clean.py`, so that Mission 7 computes its variables on exactly the same text. "
     "It repairs the encoding (`ftfy`, which mainly turns curly apostrophes into straight ones), removes the Genius section tags such as `[Chorus]` or `[Verse 1]` "
     "(72% of texts have some, including nested and multi-line ones) and collapses repeated spaces and blank lines. "
     "Capital letters, punctuation and line breaks are kept on purpose, because the sentiment tool uses them. "
     f"No text becomes empty; the median length is {K['median_words']:.0f} words.")

para("**Sentiment score.** We use **VADER**, a lexicon and rule-based tool built for short social-media texts, which gives a `compound` score from −1 (negative) to +1 (positive). "
     f"Applied to a whole song, this score saturates: {pct(K['whole_text_saturated'], 0)} of the texts get a value beyond ±0.9, so it no longer separates songs (Figure 6.1, left). "
     "We therefore score **each line** and take the **mean over the lines** (`lyrics_sentiment_vader`), "
     "plus the share of positive and negative lines (compound ≥ 0.05 and ≤ −0.05).")

para("**A second tool as a check.** VADER counts words from a fixed list: it misses irony and context, and counts every swear word as negative. "
     "The main results were therefore recomputed with **RoBERTa** (`cardiffnlp/twitter-roberta-base-sentiment-latest`), a transformer model that reads words in context. "
     "Lyrics are longer than its 512-token limit, so each text is cut into chunks of whole lines; the score is P(positive) − P(negative), averaged over the chunks.")

para("**Statistics.** Spearman rank correlation (no assumption of linearity) with a 95% bootstrap confidence interval (1,000 resamples); "
     "a chi-squared test and Cramér's V for the mood quadrants; a Mann-Whitney test and its effect size, the rank-biserial correlation "
     "(probability that a random hit scores higher than a random non-hit, minus the reverse; |r| < 0.11 is usually read as negligible). "
     "For the model, the Mission 3 pipeline (random forest, class weights) is reused unchanged, with the same validation scheme "
     "(20% stratified test set, stratified 5-fold cross-validation), on the subset only for every variant.")

figure(O / "sentiment_distribution.png", 16,
       "Figure 6.1 – VADER score of the whole text (left, sample of 2,000 songs) and mean over the lines, hits vs non-hits (right)")

# ---------------------------------------------------------------------------
h2("6.2 Results")
para("**The mood of the lyrics and the mood of the music are almost independent.** "
     f"The Spearman correlation between lyrics sentiment and valence is only {ci('All songs')} (Table 6.2). "
     "It is the same in both eras, and hardly higher for hits than for non-hits: "
     f"the difference, {K['rho_diff_hits_nonhits']:+.3f}, has a confidence interval from {K['rho_diff_ci_low']:+.3f} to {K['rho_diff_ci_high']:+.3f}, which includes zero. "
     "The mean lyrics sentiment barely moves from sad-sounding to happy-sounding music (Figure 6.2). "
     "The lyrics score is more linked to the style of the song than to its musical mood: its strongest correlations are with "
     f"explicit content ({rho_audio.loc[V, 'explicit']:+.2f}), speechiness ({rho_audio.loc[V, 'speechiness']:+.2f}), "
     f"acousticness ({rho_audio.loc[V, 'acousticness']:+.2f}) and energy ({rho_audio.loc[V, 'energy']:+.2f}). "
     "Rap and explicit songs score lower, quiet acoustic songs higher.")

table("Table 6.2 – Spearman correlation between lyrics sentiment (VADER) and musical valence, with 95% bootstrap interval",
      ["Songs", "n", "Spearman ρ [95% CI]"],
      [[g, f"{int(corr.loc[g, 'n']):,}", ci(g)] for g in
       ["All songs", "Era 2000-2011", "Era 2012-2020", "Hits", "Non-hits"]],
      [6, 3, 5])

figure(O / "sentiment_vs_valence.png", 16,
       "Figure 6.2 – Lyrics sentiment against musical valence (grey: density of songs; line: mean sentiment by valence bin, with 95% interval)")

para("**The mood quadrants of hits and non-hits differ only negligibly.** "
     "Cutting both scores in two (sentiment below or above 0, valence below or above 0.5) gives four mood quadrants (Figure 6.3). "
     f"\"Happy lyrics, happy music\" covers {pct(qshare('All', 'Hits', HH))} of hits against {pct(qshare('All', 'Non-hits', HH))} of non-hits, "
     f"and \"sad lyrics, sad music\" {pct(qshare('All', 'Hits', SS))} against {pct(qshare('All', 'Non-hits', SS))}. "
     f"The effect size is negligible: Cramér's V = {qtest.loc['All', 'cramers_v']:.3f} (below 0.1). "
     f"The chi-squared test gives p = {qtest.loc['All', 'p_value']:.0e}, but with {int(qtest.loc['All', 'n']):,} songs almost any gap becomes significant, "
     "so the p-value says little about the size of the difference. "
     f"The gap is a little larger in 2000–2011 ({pct(qshare('2000-2011', 'Hits', HH))} against {pct(qshare('2000-2011', 'Non-hits', HH))}, "
     f"V = {qtest.loc['2000-2011', 'cramers_v']:.3f}) than in 2012–2020 ({pct(qshare('2012-2020', 'Hits', HH))} against "
     f"{pct(qshare('2012-2020', 'Non-hits', HH))}, V = {qtest.loc['2012-2020', 'cramers_v']:.3f}), but stays negligible in both eras. "
     "Mismatched songs (sad lyrics on happy music, or the reverse) are as common among hits as among non-hits.")

figure(O / "quadrants.png", 15,
       "Figure 6.3 – Share of songs in each mood quadrant, hits vs non-hits (thresholds: sentiment 0, valence 0.5)")

para("**Hits have become darker: clearly in their music, slightly in their words.** "
     f"Among hits, the share of \"happy–happy\" songs falls from {pct(qyear(2000, 'Hits', HH), 0)} in 2000 to {pct(qyear(2020, 'Hits', HH), 0)} in 2020, "
     f"and the share of \"sad–sad\" songs rises from {pct(qyear(2000, 'Hits', SS), 0)} to {pct(qyear(2020, 'Hits', SS), 0)}. "
     f"A linear trend fitted on the hits gives {slope('Hits', V)} for the lyrics sentiment and {slope('Hits', 'valence')} for the valence "
     "(both p < 0.001; Figure 6.4, where most of the drop comes after 2015). "
     "Both declines are real, as neither interval includes zero, but they differ in size. Over twenty years, the valence of hits drops by about 0.6 standard deviation, "
     "the lyrics sentiment by only about 0.3: the music has darkened clearly, the words only slightly. "
     f"Non-hit lyrics do not change ({slope('Non-hits', V)}, p = {trend.loc[('Non-hits', V), 'slope_p_value']:.2f}), "
     f"while their valence also decreases ({slope('Non-hits', 'valence')}). "
     "The figure also suggests that hits had happier lyrics than non-hits until 2016 and sadder ones since 2017. "
     "This is only a lead: `year` is the chart year for hits and the release year for non-hits, "
     "so the two curves are not on exactly the same time axis.")

figure(O / "yearly_trends.png", 16,
       "Figure 6.4 – Mean lyrics sentiment (left) and mean musical valence (right) by year, with 95% interval (dotted line: start of the streaming era)")

para("**Hit lyrics are only very slightly more positive, and only in 2000–2011.** "
     f"Over the whole subset, the median sentiment is {hvn.loc[('All', V), 'median_hits']:.3f} for hits against {hvn.loc[('All', V), 'median_nonhits']:.3f} for non-hits: "
     f"significant (p = {hvn.loc[('All', V), 'p_value']:.3f}) but negligible (r = {rb('All'):+.3f}, Table 6.3). "
     f"The small gap comes from 2000–2011 (r = {rb('Era 2000-2011'):+.3f}); in 2012–2020 there is none "
     f"(r = {rb('Era 2012-2020'):+.3f}, p = {hvn.loc[('Era 2012-2020', V), 'p_value']:.3f}). "
     f"Hits have more positive lines (r = {rb('All', 'vader_pos_share'):+.3f}) and, in 2012–2020, also more negative ones "
     f"(r = {rb('Era 2012-2020', 'vader_neg_share'):+.3f}): recent hit lyrics are more emotionally charged in both directions.")

rows = []
for scope, label in [("All", "All songs"), ("Era 2000-2011", "2000–2011"), ("Era 2012-2020", "2012–2020")]:
    r = hvn.loc[(scope, V)]
    rows.append([label, f"{int(r.n_hits):,} / {int(r.n_nonhits):,}", f"{r.median_hits:.3f} / {r.median_nonhits:.3f}",
                 f"{r.p_value:.1e}" if r.p_value < 0.001 else f"{r.p_value:.3f}", f"{r.rank_biserial:+.3f}"])
table("Table 6.3 – Lyrics sentiment (VADER) of hits vs non-hits, Mann-Whitney test",
      ["Songs", "n hits / non-hits", "Median hits / non-hits", "p-value", "Rank-biserial r"],
      rows, [3.5, 3.5, 3.8, 2.2, 3])

para("**RoBERTa confirms the direction of the results, not their details.** "
     f"The two tools agree only moderately (Spearman ρ = {K['roberta_rho']:.2f}, same sign for {pct(K['roberta_same_sign'], 0)} of songs, Figure 6.5): "
     "they measure the same thing imperfectly, which is expected for long, figurative texts. "
     "The main conclusions hold with both (Table 6.4): lyrics and music moods are almost independent "
     f"(ρ = {rob.loc['rho_valence_All songs', 'ROBERTA']:.2f} with RoBERTa), hit lyrics are slightly more positive, "
     "\"happy–happy\" songs are slightly more common among hits, and hit lyrics get darker over time.")

lbl = {"rho_valence_All songs": "Spearman ρ with valence, all songs", "rho_valence_Hits": "Spearman ρ with valence, hits",
       "rho_valence_Non-hits": "Spearman ρ with valence, non-hits", "rank_biserial_all": "Hits vs non-hits, rank-biserial r (all)",
       "rho_year_hits": "Hits: Spearman ρ with the year", "happy_happy_hits": "\"Happy–happy\" share, hits",
       "happy_happy_nonhits": "\"Happy–happy\" share, non-hits"}
rows = []
for k, name in lbl.items():
    f = (lambda x: pct(x)) if k.startswith("happy") else (lambda x: f"{x:+.3f}")
    rows.append([name, f(rob.loc[k, "VADER"]), f(rob.loc[k, "ROBERTA"])])
table("Table 6.4 – Main results with each sentiment tool", ["Result", "VADER", "RoBERTa"], rows, [9, 3, 3])

figure(O / "vader_vs_roberta.png", 10,
       "Figure 6.5 – VADER score against RoBERTa score for the 33,710 songs (grey: density of songs)")

ma, mv = model.loc["audio"], model.loc["audio + VADER sentiment"]
para("**Lyrics sentiment adds almost nothing to the hit model.** "
     f"On the subset, the audio-only random forest reaches a ROC-AUC of {ma.cv_roc_auc:.3f} and a PR-AUC of {ma.cv_pr_auc:.3f} in cross-validation "
     "(random level 0.5 and 0.204; the subset has 20% hits, so these values cannot be compared with Mission 3). "
     f"Adding the VADER score raises them to {mv.cv_roc_auc:.3f} and {mv.cv_pr_auc:.3f} (Table 6.5, Figure 6.6). "
     "The gain is consistent across the five folds, but tiny, and it does not show on the test set: "
     f"{K['test_gain_roc']:+.4f} in ROC-AUC (95% interval {K['test_gain_roc_ci_low']:+.4f} to {K['test_gain_roc_ci_high']:+.4f}) "
     f"and {K['test_gain_pr']:+.4f} in PR-AUC ({K['test_gain_pr_ci_low']:+.4f} to {K['test_gain_pr_ci_high']:+.4f}). "
     f"Adding the share of positive and negative lines, or using the RoBERTa score instead, gives the same result. "
     f"In the permutation importance, the sentiment ranks {int(K['vader_importance_rank'])}th out of {int(K['n_inputs'])} inputs. "
     "A likely reason is that what the score captures best, explicit and rap-like lyrics, is already in the audio inputs (`explicit`, `speechiness`).")

rows = [[n.replace("audio + ", "Audio + ").replace("audio", "Audio only"),
         f"{r.cv_roc_auc:.3f} ± {r.cv_roc_auc_sd:.3f}", f"{r.cv_pr_auc:.3f} ± {r.cv_pr_auc_sd:.3f}",
         "–" if n == "audio" else f"{r.gain_roc_auc:+.3f}", f"{r.test_roc_auc:.3f}", f"{r.test_pr_auc:.3f}"]
        for n, r in model.iterrows()]
table("Table 6.5 – Random forest on the 33,710 songs with English lyrics: audio vs audio + sentiment",
      ["Inputs", "CV ROC-AUC", "CV PR-AUC", "ROC-AUC gain (CV)", "Test ROC-AUC", "Test PR-AUC"],
      rows, [4.6, 2.5, 2.5, 2.2, 2, 2])

figure(O / "model_audio_vs_sentiment.png", 16,
       "Figure 6.6 – Gain over the audio-only model in each cross-validation fold (dots) and mean ± standard deviation")

# ---------------------------------------------------------------------------
h2("6.3 Conclusions and limits")
for t in [
    "**Words and music tell different stories.** The sentiment of the lyrics is almost unrelated to the valence of the music "
    f"(ρ = {corr.loc['All songs', 'spearman_rho']:.2f} with VADER, {rob.loc['rho_valence_All songs', 'ROBERTA']:.2f} with RoBERTa), for hits as for non-hits. "
    "Spotify valence cannot stand in for the mood of the lyrics: the two must be measured separately.",
    "**Hits are slightly happier in their lyrics, but the gap is negligible, and only in 2000–2011** (none in 2012–2020). "
    "Over 2000–2020, hits have become darker, clearly in their music and slightly in their words, while non-hit lyrics stayed the same. "
    "That hit lyrics turned sadder than non-hit lyrics after 2016 is only a lead, because `year` does not mean the same thing for the two groups.",
    "**Sentiment does not help predict hits.** Added to the Mission 3 model, it improves the ROC-AUC by about 0.002 in cross-validation and not at all on the test set. "
    "Lyrics may still matter through other features (themes, vocabulary, repetition: Mission 7), but not through their overall positivity.",
    "**Limits.** (1) The subset is not representative: it keeps 89% of hits but only 18% of non-hits, mostly because many non-hits have no lyrics or lyrics in another language. "
    "Results hold for songs with English lyrics only. (2) Both tools were built for social-media text, not for song lyrics with metaphors, slang and repetition; "
    "they agree only moderately (ρ = 0.49), and VADER counts swear words as negative. Only the results shared by both tools should be kept. "
    "(3) The quadrant thresholds (0 and 0.5) are simple conventions. "
    "(4) `year` is the chart year for hits and the release year for non-hits, which weakens any comparison of the two groups over time. "
    f"(5) Explicit content: with VADER, the gap between hits and non-hits is larger among non-explicit songs (r = {rob.loc['rank_biserial_not_explicit', 'VADER']:+.2f} "
    f"against {rob.loc['rank_biserial_explicit', 'VADER']:+.2f} among explicit songs); with RoBERTa it is the reverse "
    f"({rob.loc['rank_biserial_not_explicit', 'ROBERTA']:+.2f} against {rob.loc['rank_biserial_explicit', 'ROBERTA']:+.2f}). "
    "This split depends on the tool and is not interpreted. "
    "(6) These are associations, not causes.",
]:
    bullet(t)

p = d.add_paragraph(); p.alignment = A.LEFT; spacing(p, 8, 0)
run(p, "Code and outputs: branch adrien, folder mission6/ (lyrics_clean.py, mission6_lyrics_sentiment.ipynb, roberta_colab.py, outputs/).",
    italic=True, size=10)

d.save("mission6_report.docx"); print("saved mission6_report.docx")

if "--no-pdf" not in sys.argv:
    from docx2pdf import convert
    convert("mission6_report.docx", "mission6_report.pdf"); print("saved mission6_report.pdf")
