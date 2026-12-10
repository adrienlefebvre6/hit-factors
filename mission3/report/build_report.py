import docx
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

d = docx.Document()
sec = d.sections[0]; sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"): setattr(sec, m, Cm(2.5))
st = d.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
FONT = "Times New Roman"

def run(p, text, bold=False, italic=False, size=None):
    r = p.add_run(text); r.font.name = FONT; r.bold = bold; r.italic = italic
    if size: r.font.size = Pt(size)
    return r

def rich(p, text):
    # **bold** and `code` markup
    import re
    for part in re.split(r"(\*\*.+?\*\*|`.+?`)", text):
        if part.startswith("**"): run(p, part[2:-2], bold=True)
        elif part.startswith("`"): r = run(p, part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(10.5)
        elif part: run(p, part)

def spacing(p, before, after, line=None):
    pf = p.paragraph_format; pf.space_before = Pt(before); pf.space_after = Pt(after)
    if line: pf.line_spacing = line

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
    p = d.add_paragraph(); p.alignment = A.CENTER; p.add_run().add_picture(path, width=Cm(width)); spacing(p, 6, 0); p.paragraph_format.keep_with_next = True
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
            rich_cell = run(p, str(v), bold=ri in bold_rows, size=10)
    t.autofit = False
    grid = t._tbl.tblGrid
    for i, gc in enumerate(grid.findall(qn("w:gridCol"))): gc.set(qn("w:w"), str(int(Cm(widths[i]).twips)))
    for row in t.rows:
        for i, w in enumerate(widths): row.cells[i].width = Cm(w)
        for c in row.cells:
            for pp in c.paragraphs: pp.paragraph_format.keep_with_next = True; pp.paragraph_format.space_after = Pt(1)
    d.add_paragraph().paragraph_format.space_after = Pt(2)

F = "fig/"
# ---------------------------------------------------------------------------
h1("3. Hit prediction model (classification)")
h2("3.1 Motivation and method")
para("The descriptive analysis compares hits and non-hits one variable at a time. This part asks the combined question: "
     "**from its own characteristics only, can we predict whether a song enters the Billboard Hot 100?** "
     "The aim is not to build a perfect predictor (sound alone cannot know about marketing, labels or the artist's fame) "
     "but to measure how much signal the audio profile carries, and which characteristics carry it. "
     "The model is also the common base for Missions 4 (model by era) and 5 (how big a hit), and the variables of Missions 6 to 8 will be added to it.")

para("**Choice of inputs.** The model uses the 14 song-level variables available for all 160,206 songs, with no missing values: "
     "ten continuous audio features (danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration in minutes), "
     "two categorical ones (key, time signature, one-hot encoded) and two binary ones (mode, explicit). "
     "Everything that is a consequence of success, or whose presence differs between hits and non-hits, was excluded (Table 3.1). "
     "The second point matters as much as the first: the release date is missing for 44% of hits and for no non-hit, and lyrics are missing for 49% of non-hits against 9% of hits. "
     "A model fed with these columns would learn that a missing date means hit, which says nothing about music. "
     "A check in the code stops the pipeline if one of the excluded columns is ever passed as an input.")

table("Table 3.1 – Columns of base_clean.csv not used as inputs, and why",
      ["Columns", "Reason for exclusion"],
      [["peak_position, wks_on_chart, first_chart_week, days_to_chart, still_charting, charted_before_2000", "Consequences of success: they only exist for hits (leakage)"],
       ["release_date, release_precision (and release month / weekday)", "Missing for 44% of hits and 0% of non-hits: the gap itself would reveal the answer"],
       ["lyrics, language_ft, lyr_id, lyr_n_matches", "Missing for 49% of non-hits vs 9% of hits; lyrics features come from Missions 6–7"],
       ["year", "Not the same definition for hits (chart year) and non-hits (release year)"],
       ["genre", "Tested separately (Section 3.2, Figure 3.6), kept out of the main model"],
       ["id, song, artist, spotify_genres, relabeled_hit", "Identifiers, raw text or cleaning flag"]],
      [7.5, 8.5])

para("**Validation scheme.** 20% of the songs (32,042, stratified) were set aside as a **test set**, used only once at the very end. "
     "All model choices were made on the remaining 128,164 songs with **stratified 5-fold cross-validation**: each fold keeps the same share of hits (4.8%). "
     "Hits are rare, so accuracy is meaningless here (always answering \"non-hit\" is 95.2% accurate). We report instead "
     "**ROC-AUC** (probability that a random hit gets a higher score than a random non-hit; 0.5 = chance), "
     "**PR-AUC** (average precision; its random level is the hit rate, 0.048), and **F1, precision and recall** for the hit class.")

para("**Class imbalance.** Instead of resampling, each model gives more weight to hits: `class_weight=\"balanced\"` for logistic regression and random forest, "
     "and `scale_pos_weight` = number of non-hits / number of hits ≈ 19.8 for XGBoost.")

para("**Models compared.** Two **baselines** put the scores in context: one always predicts the average hit rate, the other answers at random in the same proportions. "
     "They are compared with a **logistic regression** (standardized inputs), a **random forest** (300 trees, at least 20 songs per leaf) and **XGBoost** "
     "(400 trees, depth 6, learning rate 0.05). The best model then went through a light random search of its settings (15 combinations, 3-fold CV). "
     "Finally, the decision threshold was chosen to maximize F1 on out-of-fold predictions of the training set, instead of the default 0.5.")

para("**A reusable pipeline.** All the preparation lives in a single scikit-learn `Pipeline` defined in `mission3/hit_model.py`: "
     "median imputation, scaling (logistic regression only), one-hot encoding of key and time signature (rare categories grouped), then the classifier. "
     "Missions 4 and 5 import the same file, so all models share exactly the same preparation; "
     "the variables of Missions 6–8 are added by name (`extra_num=[...]`) without changing the code.")

para("**Reading the model.** Two complementary tools: **permutation importance** on the test set (how much PR-AUC drops when the values of one variable are shuffled, 5 repetitions), "
     "which says how much the model relies on a variable; and **partial dependence** (average score when one variable changes and the others stay as they are), "
     "which gives the direction of the effect. Logistic regression coefficients were used as a cross-check.")

# ---------------------------------------------------------------------------
h2("3.2 Results")
para("**All three models clearly beat the baselines; the random forest is kept.** The two baselines stay at chance level (ROC-AUC 0.50, PR-AUC 0.048). "
     "The logistic regression reaches a ROC-AUC of 0.77, and the two tree models reach 0.80 (Table 3.2, Figure 3.1). "
     "The random forest and XGBoost are tied on ROC-AUC and PR-AUC; the random forest was kept because it has the best F1 and precision at the default threshold. "
     "The variation between folds is small (standard deviation ≤ 0.008), so the ranking of the models is stable. "
     "The gain of the trees over the logistic regression shows that some effects are not linear (for example duration, see Figure 3.5).")

table("Table 3.2 – Scores of the models, stratified 5-fold cross-validation on the training set (threshold 0.5)",
      ["Model", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"],
      [["Baseline (always the average rate)", "0.500", "0.048", "0.000", "0.000", "0.000"],
       ["Baseline (random, same proportions)", "0.503", "0.048", "0.053", "0.053", "0.054"],
       ["Logistic regression", "0.770", "0.154", "0.180", "0.103", "0.723"],
       ["Random forest (kept)", "0.800", "0.200", "0.264", "0.193", "0.416"],
       ["XGBoost", "0.799", "0.199", "0.223", "0.134", "0.650"]],
      [6.2, 1.9, 1.9, 1.6, 1.9, 1.7], bold_rows=(3,))
figure(F + "f1_models.png", 16, "Figure 3.1 – ROC-AUC and PR-AUC of the five models (mean ± standard deviation over 5 folds; dashed line: random model)")

para("**Final evaluation on the test set.** The tuning step barely changed the random forest (PR-AUC 0.198 against 0.200 with the default settings), which shows that the result does not depend on fine-tuning. "
     "The threshold that maximizes F1 is 0.57. On the 32,042 test songs, never seen before, the model reaches a **ROC-AUC of 0.795 and a PR-AUC of 0.197, four times the random level** (Table 3.3, Figure 3.2). "
     "The scores are the same as in cross-validation, so the model does not overfit. "
     "At the chosen threshold, **21.5% of the songs flagged as hits are real hits (precision), and 34.3% of all hits are found (recall)**. "
     "Moving the threshold trades one for the other: at 0.5 the recall rises to 45.3% but the precision falls to 18.2%.")

table("Table 3.3 – Scores on the held-out test set (32,042 songs, 1,541 hits)",
      ["Model", "ROC-AUC", "PR-AUC", "F1", "Precision", "Recall"],
      [["Baseline (always the average rate)", "0.500", "0.048", "0.000", "0.000", "0.000"],
       ["Baseline (random, same proportions)", "0.498", "0.048", "0.044", "0.044", "0.044"],
       ["Random forest, threshold 0.50", "0.795", "0.197", "0.260", "0.182", "0.453"],
       ["Random forest, threshold 0.57 (final)", "0.795", "0.197", "0.265", "0.215", "0.343"]],
      [6.2, 1.9, 1.9, 1.6, 1.9, 1.7], bold_rows=(3,))
figure(F + "f2_curves.png", 15.5, "Figure 3.2 – ROC and precision-recall curves of the final model on the test set")

para("**In concrete terms: the model ranks songs well.** Precision and recall look low, but they must be compared with the 4.8% of hits in the data. "
     "Sorting the test songs by score shows what the model does well (Table 3.4, Figure 3.3): **among the 5% of songs with the highest score, 24.6% are hits, 5.1 times the average**, "
     "and the top 20% contain 60% of all hits. At the other end, the 10% of songs with the lowest score contain almost no hits (0.4%). "
     "The hit rate rises steadily from the first to the last decile, so the score is meaningful over its whole range, not only at the top.")

table("Table 3.4 – Hit rate among the songs with the highest scores (test set)",
      ["Songs with the highest score", "Number of songs", "Share of hits", "Times the average (4.8%)", "Share of all hits found"],
      [["Top 1%", "320", "37.2%", "7.7×", "7.7%"],
       ["Top 5%", "1,602", "24.6%", "5.1×", "25.6%"],
       ["Top 10%", "3,204", "19.5%", "4.0×", "40.5%"],
       ["Top 20%", "6,408", "14.4%", "3.0×", "59.8%"]],
      [4.2, 2.8, 2.6, 3.4, 3.2])
figure(F + "f3_deciles.png", 14.5, "Figure 3.3 – Share of hits in each decile of the model score, test set (dashed line: average hit rate)")

para("**What the model relies on.** Explicit content is by far the most important variable, followed by acousticness, loudness, energy and instrumentalness, then duration and valence "
     "(Figure 3.4). These are the same variables that stood out in the descriptive analysis, which is reassuring. "
     "Key and time signature bring almost nothing, and liveness and speechiness very little. "
     "The direction of each effect (Figure 3.5) is the following:")
bullet("**Explicit content:** the average score more than doubles when a song is explicit (0.47 against 0.21). In the raw data, 14.1% of explicit songs are hits against 3.7% of the others. "
       "This is largely linked to rap, which is very present among hits.")
bullet("**Production:** the score rises sharply with **loudness**, above about −10 dB, and falls as **acousticness** and **instrumentalness** increase. "
       "Even a small instrumental share lowers the score: hits are sung, loud and produced.")
bullet("**Energy and valence:** at equal loudness, higher energy lowers the score, and so does higher valence (very happy-sounding songs). "
       "Energy and loudness are strongly correlated (r = 0.72), so energy only adds what loudness does not already explain. This is why the effect is negative even though hits have slightly more energy on average (0.68 against 0.65).")
bullet("**Duration:** the effect is not linear. The score peaks for songs of **about 3.5 to 4 minutes** and falls for shorter and longer songs. "
       "A linear model cannot capture this \"sweet spot\", which partly explains why the trees do better.")
bullet("**Mode:** songs in a major key score slightly higher (0.25 against 0.21), a small effect.")
figure(F + "f4_importance.png", 13, "Figure 3.4 – Permutation importance on the test set: drop in PR-AUC when the variable is shuffled (mean ± standard deviation, 5 repetitions)")
figure(F + "f5_pdp.png", 16, "Figure 3.5 – Partial dependence: average model score when one variable changes, the others staying as they are (the score is weighted for class balance, so it is not a probability)")

para("**The results are robust (Figure 3.6).** Three checks were run on the training set. "
     "(1) A song by an artist seen in training could be easier to recognize. When all the songs of an artist are kept in the same fold (artist-grouped cross-validation), "
     "the ROC-AUC stays at 0.797 against 0.800, so **the model does not simply memorize artists**. "
     "(2) Trained separately on each era, the model reaches 0.809 for 2000–2011 and 0.806 for 2012–2020: the audio profile predicts hits equally well before and during the streaming era. "
     "How the important variables differ between the two eras is studied in Mission 4. "
     "(3) **Adding the genre family** raises the ROC-AUC of XGBoost from 0.80 to 0.86, and the PR-AUC from 0.20 to 0.36.")

figure(F + "f6_robustness.png", 15.5, "Figure 3.6 – ROC-AUC under different validation schemes (left) and with genre added as an input (right)")

para("**Why genre is kept out of the main model.** One could think the gain comes from the \"unknown\" genre, which covers 10.1% of non-hits against 2.1% of hits. "
     "This is not the case: without the songs of unknown genre, adding genre still raises the ROC-AUC from 0.79 to 0.86. "
     "The gain rather comes from the composition of the dataset. Country makes up 17.5% of hits but only 1.1% of non-hits (45% of country songs in the base are hits), "
     "and Latin makes up 12.2% of non-hits against 2.6% of hits. "
     "This mainly reflects the fact that hits come from a US chart while non-hits come from a worldwide Spotify catalogue: "
     "genre partly tells the model whether a song targets the US market, not whether it is a good song. "
     "For this reason the main model uses audio only, and the effect of genre is analysed in the genre section of the report.")

# ---------------------------------------------------------------------------
h2("3.3 Conclusions and limits")
for t in [
    "**The audio profile carries a real but partial signal.** With 14 song characteristics only, the random forest reaches a ROC-AUC of 0.795 and a PR-AUC of 0.197 on unseen songs, "
    "far above the baselines (0.50 and 0.048). Among the 5% of songs it ranks highest, one in four is a hit, five times the average. It cannot predict hits reliably on its own, which is expected: sound is only one of the factors.",
    "**A typical hit profile emerges:** explicit, loud, not acoustic, not instrumental, about 3.5 to 4 minutes long. Key, time signature, liveness and speechiness bring almost nothing.",
    "**The model is robust:** the same scores in cross-validation and on the test set, when artists are separated between folds, and in both eras (0.81 and 0.81). "
    "The three models give consistent results, and the tree models do better because some effects are not linear (duration).",
    "**Next steps.** Mission 8 found that the artist's previous hits alone reach a ROC-AUC of 0.846. Adding `n_prev_hits` and the lyrics variables of Missions 6–7 to this pipeline is the next step, "
    "and the model should be compared with and without them, since fame can hide the effect of the audio variables. The pipeline is ready for this: the new columns only need to be listed by name.",
    "**Limits.** (1) The audio features of hits and non-hits come from two different files (TidyTuesday Billboard data and the Kaggle 600k tracks). Both come from the Spotify API, "
    "but any systematic difference between the two extractions could be learned as a \"hit signal\". (2) The dataset is not a random sample of releases (4.8% hits, far more than in reality), "
    "so the scores rank songs but are not real probabilities of charting. (3) Billboard only measures the US market, while non-hits come from a worldwide catalogue (see the genre check above). "
    "(4) These are associations, not causes: the model shows which songs look like hits, not what makes them succeed.",
]:
    bullet(t)

p = d.add_paragraph(); p.alignment = A.LEFT; spacing(p, 8, 0)
run(p, "Code and outputs: branch mathias, folder mission3/ (hit_model.py, mission3_classification.ipynb, outputs/).", italic=True, size=10)
d.save("mission3_report.docx"); print("saved")
