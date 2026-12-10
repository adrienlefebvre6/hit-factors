import copy, sys
from pptx import Presentation
from pptx.util import Emu, Pt
from pptx.dml.color import RGBColor
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

TPL, OUT = sys.argv[1], sys.argv[2]
p = Presentation(TPL)
RED, BLUE, INK, MUTED, BOX = RGBColor(0xC0, 0, 0), RGBColor(0x2A, 0x78, 0xD6), RGBColor(0x26, 0x26, 0x26), RGBColor(0x59, 0x59, 0x59), RGBColor(0xF4, 0xF3, 0xF1)
TEAL, PURPLE, GREY, ORANGE = RGBColor(31, 158, 137), RGBColor(123, 92, 204), RGBColor(0xB8, 0xB8, 0xB8), RGBColor(235, 104, 52)
LAY = {l.name: l for l in p.slide_layouts}

# keep a copy of a filled slide-number placeholder from an existing slide
SLDNUM = None
for sl in p.slides:
    for ph in sl.placeholders:
        if ph.placeholder_format.idx == 12 and SLDNUM is None: SLDNUM = copy.deepcopy(ph._element)
# drop all existing slides: we only deliver the new ones
sldIdLst = p.slides._sldIdLst
for sldId in list(sldIdLst):
    p.part.drop_rel(sldId.rId); sldIdLst.remove(sldId)

def new_slide(layout, title):
    s = p.slides.add_slide(LAY[layout])
    for ph in list(s.placeholders):
        t = ph.placeholder_format.type
        if ph.placeholder_format.idx == 0: ph.text_frame.text = title
        else: ph._element.getparent().remove(ph._element)
    if SLDNUM is not None: s.shapes._spTree.append(copy.deepcopy(SLDNUM))
    return s

def text(s, x, y, w, h, parts, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, space=6):
    """parts: str, or list of paragraphs; each paragraph = list of (text, bold) or str"""
    tb = s.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(91440)
    paras = parts if isinstance(parts, list) else [parts]
    for i, para in enumerate(paras):
        pp = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); pp.alignment = align; pp.space_after = Pt(space)
        runs = para if isinstance(para, list) else [(para, bold)]
        for t, b in runs:
            r = pp.add_run(); r.text = t; f = r.font; f.size = Pt(size); f.bold = b; f.name = "Calibri"; f.color.rgb = color
    return tb

def stat_box(s, x, y, w, h, big, small, color=RED):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h))
    b.adjustments[0] = 0.08; b.fill.solid(); b.fill.fore_color.rgb = BOX; b.line.fill.background(); b.shadow.inherit = False
    text(s, x + 228600, y + 73152, w - 365760, 685800, big, size=36, color=color, bold=True)
    text(s, x + 228600, y + 749808, w - 365760, 502920, small, size=13)

def style_chart(ch, colors, fmt='0.00', maxv=None, minv=None, horizontal=False, legend=False, unit=None, axfmt=None):
    ch.has_title = False; ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False; ch.legend.font.size = Pt(11)
    ch.font.name = "Calibri"; ch.font.size = Pt(11); ch.font.color.rgb = MUTED
    plot = ch.plots[0]; plot.gap_width = 45; plot.has_data_labels = True
    dl = plot.data_labels; dl.number_format = fmt; dl.number_format_is_linked = False; dl.font.size = Pt(11); dl.font.color.rgb = MUTED
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    ser = plot.series[0]
    for i, c in enumerate(colors):
        pt = ser.points[i]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = c
    va = ch.value_axis; va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = RGBColor(0xE6, 0xE6, 0xE6)
    va.format.line.fill.background(); va.tick_labels.font.size = Pt(10)
    if maxv is not None: va.maximum_scale = maxv
    if minv is not None: va.minimum_scale = minv
    if unit: va.major_unit = unit
    va.tick_labels.number_format = axfmt or fmt; va.tick_labels.number_format_is_linked = False
    if horizontal: va.visible = False; va.has_major_gridlines = False
    ca = ch.category_axis; ca.tick_labels.font.size = Pt(11); ca.format.line.color.rgb = RGBColor(0x88, 0x88, 0x88)
    ca.has_major_gridlines = False

LEFT_X, CH_Y, CH_W, CH_H = 365760, 1783080, 5852160, 4023360
RIGHT_X, RIGHT_W = 6446520, 5257800

# ---------------- Slide 1: models ----------------
s = new_slide("2_Two Content", "Sound alone already predicts hits")
text(s, 411480, 1417320, 5760720, 365760, "ROC-AUC by model (5-fold cross-validation)", size=14, bold=True)
cd = CategoryChartData(); cd.categories = ["Baseline", "Logistic\nregression", "XGBoost", "Random\nforest"]
cd.add_series("ROC-AUC", (0.50, 0.77, 0.80, 0.80))
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Emu(LEFT_X), Emu(CH_Y), Emu(CH_W), Emu(CH_H), cd).chart
style_chart(ch, [GREY, TEAL, TEAL, PURPLE], maxv=0.9, minv=0.4, unit=0.1, axfmt='0.0')
text(s, 411480, 5806440, 5760720, 365760, "0.5 = random guess, 1 = perfect ranking", size=11, color=MUTED)
text(s, RIGHT_X, 1371600, RIGHT_W, 731520, "0.50 → 0.80", size=32, color=RED, bold=True)
text(s, RIGHT_X, 2057400, RIGHT_W, 3840480, [
    "ROC-AUC of a random guess, then of the best model (random forest)",
    "",
    [("Inputs: ", True), ("14 song features only: audio profile, duration, key, mode, explicit. Nothing that comes from success (peak, weeks on chart…).", False)],
    [("Method: ", True), ("random forest, XGBoost and logistic regression, class weights for the 4.8% of hits, stratified 5-fold cross-validation, final test on 32,042 unseen songs.", False)],
    [("Kept: ", True), ("random forest, tied with XGBoost on ROC-AUC but with the best F1; trees beat the linear model because some effects are not linear.", False)],
], size=14)

# ---------------- Slide 2: ranking ----------------
s = new_slide("1_Comparison", "The model ranks songs well")
stat_box(s, 502920, 1234440, 3931920, 1298448, "24.6%", "of the 5% top-scored songs are hits")
stat_box(s, 502920, 2715768, 3931920, 1298448, "4.8%", "hit rate in the whole dataset", color=BLUE)
stat_box(s, 502920, 4197096, 3931920, 1298448, "0.795", "ROC-AUC on 32,042 unseen songs (PR-AUC 0.20, 4× random)")
text(s, 4846320, 1188720, 6858000, 365760, "Share of hits by decile of the model score (%)", size=14, bold=True)
cd = CategoryChartData(); cd.categories = [f"D{i}" for i in range(1, 11)]
cd.add_series("Hit rate", (0.4, 0.7, 1.0, 1.7, 2.2, 3.4, 4.2, 5.7, 9.3, 19.5))
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Emu(4800600), Emu(1554480), Emu(6949440), Emu(4160520), cd).chart
style_chart(ch, [TEAL] * 9 + [PURPLE], fmt='0.0"%"', maxv=22, minv=0, unit=5, axfmt='0')
text(s, 4846320, 5715000, 6858000, 365760, "Test set. D1 = 10% lowest scores, D10 = 10% highest. Precision 21.5%, recall 34.3% at the chosen threshold", size=11, color=MUTED)

# ---------------- Slide 3: what matters ----------------
s = new_slide("2_Two Content", "What a hit sounds like")
text(s, 411480, 1417320, 5760720, 365760, "Variable importance (drop in PR-AUC when shuffled)", size=14, bold=True)
imp = [("explicit", .083), ("acousticness", .052), ("loudness", .044), ("energy", .033), ("instrumentalness", .029),
       ("duration", .028), ("valence", .022), ("danceability", .012), ("mode", .009), ("tempo", .009), ("key", .002)]
cd = CategoryChartData(); cd.categories = [n for n, _ in imp[::-1]]; cd.add_series("Importance", [v for _, v in imp[::-1]])
ch = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Emu(LEFT_X), Emu(CH_Y), Emu(CH_W), Emu(CH_H), cd).chart
style_chart(ch, [PURPLE if v >= .02 else GREY for _, v in imp[::-1]], fmt='0.000', minv=0, maxv=0.095, horizontal=True)
ch.plots[0].gap_width = 35
text(s, RIGHT_X, 1371600, RIGHT_W, 731520, "Explicit, loud, sung", size=32, color=RED, bold=True)
text(s, RIGHT_X, 2057400, RIGHT_W, 3840480, [
    "The typical hit profile learned by the model",
    "",
    [("Explicit: ", True), ("score × 2.3 (0.47 vs 0.21). Strongest variable, largely linked to rap.", False)],
    [("Production: ", True), ("louder songs score higher; acoustic and instrumental songs score lower.", False)],
    [("Duration: ", True), ("a sweet spot around 3.5–4 minutes, shorter and longer songs score lower.", False)],
    [("Almost no effect: ", True), ("key, tempo, time signature, liveness, speechiness.", False)],
], size=14)

# ---------------- Slide 4: robustness ----------------
s = new_slide("2_Two Content", "A robust model, shared with the team")
text(s, 411480, 1417320, 5760720, 365760, "ROC-AUC under different checks", size=14, bold=True)
cd = CategoryChartData(); cd.categories = ["All songs", "Artists\nseparated", "2000–2011", "2012–2020", "+ genre"]
cd.add_series("ROC-AUC", (0.800, 0.797, 0.809, 0.806, 0.862))
ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Emu(LEFT_X), Emu(CH_Y), Emu(CH_W), Emu(CH_H), cd).chart
style_chart(ch, [PURPLE, PURPLE, TEAL, TEAL, ORANGE], maxv=0.9, minv=0.6, unit=0.1, axfmt='0.0')
text(s, 411480, 5806440, 5760720, 365760, "\"+ genre\": XGBoost with the genre family added as an input", size=11, color=MUTED)
text(s, RIGHT_X, 1371600, RIGHT_W, 731520, "0.80 everywhere", size=32, color=RED, bold=True)
text(s, RIGHT_X, 2057400, RIGHT_W, 3840480, [
    "Same score when artists are kept apart and in both eras",
    "",
    [("Not memorising artists: ", True), ("all songs of an artist in the same fold, 0.797.", False)],
    [("Genre: ", True), ("+0.06, but it mostly says \"US market or not\": hits come from a US chart, non-hits from a worldwide catalogue. Kept out of the main model.", False)],
    [("Shared pipeline: ", True), ("missions 4 and 5 reuse the same preparation; artist fame (next slides) and lyrics are added by name.", False)],
], size=14)

p.save(OUT); print("saved", len(p.slides), "slides")
