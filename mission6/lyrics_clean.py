"""Mission 6 - shared lyrics cleaning.

One cleaning for every lyrics mission (6: sentiment, 7: vocabulary / themes), so that
all lyrics variables are computed on the same text:

    import sys; sys.path.append("../mission6")
    from lyrics_clean import clean_lyrics, english_subset
    sub = english_subset(df)                 # lyrics present and language_ft == "en", cleaned
    sub["lyrics_clean"]                      # cleaned text, line breaks kept

Cleaning is deliberately light, because VADER uses capital letters, punctuation and
line structure: the text is NOT lowercased and punctuation is NOT removed. Missions that
need a bag of words can lowercase / tokenize `lyrics_clean` themselves.
"""
from __future__ import annotations

import re

import pandas as pd

try:
    import ftfy
except ImportError:  # optional: only a safety net, no mis-encoded text was found in base_clean.csv
    ftfy = None

# Genius section tags: [Chorus], [Verse 1: Artist], ... (may span several lines).
# Innermost tags are removed first and the regex is applied until nothing changes, so
# that nested tags such as "[Verse 2: Jay-Z [Uh] & Cam'ron]" disappear entirely.
TAG_RE = re.compile(r"\[[^\[\]]*\]")
SPACES_RE = re.compile(r"[ \t  ​]+")
BLANK_LINES_RE = re.compile(r"\n{2,}")

LYRICS_COL = "lyrics"
LANG_COL = "language_ft"
LANG = "en"


def clean_lyrics(text) -> str | None:
    """Clean one lyrics text. Returns None for a missing value (never an empty string as 0).

    Steps: fix encoding (ftfy), unify line endings, drop [...] tags (also multi-line),
    collapse repeated spaces, strip each line, collapse repeated blank lines, strip the text.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return None
    text = str(text)
    if ftfy is not None:
        text = ftfy.fix_text(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    n = 1
    while n:
        text, n = TAG_RE.subn("", text)
    text = SPACES_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = BLANK_LINES_RE.sub("\n\n", text)
    return text.strip()


def lyric_lines(text: str | None) -> list[str]:
    """Non-empty lines of a cleaned text (the unit of the line-by-line sentiment)."""
    if not text:
        return []
    return [line for line in text.split("\n") if line.strip()]


def english_subset(df: pd.DataFrame, lyrics_col: str = LYRICS_COL, lang_col: str = LANG_COL,
                   out_col: str = "lyrics_clean") -> pd.DataFrame:
    """Songs with lyrics and language_ft == "en", with a cleaned-lyrics column added.

    Returns a copy; songs outside the subset are simply absent (they must stay NaN when
    the results are joined back on `id`, never 0).
    """
    mask = df[lyrics_col].notna() & df[lang_col].eq(LANG)
    sub = df.loc[mask].copy()
    sub[out_col] = sub[lyrics_col].map(clean_lyrics)
    return sub
