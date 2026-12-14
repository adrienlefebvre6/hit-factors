"""Mission 6 - lyrics sentiment with a transformer (RoBERTa), to run on a GPU (e.g. Google Colab).

Model: cardiffnlp/twitter-roberta-base-sentiment-latest (3 classes: negative / neutral / positive).
Score: lyrics_sentiment_roberta = P(positive) - P(negative), between -1 and 1.

Lyrics are longer than the 512-token limit of the model, so each cleaned text is cut into chunks of
at most 512 tokens, made of whole lines (a line is never split, except a single line longer than
the limit, which is truncated). The class probabilities of the chunks are averaged, weighted by
the number of tokens of each chunk, so that a short last chunk does not count as much as a full one.

Usage
-----
1. On your machine (once), write the cleaned English subset to a small file to upload:
       python roberta_colab.py --prepare
   -> lyrics_en_clean.csv.gz (id + cleaned lyrics, git-ignored: lyrics are copyrighted).
2. Run it on a GPU.
   - Locally, with a CUDA build of PyTorch: python roberta_colab.py
     (about 7 minutes on an RTX 4050 laptop GPU for 33,710 texts).
   - Or on Colab (Runtime > Change runtime type > GPU): upload roberta_colab.py, lyrics_clean.py and
     lyrics_en_clean.csv.gz, then run
         !pip install -q transformers ftfy
         !python roberta_colab.py --input lyrics_en_clean.csv.gz
   Results are saved every block of songs, so the run can be restarted after an interruption:
   songs already scored are skipped.
3. Download outputs/lyrics_sentiment_roberta.csv into mission6/outputs/ and re-run the notebook.

Test on a few songs (CPU is fine, written to roberta_test.csv):
    python roberta_colab.py --input lyrics_en_clean.csv.gz --limit 20
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
MAX_TOKENS = 512          # model limit, special tokens included
PREPARED = Path("lyrics_en_clean.csv.gz")
OUT_FILE = Path("outputs/lyrics_sentiment_roberta.csv")


def prepare(base_path: str | None) -> None:
    """Write id + cleaned lyrics of the mission 6 subset (uses the shared cleaning)."""
    from lyrics_clean import english_subset
    candidates = [base_path] if base_path else ["base_clean.csv", "../base_clean.csv", "../CSV/base_clean.csv"]
    path = next(p for p in candidates if p and Path(p).exists())
    df = pd.read_csv(path, usecols=["id", "lyrics", "language_ft"], low_memory=False)
    sub = english_subset(df)
    sub[["id", "lyrics_clean"]].to_csv(PREPARED, index=False, compression="gzip")
    print(f"{len(sub):,} songs written to {PREPARED} ({PREPARED.stat().st_size / 1e6:.1f} MB)")


def load_texts(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "lyrics_clean" not in df.columns:           # base_clean.csv given directly
        from lyrics_clean import english_subset
        df = english_subset(df)
    return df[["id", "lyrics_clean"]].reset_index(drop=True)


def chunk_text(text: str, tokenizer, budget: int) -> list[tuple[str, int]]:
    """Group whole lines into chunks of at most `budget` tokens. Returns (chunk_text, n_tokens)."""
    lines = [l for l in str(text).split("\n") if l.strip()]
    lens = [len(t) for t in tokenizer(lines, add_special_tokens=False)["input_ids"]] if lines else []
    chunks, cur, cur_len = [], [], 0
    for line, n in zip(lines, lens):
        n_sep = 1 if cur else 0                     # the "\n" between two lines
        if cur and cur_len + n_sep + n > budget:
            chunks.append(("\n".join(cur), cur_len)); cur, cur_len = [], 0; n_sep = 0
        cur.append(line); cur_len += n_sep + n
    if cur:
        chunks.append(("\n".join(cur), cur_len))
    return [(t, max(1, min(n, budget))) for t, n in chunks]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true", help="write lyrics_en_clean.csv.gz and stop")
    ap.add_argument("--base", default=None, help="path to base_clean.csv (for --prepare)")
    ap.add_argument("--input", default=str(PREPARED), help="lyrics_en_clean.csv.gz or base_clean.csv")
    ap.add_argument("--output", default=str(OUT_FILE))
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--block", type=int, default=2000, help="songs per saved block")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N songs (test)")
    args = ap.parse_args()

    if args.prepare:
        prepare(args.base); return
    if args.limit and args.output == str(OUT_FILE):
        args.output = "roberta_test.csv"          # a test run never touches the real output
        Path(args.output).unlink(missing_ok=True)

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " (slow: use a GPU for the full run)"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).to(device).eval()
    if device == "cuda":
        model = model.half()
    labels = {v.lower(): k for k, v in model.config.id2label.items()}
    i_neg, i_neu, i_pos = labels["negative"], labels["neutral"], labels["positive"]
    budget = MAX_TOKENS - tokenizer.num_special_tokens_to_add()

    texts = load_texts(args.input)
    if args.limit:
        texts = texts.head(args.limit)
    out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out)["id"]) if out.exists() and not args.limit else set()
    todo = texts[~texts["id"].isin(done)].reset_index(drop=True)
    print(f"{len(texts):,} songs, {len(done):,} already scored, {len(todo):,} to score")

    t0 = time.time()
    for start in range(0, len(todo), args.block):
        block = todo.iloc[start:start + args.block]
        chunks = []                                   # (song position, text, n_tokens)
        for pos, text in enumerate(block["lyrics_clean"]):
            chunks += [(pos, t, n) for t, n in chunk_text(text, tokenizer, budget)]
        order = sorted(range(len(chunks)), key=lambda i: chunks[i][2])   # similar lengths per batch
        probs = np.zeros((len(chunks), 3), dtype=np.float32)
        with torch.inference_mode():
            for b in range(0, len(order), args.batch_size):
                idx = order[b:b + args.batch_size]
                enc = tokenizer([chunks[i][1] for i in idx], padding=True, truncation=True,
                                max_length=MAX_TOKENS, return_tensors="pt").to(device)
                p = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy()
                probs[idx] = p
        song = np.array([c[0] for c in chunks]); w = np.array([c[2] for c in chunks], dtype=np.float64)
        agg = np.zeros((len(block), 3)); wsum = np.bincount(song, weights=w, minlength=len(block))
        for k in range(3):
            agg[:, k] = np.bincount(song, weights=w * probs[:, k], minlength=len(block)) / wsum
        res = pd.DataFrame({
            "id": block["id"].values,
            "lyrics_sentiment_roberta": agg[:, i_pos] - agg[:, i_neg],
            "roberta_pos": agg[:, i_pos], "roberta_neu": agg[:, i_neu], "roberta_neg": agg[:, i_neg],
            "roberta_n_chunks": np.bincount(song, minlength=len(block)),
        })
        res.to_csv(out, mode="a", header=not out.exists(), index=False, float_format="%.5f")
        n = start + len(block)
        print(f"{n:,}/{len(todo):,} songs ({time.time() - t0:.0f}s)", flush=True)

    final = pd.read_csv(out).drop_duplicates("id", keep="last")
    final.to_csv(out, index=False, float_format="%.5f")
    print(f"done: {len(final):,} songs in {out}")
    print(final.describe().T.round(3))


if __name__ == "__main__":
    main()
