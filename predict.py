"""
predict.py - load the saved toxic-comment model and classify new text.

Put this file next to the `toxic_project` folder (which holds toxic_pipeline.pkl).

Usage:
    python predict.py "you are a stupid idiot"
    python predict.py "text one" "text two"
    python predict.py            (interactive mode, type comments, empty line to quit)

Or import it:
    from predict import predict_text
    predict_text("hello there")
"""
import re
import sys
import joblib
import numpy as np
import pandas as pd

MODEL_PATH = "toxic_project/toxic_pipeline.pkl"

# ---------------------------------------------------------------------------
# Cleaning helpers. These MUST be identical to the ones used in training
# (the pkl does not store them).
# ---------------------------------------------------------------------------
_URL = re.compile(r"https?://\S+|www\.\S+")
_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_REPEAT = re.compile(r"(.)\1{2,}")
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")

_CONTRACTIONS = [
    (r"\bwon't\b", " will not "), (r"\bcan't\b", " cannot "), (r"\bain't\b", " is not "),
    (r"n't\b", " not "), (r"'re\b", " are "), (r"'ve\b", " have "),
    (r"'ll\b", " will "), (r"'m\b", " am "), (r"'d\b", " would "),
]
_CONTRACTIONS = [(re.compile(p), r) for p, r in _CONTRACTIONS]


def clean_text(t):
    t = str(t).lower().replace("\\n", " ")
    t = _URL.sub(" url ", t)
    t = _IP.sub(" ipaddr ", t)
    t = t.replace("’", "'").replace("`", "'")
    for pat, rep in _CONTRACTIONS:
        t = pat.sub(rep, t)
    t = _REPEAT.sub(r"\1\1", t)
    t = _DIGITS.sub(" ", t)
    return _SPACES.sub(" ", t).strip()


def build_X(texts):
    """Cleaned text + 3 numeric columns, the format the ColumnTransformer expects."""
    s = pd.Series(list(texts)).astype(str)
    return pd.DataFrame({
        "comment_text": s.apply(clean_text),
        "length": s.str.len(),
        "caps_ratio": s.apply(lambda t: sum(c.isupper() for c in t) / (len(t) + 1)),
        "exclaim": s.str.count("!"),
    })


def get_scores(model, X_):
    return model.predict_proba(X_) if hasattr(model, "predict_proba") else model.decision_function(X_)


# ---------------------------------------------------------------------------
# Load the saved artifact once, when the file is imported/run.
# ---------------------------------------------------------------------------
art = joblib.load(MODEL_PATH)
pipe = art["pipeline"]
thresholds = art["thresholds"]
LABELS = art["labels"]


def predict_text(texts):
    """Return one dict per input text: {label: True/False}."""
    if isinstance(texts, str):
        texts = [texts]
    scores = get_scores(pipe, build_X(texts))
    return [
        {l: bool(scores[j, i] >= thresholds[l]) for i, l in enumerate(LABELS)}
        for j in range(len(texts))
    ]


def predict_detailed(texts):
    """Same as predict_text, but also returns the raw score per label."""
    if isinstance(texts, str):
        texts = [texts]
    scores = get_scores(pipe, build_X(texts))
    return [
        {l: {"flag": bool(scores[j, i] >= thresholds[l]), "score": float(scores[j, i])}
         for i, l in enumerate(LABELS)}
        for j in range(len(texts))
    ]


def _show(text, result):
    flagged = [l for l, v in result.items() if v]
    print(f"\n> {text}")
    print("  toxic types:", ", ".join(flagged) if flagged else "none (clean)")


if __name__ == "__main__":
    inputs = sys.argv[1:]
    if inputs:
        for t, r in zip(inputs, predict_text(inputs)):
            _show(t, r)
    else:
        print("Type a comment (empty line to quit).")
        while True:
            t = input("\n> ").strip()
            if not t:
                break
            _show(t, predict_text(t)[0])
