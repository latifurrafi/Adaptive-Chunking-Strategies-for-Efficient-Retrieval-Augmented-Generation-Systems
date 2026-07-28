"""LeanChunk distillation: cheap gap features + a tiny classifier that mimics the teacher.

Pipeline:
  1. gap_features(units, sents)     -> cheap features at each inter-sentence gap
  2. build_training_data(docs, T)   -> (X, y) where y = teacher T's boundary decisions
  3. train_classifier(X, y)         -> a LogReg / GBDT scorer used by LeanChunker(classifier=...)
"""
import os
import numpy as np

from . import embedding
from .text import segment, ntokens

FEATURE_NAMES = [
    "tfidf_dist", "next_para_start", "next_heading",
    "cur_tokens", "next_tokens", "cur_chars", "next_chars",
]


def gap_features(units, sents):
    """Feature matrix of shape (len(sents)-1, len(FEATURE_NAMES)) — all cheap/CPU-only."""
    n = len(sents)
    if n < 2:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    tfidf = embedding.tfidf_consecutive_distances(sents)
    feats = np.zeros((n - 1, len(FEATURE_NAMES)), dtype=np.float32)
    for i in range(n - 1):
        nxt = units[i + 1]
        feats[i] = [
            float(tfidf[i]) if i < len(tfidf) else 0.0,
            1.0 if nxt.para_start else 0.0,
            1.0 if nxt.heading else 0.0,
            float(ntokens(sents[i])),
            float(ntokens(sents[i + 1])),
            float(len(sents[i])),
            float(len(sents[i + 1])),
        ]
    return feats


def build_training_data(documents, teacher, max_docs=None, min_sents=3, max_sents=500, cache_path=None):
    """Assemble (X, y): cheap features -> teacher boundary labels (silver labels).

    Silver labels are expensive (they run the teacher), so cache_path memoises them.
    """
    if cache_path and os.path.exists(cache_path):
        d = np.load(cache_path)
        return d["X"], d["y"]
    Xs, ys = [], []
    docs = documents[:max_docs] if max_docs else documents
    for d in docs:
        units = segment(d["text"])
        sents = [u.text for u in units]
        if len(sents) < min_sents or len(sents) > max_sents:
            continue
        X = gap_features(units, sents)
        y = teacher.boundary_labels(sents).astype(int)
        if X.shape[0] == 0 or X.shape[0] != len(y):
            continue
        Xs.append(X)
        ys.append(y)
    if not Xs:
        return np.zeros((0, len(FEATURE_NAMES))), np.zeros((0,))
    X, y = np.vstack(Xs), np.concatenate(ys)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez(cache_path, X=X, y=y)
    return X, y


def train_classifier(X, y, kind="gbdt"):
    # class_weight="balanced" counters the ~10% boundary base rate.
    if kind == "logreg":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    else:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.1,
                                              max_iter=300, l2_regularization=1.0,
                                              class_weight="balanced")
    clf.fit(X, y)
    return clf


def best_threshold(y_true, proba):
    """Decision threshold that maximises F1 (calibrates for class imbalance)."""
    from sklearn.metrics import f1_score
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        f = f1_score(y_true, (proba >= t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t, best_f


def boundary_agreement(clf, documents, teacher, threshold=0.5, max_docs=None):
    """Precision/Recall/F1 of the distilled classifier's boundaries vs the teacher's."""
    X, y = build_training_data(documents, teacher, max_docs=max_docs)
    if X.shape[0] == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    pred = (clf.predict_proba(X)[:, 1] >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "support": int(np.sum(y))}
