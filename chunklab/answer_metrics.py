"""SQuAD-style answer-quality metrics: Exact Match and token-F1 (max over gold answers)."""
import re
import string
import collections


def normalize(s):
    """Lowercase, strip articles / punctuation / extra whitespace (SQuAD normalisation)."""
    s = (s or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return re.sub(r"\s+", " ", s).strip()


def exact_match(pred, golds):
    if not golds:
        return 0.0
    p = normalize(pred)
    return float(any(p == normalize(g) for g in golds))


def cover(pred, golds):
    """1 if any (normalised) gold answer appears inside the (normalised) prediction.

    Robust to verbose chat-model answers, e.g. pred "the director is Nolan" covers gold "Nolan".
    """
    if not golds:
        return 0.0
    p = normalize(pred)
    return float(any(normalize(g) and normalize(g) in p for g in golds))


def token_f1(pred, golds):
    if not golds:
        return 0.0
    pt = normalize(pred).split()
    best = 0.0
    for g in golds:
        gt = normalize(g).split()
        if not pt and not gt:
            best = max(best, 1.0); continue
        if not pt or not gt:
            continue
        common = collections.Counter(pt) & collections.Counter(gt)
        ns = sum(common.values())
        if ns == 0:
            continue
        prec, rec = ns / len(pt), ns / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def evaluate_answers(preds, golds_list):
    import numpy as np
    ems = [exact_match(p, g) for p, g in zip(preds, golds_list)]
    f1s = [token_f1(p, g) for p, g in zip(preds, golds_list)]
    covs = [cover(p, g) for p, g in zip(preds, golds_list)]
    return {"EM": float(np.mean(ems)) if ems else 0.0,
            "F1": float(np.mean(f1s)) if f1s else 0.0,
            "cover": float(np.mean(covs)) if covs else 0.0,
            "n_answered": len(preds)}
