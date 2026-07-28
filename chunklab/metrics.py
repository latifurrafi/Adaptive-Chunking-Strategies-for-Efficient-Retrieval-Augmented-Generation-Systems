"""Doc-level retrieval quality metrics: Recall@k, nDCG@k, MRR."""
import numpy as np


def _graded(doc, gold, qrels):
    if qrels and doc in qrels:
        return qrels[doc]
    return 1 if doc in gold else 0


def recall_at_k(ranked, gold, k):
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def mrr(ranked, gold):
    for i, d in enumerate(ranked):
        if d in gold:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(ranked, gold, k, qrels=None):
    rels = [_graded(d, gold, qrels) for d in ranked[:k]]
    dcg = sum(r / np.log2(i + 2) for i, r in enumerate(rels))
    ideal = sorted((_graded(d, gold, qrels) for d in gold), reverse=True)[:k]
    idcg = sum(r / np.log2(i + 2) for i, r in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def evaluate(rankings, golds, k, qrels_all=None):
    R, N, M = [], [], []
    for qid, ranked in rankings.items():
        gold = golds[qid]
        qr = qrels_all.get(qid) if qrels_all else None
        R.append(recall_at_k(ranked, gold, k))
        N.append(ndcg_at_k(ranked, gold, k, qr))
        M.append(mrr(ranked, gold))
    return {
        f"recall@{k}": float(np.mean(R)) if R else 0.0,
        f"ndcg@{k}": float(np.mean(N)) if N else 0.0,
        "mrr": float(np.mean(M)) if M else 0.0,
        "n_queries": len(R),
    }
