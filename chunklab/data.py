"""Load the normalised datasets produced by download_datasets.py."""
import os
import json
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(os.path.dirname(HERE), "Datasets")


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _read_qrels(path):
    """qid -> {doc_id: score}."""
    qrels = {}
    if not os.path.exists(path):
        return qrels
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            qid, did, score = parts
            try:
                s = int(float(score))
            except ValueError:
                continue
            if s > 0:
                qrels.setdefault(qid, {})[did] = s
    return qrels


@dataclass
class Dataset:
    name: str
    documents: list        # [{doc_id, title, text}]
    queries: list          # [{qid, question, answers, gold_doc_ids}]
    qrels: dict = field(default_factory=dict)   # qid -> {doc_id: score}

    @property
    def doc_ids(self):
        return {d["doc_id"] for d in self.documents}

    def gold_for(self, qid, gold_doc_ids=None):
        """Relevant doc_ids for a query, preferring graded qrels over gold_doc_ids."""
        if qid in self.qrels:
            return set(self.qrels[qid].keys())
        return set(gold_doc_ids or [])

    def eval_queries(self):
        """Queries whose gold documents are actually present in the corpus."""
        present = self.doc_ids
        out = []
        for q in self.queries:
            gold = self.gold_for(q["qid"], q.get("gold_doc_ids")) & present
            if gold:
                out.append((q, gold))
        return out


def load_dataset(name, base=DATASETS_DIR, max_docs=None, max_queries=None):
    d = os.path.join(base, name)
    docs = _read_jsonl(os.path.join(d, "documents.jsonl"))
    docs = [x for x in docs if (x.get("text") or "").strip()]
    if max_docs:
        docs = docs[:max_docs]
    queries = _read_jsonl(os.path.join(d, "queries.jsonl"))
    if max_queries:
        queries = queries[:max_queries]
    qrels = _read_qrels(os.path.join(d, "qrels.tsv"))
    return Dataset(name=name, documents=docs, queries=queries, qrels=qrels)


def available_datasets(base=DATASETS_DIR):
    if not os.path.isdir(base):
        return []
    return sorted(
        n for n in os.listdir(base)
        if os.path.exists(os.path.join(base, n, "documents.jsonl"))
    )
