# chunklab — implementation

Evaluation harness for the paper **"Adaptive Chunking Strategies for Efficient
Retrieval-Augmented Generation Systems"**. It scores a portfolio of chunking
strategies on one protocol so the proposed **LeanChunk** method can be placed on a
**quality-vs-cost** frontier.

## Install

```bash
pip install -r requirements.txt
python download_datasets.py     # if Datasets/ is empty
```

Only `rank_bm25` is required beyond a standard scientific-Python stack. The semantic
teacher and dense retrieval use `sentence-transformers` (downloads a small MiniLM
model on first use).

## Layout

```
chunklab/
  text.py         cheap regex/rule segmentation (sentences, paragraphs, headings)
  data.py         load Datasets/<name>/ into a uniform Dataset object
  embedding.py    STEmbedder (transformer, expensive) + TF-IDF cohesion (cheap)
  chunkers.py     Fixed / Recursive / SentenceWindow / Semantic(teacher) / LeanChunk
  leanmodel.py    LeanChunk distillation: gap features + tiny classifier
  retrieval.py    BM25 + Dense retrieval over chunks -> document ranking
  metrics.py      Recall@k, nDCG@k, MRR
  experiment.py   run one chunker over one dataset -> quality + cost row
  generation.py   small local generator (Flan-T5) for downstream answer eval
  answer_metrics.py  SQuAD-style EM / token-F1
run_experiment.py   CLI: benchmark chunkers on a dataset (one retriever)
run_retrievers.py   CLI: chunk once, evaluate BM25 / Dense / Hybrid together
run_generation.py   CLI: downstream RAG answer quality (EM/F1) with a local LLM
distill_leanchunk.py  CLI: distil the teacher into LeanChunk, then evaluate
plot_pareto.py / plot_retrievers.py / plot_generation.py  figures
results/          CSV + JSON outputs + figures
models/           saved distilled classifiers
```

## Quickstart

```bash
# cheap chunkers only (no model download):
python run_experiment.py --dataset scifact --chunkers fixed,recursive,sentence,leanchunk

# add the expensive semantic teacher (long-document datasets show the real gap):
python run_experiment.py --dataset qasper --chunkers fixed,recursive,sentence,semantic,leanchunk

# distil the teacher into LeanChunk's tiny classifier and compare:
python distill_leanchunk.py --train-dataset qasper --eval-dataset qasper --max-train-docs 150
```

## The chunking portfolio

| Chunker | Cost | Idea |
|---------|------|------|
| `fixed` | floor | fixed-size token windows with overlap (structure-blind) |
| `recursive` | low | greedy pack paragraphs→sentences to a size cap |
| `sentence` | low | N sentences per chunk with stride |
| `semantic` | **high** | break where consecutive-sentence *embedding* distance is high — the **teacher** |
| `leanchunk` | low | break on structure + **TF-IDF cohesion**; optional **distilled classifier** |

## Evaluation protocol

All chunks from all documents go into one index. A query retrieves top chunks; the
ranking is de-duplicated to documents; quality is measured at the document level
against `gold_doc_ids` / `qrels`. **Cost** is chunking wall-time, chunk count, and
average chunk size. The pipeline (retriever + parameters) is held constant so
differences are attributable to chunking alone.

## LeanChunk (the proposed method)

Two modes, both CPU-only at serving time:

1. **Heuristic** — boundary when TF-IDF cohesion between adjacent sentences drops
   past a percentile, **or** a structural break (paragraph / heading) occurs.
2. **Distilled** — a tiny classifier (`leanmodel.py`) trained on cheap gap features
   to reproduce the semantic teacher's boundaries (`distill_leanchunk.py`). No
   transformer pass at inference — the win condition from the plan.

## Roadmap

- [x] BM25 benchmark + quality/cost Pareto (Figure A)
- [x] Distillation + boundary-agreement (P/R/F1 vs teacher) — `distill_leanchunk.py`
- [x] Dense + hybrid retrieval — `run_retrievers.py` (chunk once, all 3 retrievers)
- [x] Downstream answer quality (EM/F1) with a fixed local generator — `run_generation.py`
- [ ] Cross-domain generalisation (train on one dataset, evaluate on held-out domains)
- [ ] Add faithfulness (LLM-judge) to the downstream eval
- [ ] Scale caps up for the full study; add a tabular dataset; significance tests / CIs
