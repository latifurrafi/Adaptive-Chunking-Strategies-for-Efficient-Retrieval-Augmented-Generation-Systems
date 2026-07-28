# -*- coding: utf-8 -*-
"""
Download tractable subsets of the chunking-benchmark datasets named in the
research plan (Adaptive Chunking for Efficient RAG, section 6.1) and normalise
them into a uniform layout under Datasets/<name>/:

    documents.jsonl   {"doc_id","title","text"}        # the texts to CHUNK
    queries.jsonl     {"qid","question","answers",[...],"gold_doc_ids":[...]}
    qrels.tsv         qid<TAB>doc_id<TAB>score          # retrieval datasets only
    meta.json         counts + source + notes

Re-runnable: each dataset is best-effort and isolated; failures don't abort the rest.
"""
import os, sys, json, io, re, hashlib, tarfile, zipfile, urllib.request, traceback, time

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(BASE, "Datasets")
os.makedirs(ROOT, exist_ok=True)

# ---- global subset caps (raise later for the full study) ----
QUERY_CAP        = 1000   # max queries per dataset
HOTPOT_CAP       = 1000
MSMARCO_CAP      = 800
NARRATIVE_DOCS   = 30     # full stories are long; a few dozen is plenty to chunk
QUALITY_DOCS     = 60
CUAD_CONTRACTS   = 25

SUMMARY = []

def log(*a):
    print(*a, flush=True)

def slug(s, n=80):
    s = re.sub(r"\s+", "_", (s or "").strip())
    s = re.sub(r"[^A-Za-z0-9_.-]", "", s)
    return s[:n] or hashlib.md5((s or "x").encode()).hexdigest()[:10]

def hid(s, n=12):
    return hashlib.md5((s or "").encode("utf-8")).hexdigest()[:n]

def outdir(name):
    d = os.path.join(ROOT, name); os.makedirs(d, exist_ok=True); return d

def write_jsonl(path, rows):
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    return n

def finish(name, d, ndocs, nqueries, source, notes=""):
    meta = {"name": name, "documents": ndocs, "queries": nqueries,
            "source": source, "notes": notes}
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    SUMMARY.append((name, ndocs, nqueries, "OK"))
    log(f"  -> {name}: {ndocs} docs, {nqueries} queries  [OK]")

def fail(name, e):
    SUMMARY.append((name, 0, 0, f"FAIL: {str(e).splitlines()[0][:60]}"))
    log(f"  -> {name}: FAILED: {e}")

def stream(path, cfg=None, split=None):
    from datasets import load_dataset
    if split:
        return load_dataset(path, cfg, split=split, streaming=True)
    dd = load_dataset(path, cfg, streaming=True)
    return dd[list(dd.keys())[0]]

# ============================================================ BEIR (retrieval)
def get_beir(name, repo, qrels_repo, qrels_split):
    log(f"[{name}] downloading (BEIR) ...")
    try:
        d = outdir(name)
        # queries text map (small enough to hold)
        qtext = {}
        for r in stream(repo, "queries", "queries"):
            qtext[str(r["_id"])] = r.get("text", "")
        # qrels -> per qid list of (doc, score)
        gold = {}
        for r in stream(qrels_repo, split=qrels_split):
            qid = str(r["query-id"]); did = str(r["corpus-id"])
            gold.setdefault(qid, []).append((did, int(r["score"])))
        sel_qids = [q for q in gold if q in qtext][:QUERY_CAP]
        sel_set = set(sel_qids)
        needed_docs = {d2 for q in sel_qids for d2, _ in gold[q]}
        # corpus (full) -> documents.jsonl
        def docs():
            for r in stream(repo, "corpus", "corpus"):
                yield {"doc_id": str(r["_id"]), "title": r.get("title", ""),
                       "text": r.get("text", "")}
        ndocs = write_jsonl(os.path.join(d, "documents.jsonl"), docs())
        # queries
        qrows = ({"qid": q, "question": qtext[q], "answers": [],
                  "gold_doc_ids": [dd for dd, sc in gold[q] if sc > 0]} for q in sel_qids)
        nq = write_jsonl(os.path.join(d, "queries.jsonl"), qrows)
        with open(os.path.join(d, "qrels.tsv"), "w") as f:
            for q in sel_qids:
                for dd, sc in gold[q]:
                    f.write(f"{q}\t{dd}\t{sc}\n")
        finish(name, d, ndocs, nq, f"HF:{repo} + {qrels_repo}",
               f"Full corpus; {nq} queries (subset of {qrels_split} qrels).")
    except Exception as e:
        traceback.print_exc(); fail(name, e)

# ============================================================ HotpotQA
def get_hotpot():
    name = "hotpotqa"; log(f"[{name}] downloading (multi-hop, distractor/val) ...")
    try:
        d = outdir(name); docs = {}; queries = []
        for i, row in enumerate(stream("hotpotqa/hotpot_qa", "distractor", "validation")):
            if i >= HOTPOT_CAP: break
            ctx = row["context"]
            # parquet form: {'title':[...], 'sentences':[[...],...]}
            titles = ctx["title"]; sents = ctx["sentences"]
            for t, sl in zip(titles, sents):
                did = slug(t)
                docs[did] = {"doc_id": did, "title": t, "text": " ".join(sl)}
            sf = row["supporting_facts"]
            gold = sorted({slug(t) for t in sf["title"]})
            queries.append({"qid": str(row["id"]), "question": row["question"],
                            "answers": [row["answer"]], "gold_doc_ids": gold})
        ndocs = write_jsonl(os.path.join(d, "documents.jsonl"), docs.values())
        nq = write_jsonl(os.path.join(d, "queries.jsonl"), queries)
        finish(name, d, ndocs, nq, "HF:hotpotqa/hotpot_qa (distractor)",
               "Each query carries its 10 context paragraphs (2 gold via supporting_facts).")
    except Exception as e:
        traceback.print_exc(); fail(name, e)

# ============================================================ MS MARCO
def get_msmarco():
    name = "msmarco"; log(f"[{name}] downloading (web passages, v2.1/val) ...")
    try:
        d = outdir(name); docs = {}; queries = []
        for i, row in enumerate(stream("microsoft/ms_marco", "v2.1", "validation")):
            if i >= MSMARCO_CAP: break
            p = row["passages"]; texts = p["passage_text"]; sel = p["is_selected"]
            gold = []
            for j, txt in enumerate(texts):
                did = f"{row['query_id']}_{j}"
                docs[did] = {"doc_id": did, "title": "", "text": txt}
                if sel[j] == 1: gold.append(did)
            queries.append({"qid": str(row["query_id"]), "question": row["query"],
                            "answers": list(row.get("answers", [])), "gold_doc_ids": gold})
        ndocs = write_jsonl(os.path.join(d, "documents.jsonl"), docs.values())
        nq = write_jsonl(os.path.join(d, "queries.jsonl"), queries)
        finish(name, d, ndocs, nq, "HF:microsoft/ms_marco (v2.1)",
               "Passages bundled per query; gold = is_selected==1.")
    except Exception as e:
        traceback.print_exc(); fail(name, e)

# ============================================================ TriviaQA / NQ (queries only)
def get_qa_only(name, path, cfg, split, qfield, afield):
    log(f"[{name}] downloading (open-domain QA, queries+answers) ...")
    try:
        d = outdir(name); queries = []
        for i, row in enumerate(stream(path, cfg, split)):
            if i >= QUERY_CAP: break
            if afield == "trivia":
                ans = row["answer"]
                answers = list(dict.fromkeys([ans.get("value", "")] + list(ans.get("aliases", []))))
                qid = str(row.get("question_id", i)); q = row["question"]
            else:
                answers = list(row["answer"]); qid = str(i); q = row["question"]
            queries.append({"qid": qid, "question": q,
                            "answers": [a for a in answers if a], "gold_doc_ids": []})
        nq = write_jsonl(os.path.join(d, "queries.jsonl"), queries)
        write_jsonl(os.path.join(d, "documents.jsonl"), [])
        finish(name, d, 0, nq, f"HF:{path}",
               "Queries+answers only (no corpus in this config); attach Wikipedia later to chunk.")
    except Exception as e:
        traceback.print_exc(); fail(name, e)

# ============================================================ NarrativeQA (long)
def get_narrativeqa():
    name = "narrativeqa"; log(f"[{name}] downloading (long narratives/val) ...")
    try:
        d = outdir(name); docs = {}; queries = []
        for row in stream("deepmind/narrativeqa", split="validation"):
            doc = row["document"]; did = str(doc.get("id") or hid(doc.get("text", "")))
            if did not in docs:
                if len(docs) >= NARRATIVE_DOCS:
                    continue
                summ = doc.get("summary") or {}
                title = (summ.get("title") if isinstance(summ, dict) else "") or did
                docs[did] = {"doc_id": did, "title": title, "text": doc.get("text", "")}
            q = row["question"]; qtext = q["text"] if isinstance(q, dict) else q
            answers = [a["text"] if isinstance(a, dict) else a for a in row["answers"]]
            queries.append({"qid": f"{did}_{len(queries)}", "question": qtext,
                            "answers": answers, "gold_doc_ids": [did]})
            if len(queries) >= QUERY_CAP and len(docs) >= NARRATIVE_DOCS:
                break
        ndocs = write_jsonl(os.path.join(d, "documents.jsonl"), docs.values())
        nq = write_jsonl(os.path.join(d, "queries.jsonl"), queries)
        finish(name, d, ndocs, nq, "HF:deepmind/narrativeqa",
               f"Full-text stories (long); capped to {NARRATIVE_DOCS} documents.")
    except Exception as e:
        traceback.print_exc(); fail(name, e)

# ============================================================ QuALITY (long MC)
def get_quality():
    name = "quality"; log(f"[{name}] downloading (long-doc MC QA/val) ...")
    try:
        d = outdir(name); docs = {}; queries = []
        for row in stream("emozilla/quality", split="validation"):
            art = row.get("article", "");  did = hid(art[:200])
            if did not in docs:
                if len(docs) >= QUALITY_DOCS:
                    continue
                docs[did] = {"doc_id": did, "title": "", "text": art}
            opts = row.get("options") or []
            ans_idx = row.get("answer")
            answers = []
            if isinstance(ans_idx, int) and 1 <= ans_idx <= len(opts):
                answers = [opts[ans_idx - 1]]
            queries.append({"qid": f"{did}_{len(queries)}", "question": row["question"],
                            "answers": answers, "gold_doc_ids": [did], "options": opts})
            if len(queries) >= QUERY_CAP and len(docs) >= QUALITY_DOCS:
                break
        ndocs = write_jsonl(os.path.join(d, "documents.jsonl"), docs.values())
        nq = write_jsonl(os.path.join(d, "queries.jsonl"), queries)
        finish(name, d, ndocs, nq, "HF:emozilla/quality",
               f"Long articles; capped to {QUALITY_DOCS} documents.")
    except Exception as e:
        traceback.print_exc(); fail(name, e)

# ============================================================ QASPER (direct)
def get_qasper():
    name = "qasper"; log(f"[{name}] downloading (scientific papers, direct) ...")
    try:
        d = outdir(name)
        url = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
        raw = urllib.request.urlopen(url, timeout=120).read()
        tf = tarfile.open(fileobj=io.BytesIO(raw))
        member = [m for m in tf.getmembers() if m.name.endswith("dev-v0.3.json")][0]
        data = json.load(tf.extractfile(member))
        docs = {}; queries = []
        for pid, paper in data.items():
            parts = [paper.get("title", ""), paper.get("abstract", "")]
            for sec in paper.get("full_text", []):
                parts.append(sec.get("section_name") or "")
                parts.extend(sec.get("paragraphs", []))
            docs[pid] = {"doc_id": pid, "title": paper.get("title", ""),
                         "text": "\n".join(p for p in parts if p)}
            for qa in paper.get("qas", []):
                ans = []
                for a in qa.get("answers", []):
                    ai = a.get("answer", {})
                    if ai.get("free_form_answer"): ans.append(ai["free_form_answer"])
                    elif ai.get("extractive_spans"): ans.append(" ".join(ai["extractive_spans"]))
                    elif ai.get("yes_no") is not None: ans.append("Yes" if ai["yes_no"] else "No")
                queries.append({"qid": qa.get("question_id", hid(qa["question"])),
                                "question": qa["question"], "answers": ans, "gold_doc_ids": [pid]})
        ndocs = write_jsonl(os.path.join(d, "documents.jsonl"), docs.values())
        nq = write_jsonl(os.path.join(d, "queries.jsonl"), queries)
        finish(name, d, ndocs, nq, "AllenAI S3 (qasper-dev-v0.3)",
               "Full scientific papers reconstructed from full_text sections.")
    except Exception as e:
        traceback.print_exc(); fail(name, e)

# ============================================================ CUAD (direct, best-effort)
def get_cuad():
    name = "cuad"; log(f"[{name}] downloading (legal contracts, direct) ...")
    try:
        d = outdir(name)
        url = "https://github.com/TheAtticusProject/cuad/raw/main/data.zip"
        raw = urllib.request.urlopen(url, timeout=180).read()
        zf = zipfile.ZipFile(io.BytesIO(raw))
        jn = [n for n in zf.namelist() if n.endswith("CUAD_v1.json")]
        if not jn:
            jn = [n for n in zf.namelist() if n.endswith(".json")]
        data = json.load(zf.open(jn[0]))
        docs = {}; queries = []
        for art in data["data"][:CUAD_CONTRACTS]:
            title = art.get("title", hid(str(art)))
            did = slug(title)
            ctx_parts = []
            for para in art["paragraphs"]:
                ctx_parts.append(para["context"])
                for qa in para["qas"]:
                    answers = [a["text"] for a in qa.get("answers", [])]
                    if not answers and qa.get("is_impossible"):
                        answers = []
                    queries.append({"qid": qa["id"], "question": qa["question"],
                                    "answers": answers, "gold_doc_ids": [did]})
            docs[did] = {"doc_id": did, "title": title, "text": "\n".join(ctx_parts)}
        ndocs = write_jsonl(os.path.join(d, "documents.jsonl"), docs.values())
        nq = write_jsonl(os.path.join(d, "queries.jsonl"), queries)
        finish(name, d, ndocs, nq, "TheAtticusProject/cuad (data.zip)",
               f"Full contracts (long); capped to {CUAD_CONTRACTS} contracts.")
    except Exception as e:
        traceback.print_exc(); fail(name, e)

# ============================================================ main
def main():
    t0 = time.time()
    get_beir("scifact", "BeIR/scifact", "BeIR/scifact-qrels", "test")
    get_beir("fiqa",    "BeIR/fiqa",    "BeIR/fiqa-qrels",    "test")
    get_hotpot()
    get_msmarco()
    get_qa_only("triviaqa", "mandarjoshi/trivia_qa", "rc.nocontext", "validation", "question", "trivia")
    get_qa_only("nq_open",  "google-research-datasets/nq_open", None, "validation", "question", "nq")
    get_narrativeqa()
    get_quality()
    get_qasper()
    get_cuad()

    log("\n" + "=" * 64)
    log(f"{'dataset':14s} {'docs':>8s} {'queries':>8s}  status")
    log("-" * 64)
    for n, nd, nq, st in SUMMARY:
        log(f"{n:14s} {nd:8d} {nq:8d}  {st}")
    log("=" * 64)
    log(f"done in {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()
