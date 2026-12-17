"""Retrieval lab: what happens to a document, and how BM25, vectors and hybrid search find chunks.

Uses the same parse and chunk settings as doc_qa_agent/app.py on sample_doc.txt, then shows:

    1  INGEST    the 4 chunks, and the record InMemoryVectorStore keeps for each one
    2  BM25      a from-scratch BM25 score, word by word, for one question
    3  KNOBS     what k1 (term saturation) and b (length normalisation) do to one word's score
    4  SQLITE    retrieval with no vectors at all: exact lookup, LIKE, and SQLite FTS5's built-in bm25()
    5  COMPARE   keyword (BM25) vs vector (cosine) vs hybrid (RRF) on seven questions, with recall@3 and MRR

Offline by default (no API key, no network). Step 5 then uses cosine scores RECORDED from a real run of
Azure OpenAI text-embedding-3-small. Add --azure to recompute them live with the embedding deployment in
doc_qa_agent/.env, through the same InMemoryVectorStore the app uses.

Usage (from anywhere):
    python doc_qa_agent/labs/retrieval_lab.py
    python doc_qa_agent/labs/retrieval_lab.py --azure
"""
import math
import os
import re
import sqlite3
import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DOC = APP_DIR / "sample_doc.txt"
K1, B, RRF_K, TOP = 1.2, 0.75, 60, 3  # BM25 defaults in Lucene/Elasticsearch/Azure AI Search, RRF k, app.py's k

QUESTIONS = {  # question -> chunk that holds the answer (None = not in the document)
    "How many paid sick days do employees get?": 2,
    "I feel ill, can I stay home?": 2,
    "When is payday?": 3,
    "Who do I email about payroll?": 4,
    "Can I wear sneakers at work?": 2,
    "What should I do if the espresso machine breaks?": 3,
    "Who is the CEO?": None,
}
# Cosine similarity of each question to chunks 1-4, recorded with text-embedding-3-small (1536 numbers per vector).
RECORDED_COSINE = {
    "How many paid sick days do employees get?": [0.23693, 0.48708, 0.27634, 0.15033],
    "I feel ill, can I stay home?": [0.14077, 0.24329, 0.15239, 0.13055],
    "When is payday?": [0.24909, 0.25954, 0.32956, 0.29113],
    "Who do I email about payroll?": [0.23834, 0.23325, 0.33035, 0.56253],
    "Can I wear sneakers at work?": [0.22059, 0.32903, 0.22183, 0.21134],
    "What should I do if the espresso machine breaks?": [0.24372, 0.17617, 0.44110, 0.25583],
    "Who is the CEO?": [0.16861, 0.21986, 0.15883, 0.31689],
}


def words(text):
    """The tokenizer: lowercase runs of letters and digits ("doctor's" -> doctor, s)."""
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25(query, texts, idf_kind="lucene"):
    """Score every text against the query. Returns (total per text, per-word rows, average length)."""
    docs = [words(t) for t in texts]
    n_docs, avgdl = len(docs), sum(map(len, docs)) / len(docs)
    totals, rows = [0.0] * n_docs, []
    for w in dict.fromkeys(words(query)):  # each distinct query word once
        n = sum(w in d for d in docs)
        if idf_kind == "lucene":
            idf = math.log(1 + (n_docs - n + 0.5) / (n + 0.5))
        else:  # SQLite FTS5: classic Okapi IDF, floored at a tiny positive number
            idf = math.log((n_docs - n + 0.5) / (n + 0.5))
            idf = idf if idf > 0 else 1e-6
        parts = []
        for i, d in enumerate(docs):
            tf = d.count(w)
            score = idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * len(d) / avgdl))
            totals[i] += score
            parts.append((tf, score))
        rows.append((w, n, idf, parts))
    return totals, rows, avgdl


def top(scores, keep=lambda s: True):
    """1-based chunk numbers, best first, at most TOP of them."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    return [i + 1 for i in order if keep(scores[i])][:TOP]


def rrf(*ranked_lists):
    """Reciprocal Rank Fusion: each list adds 1 / (k + rank) to every chunk it contains."""
    fused = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, 1):
            fused[chunk] = fused.get(chunk, 0.0) + 1 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda kv: -kv[1])[:TOP]


def sections(text):
    """(heading, body) pairs: a paragraph whose first line is a heading."""
    out = []
    for para in text.split("\n\n"):
        lines = para.strip().splitlines()
        if len(lines) > 1:
            out.append((lines[0], " ".join(lines[1:])))
    return out


def live_cosine(chunks):
    """Embed the chunks and questions with the real deployment, using the app's InMemoryVectorStore."""
    from dotenv import load_dotenv
    from langchain_openai import OpenAIEmbeddings

    load_dotenv(APP_DIR / ".env")
    embeddings = OpenAIEmbeddings(
        model=os.environ["AZURE_OPENAI_EMBEDDING_DEPLOYMENT"],
        base_url=os.environ["AZURE_OPENAI_BASE_URL"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
    )
    ids = [f"chunk-{i}" for i in range(1, len(chunks) + 1)]
    store = InMemoryVectorStore(embeddings)
    store.add_documents(chunks, ids=ids)
    scores = {}
    for q in QUESTIONS:
        by_id = {doc.id: s for doc, s in store.similarity_search_with_score(q, k=len(chunks))}
        scores[q] = [by_id[i] for i in ids]
    return scores, len(store.store[ids[0]]["vector"])


def main():
    live = "--azure" in sys.argv[1:]
    text = SAMPLE_DOC.read_text(encoding="utf-8")

    # 1. INGEST, exactly like app.py: parse (a .txt is one Document), split 500/100, store
    pages = [Document(page_content=text)]
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100).split_documents(pages)
    texts = [c.page_content for c in chunks]
    print(f"1  INGEST  {SAMPLE_DOC.name}: {len(text)} characters -> 1 Document -> {len(chunks)} chunks")
    for i, t in enumerate(texts, 1):
        heads = [h for h, _ in sections(t)]
        print(f"   chunk {i}: {len(t):>3} chars, {len(words(t)):>2} words | {', '.join(heads)}")
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=1536))
    store.add_documents(chunks, ids=[f"chunk-{i}" for i in range(1, len(chunks) + 1)])
    record = store.store["chunk-2"]
    print(f"   one stored record: keys {list(record)}, vector = {len(record['vector'])} numbers"
          f" (fake ones here), {len(record['vector']) * 4:,} bytes as float32")

    # 2. BM25 from scratch, word by word
    q = "How many paid sick days do employees get?"
    totals, rows, avgdl = bm25(q, texts)
    print(f'\n2  BM25    "{q}"')
    print(f"   N={len(texts)} chunks, avgdl={avgdl:.1f} words, k1={K1}, b={B}, IDF = ln(1 + (N - n + 0.5) / (n + 0.5))")
    print(f"   {'word':<10}{'n':>3}{'IDF':>8}{'tf in chunk 2':>15}{'adds':>8}")
    for w, n, idf, parts in rows:
        tf, score = parts[1]
        print(f"   {w:<10}{n:>3}{idf:>8.3f}{tf:>15}{score:>8.3f}")
    print("   total:    " + "   ".join(f"chunk {i} = {s:.3f}" for i, s in enumerate(totals, 1)))

    # 3. The two knobs, on one matching word (IDF left out)
    print("\n3  KNOBS   one matching word, IDF left out")
    tfs = (1, 2, 3, 5, 10, 100)
    print("   k1 saturates repeats: tf*(k1+1)/(tf+k1) on an average-length chunk")
    print("      tf =     " + "".join(f"{tf:>7}" for tf in tfs))
    for k1 in (0.0, 1.2, 3.0):
        print(f"      k1 = {k1:<4}" + "".join(f"{tf * (k1 + 1) / (tf + k1):>7.2f}" for tf in tfs))
    ratios = (0.5, 1, 2, 4)
    print("   b punishes long chunks: tf = 1, k1 = 1.2, chunk length / average length =")
    print("      ratio =  " + "".join(f"{r:>7}" for r in ratios))
    for b in (0.0, 0.75, 1.0):
        print(f"      b = {b:<5}" + "".join(f"{(K1 + 1) / (1 + K1 * (1 - b + b * r)):>7.2f}" for r in ratios))

    # 4. Retrieval with no vectors: the handbook as rows in SQLite
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE sections(name TEXT PRIMARY KEY, body TEXT)")
    db.executemany("INSERT INTO sections VALUES (?, ?)", sections(text))
    print("\n4  SQLITE  the handbook as rows in a database, no model involved")
    sql = "SELECT body FROM sections WHERE name = 'Contact'"
    print(f"   exact lookup : {sql}\n                  -> {db.execute(sql).fetchone()[0]}")
    sql = "SELECT name FROM sections WHERE body LIKE '%sick%'"
    print(f"   pattern      : {sql}\n                  -> {[r[0] for r in db.execute(sql)]}")
    db.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(body)")
    db.executemany("INSERT INTO chunks_fts(rowid, body) VALUES (?, ?)", list(enumerate(texts, 1)))
    match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words(q)))
    sql = "SELECT rowid, bm25(chunks_fts) FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts)"
    hits = db.execute(sql, (match,)).fetchall()
    print(f"   ranked (FTS5): ... WHERE chunks_fts MATCH '{match[:30]}...' ORDER BY bm25(chunks_fts)")
    print("                  -> " + "   ".join(f"chunk {r} = {s:.6f}" for r, s in hits))
    ours, _, _ = bm25(q, texts, idf_kind="sqlite")
    same = all(math.isclose(-s, ours[r - 1], rel_tol=1e-9, abs_tol=1e-12) for r, s in hits)
    print(f"   step 2's formula with FTS5's IDF, ln((N - n + 0.5) / (n + 0.5)) floored at 1e-6, gives the same"
          f" numbers (sign flipped): {same}")

    # 5. Keyword vs vector vs hybrid
    if live:
        cosine, dims = live_cosine(chunks)
        source = f"computed live just now, {dims} numbers per vector"
    else:
        cosine, source = RECORDED_COSINE, "recorded from text-embedding-3-small; add --azure to recompute"
    print(f"\n5  COMPARE top {TOP} chunks per method. Vector scores: {source}")
    right = {"BM25": 0, "vector": 0, "hybrid": 0}
    recip = {name: 0.0 for name in right}
    found = {name: 0 for name in right}
    asked = {name: 0 for name in right}
    for q, answer in QUESTIONS.items():
        kw_scores = bm25(q, texts)[0]
        kw = top(kw_scores, keep=lambda s: s > 0)
        vec_scores = cosine.get(q)  # None for a question you added without --azure
        vec = top(vec_scores) if vec_scores else []
        fused = rrf(kw, vec)
        where = f"answer in chunk {answer}" if answer else "answer is NOT in the document"
        print(f'   "{q}"  ({where})')
        results = {
            "BM25": (kw, [kw_scores[c - 1] for c in kw], "score", 2,
                     "no chunk shares a word with the question"),
            "vector": (vec, [vec_scores[c - 1] for c in vec], "cosine", 3,
                       "no recorded score: run with --azure"),
            "hybrid": ([c for c, _ in fused], [s for _, s in fused], "RRF", 4, "nothing to fuse"),
        }
        for name, (ranked, scores, label, places, empty) in results.items():
            if ranked:
                line = f"{' > '.join(map(str, ranked)):<11} {label:<7}" + " ".join(f"{s:.{places}f}" for s in scores)
            else:
                line = empty
            mark = ""
            if answer and name == "vector" and vec_scores is None:
                mark = "(not scored)"
            elif answer:
                asked[name] += 1
                ok = bool(ranked) and ranked[0] == answer
                tied = (not ok and answer in ranked and len(scores) > 1
                        and math.isclose(scores[0], scores[ranked.index(answer)]))
                right[name] += ok
                if answer in ranked:
                    recip[name] += 1 / (ranked.index(answer) + 1)
                    found[name] += 1
                mark = "ok" if ok else f"TIE with chunk {answer}" if tied else "MISS"
            print(f"      {name:<7} {line:<44} {mark}".rstrip())
    print(f"   top-1 right on the {max(asked.values())} answerable questions: "
          + " | ".join(f"{name} {right[name]}/{asked[name]}" for name in right))
    print(f"   recall@{TOP} (answer anywhere in the top {TOP}):    "
          + " | ".join(f"{name} {found[name]}/{asked[name]}" for name in right))
    print("   MRR (mean of 1/rank of the answer, 0 if missing): "
          + " | ".join(f"{name} {recip[name] / max(asked[name], 1):.3f}" for name in right))


if __name__ == "__main__":
    main()
