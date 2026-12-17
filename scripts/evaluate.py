"""Scores BM25 and trained encoders.

python scripts/evaluate.py --models runs/late runs/single --out results/scores.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from colbert import CompressedIndex, Encoder, Index, maxsim
from colbert.bm25 import BM25
from colbert.data import load_beir, load_marco_rerank
from colbert.metrics import ndcg, recall, reciprocal_rank

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", required=True)
p.add_argument("--datasets", nargs="+", default=["scifact", "nfcorpus", "scidocs", "arguana", "fiqa"])
p.add_argument("--marco-queries", type=int, default=1000)
p.add_argument("--out", required=True)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()
rows = []


def add(**row):
    rows.append(row)
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(dict(device=torch.cuda.get_device_name() if args.device == "cuda" else "cpu", rows=rows), indent=1))


def score(find, doc_ids, queries, judged, **info):
    """find(query id) returns document numbers, best first."""
    n, r, spent = [], [], []
    for q in queries:
        start = time.perf_counter()
        found = find(q)
        spent.append(time.perf_counter() - start)
        ranked = [doc_ids[i] for i in found if doc_ids[i] != q][:100]  # in ArguAna the query is itself a document
        n.append(ndcg(ranked, judged[q]))
        r.append(recall(ranked, judged[q]))
    add(**info, ndcg10=float(np.mean(n)), recall100=float(np.mean(r)), milliseconds=float(np.median(spent) * 1e3),
        queries=len(n))


models = {}
for path in args.models:
    m = Encoder.load(path, args.device)
    models[m.kind] = m
beir = {name: load_beir(name) for name in args.datasets}
for name, (ids, texts, queries, judged) in beir.items():
    bm25 = BM25(texts)
    score(lambda q: bm25.search(queries[q], 101)[1], ids, queries, judged, method="bm25", dataset=name)
for kind, m in models.items():
    m.doc_length = 300  # as in BEIR
    for name, (ids, texts, queries, judged) in beir.items():
        start = time.time()
        docs = m.embed(texts, query=False)
        seconds = time.time() - start
        asked = dict(zip(queries, m.embed(list(queries.values()), query=True)))
        index = Index(docs)
        score(lambda q: index.search(asked[q], 101)[1].tolist(), ids, queries, judged, method=kind, dataset=name,
              megabytes=index.bytes / 1e6, documents=len(ids), documents_per_second=len(ids) / seconds)
        del index
        if kind == "late":
            for bits in (2, 1):
                small = CompressedIndex(docs, bits)
                for probes in (2, 4, 8) if bits == 2 else (4,):
                    score(lambda q: small.search(asked[q], 101, probes)[1].tolist(), ids, queries, judged,
                          method=f"late, {bits} bits", probes=probes, dataset=name, megabytes=small.bytes / 1e6)
                del small
        del docs
        torch.cuda.empty_cache()

if args.marco_queries:
    jobs = load_marco_rerank(args.marco_queries)
    for kind, m in models.items():
        m.doc_length, ranks, start = 180, [], time.time()
        for query, ids, passages, judged in jobs:
            if not ids:
                ranks.append(0.0)
                continue
            q, d = m.embed([query], query=True)[0], m.embed(passages, query=False)
            lengths = torch.tensor([len(x) for x in d], device=args.device)
            keep = torch.arange(int(lengths.max()), device=args.device) < lengths[:, None]
            scores = maxsim(q[None].float(), torch.nn.utils.rnn.pad_sequence(d, batch_first=True).float(), keep)[0]
            ranks.append(reciprocal_rank([ids[i] for i in scores.argsort(descending=True).tolist()], judged))
        add(method=kind, dataset="msmarco re-ranking", mrr10=float(np.mean(ranks)),
            standard_error=float(np.std(ranks) / len(ranks) ** 0.5), queries=len(ranks), minutes=(time.time() - start) / 60)
