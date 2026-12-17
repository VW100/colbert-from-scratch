"""Downloads: MS MARCO for training and re-ranking, and BEIR for testing on other subjects."""
from __future__ import annotations

import csv
import io
import json
import random
import tarfile
import urllib.request
import zipfile
from pathlib import Path

BEIR = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
MARCO = "https://msmarco.z22.web.core.windows.net/msmarcoranking/"
TRIPLES = "https://huggingface.co/datasets/sentence-transformers/msmarco-bm25/resolve/main/triplet-50/train-{:05d}-of-00018.parquet"


def _fetch(url, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    return path


def load_beir(name: str, folder="data"):
    """Returns document ids, document texts, {query id: text} and {query id: {document id: grade}}."""
    with zipfile.ZipFile(_fetch(BEIR.format(name), Path(folder) / f"{name}.zip")) as z:
        corpus = [json.loads(line) for line in z.read(f"{name}/corpus.jsonl").decode().splitlines()]
        queries = {q["_id"]: q["text"] for q in map(json.loads, z.read(f"{name}/queries.jsonl").decode().splitlines())}
        judged = {}
        for row in csv.DictReader(io.StringIO(z.read(f"{name}/qrels/test.tsv").decode()), delimiter="\t"):
            judged.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    judged = {q: d for q, d in judged.items() if any(g > 0 for g in d.values())}
    return ([d["_id"] for d in corpus], [f"{d.get('title', '')} {d['text']}".strip() for d in corpus],
            {q: queries[q] for q in judged}, judged)


def load_marco_rerank(count=1000, folder="data", seed=0):
    """A random part of the official re-ranking task: each query with the 1,000 passages BM25 found for it.

    Returns a list of (query, passage ids, passages, {relevant id: 1}).
    """
    judged = {}
    for line in _fetch(MARCO + "qrels.dev.small.tsv", Path(folder) / "qrels.tsv").read_text().splitlines():
        q, _, p, _ = line.split("\t")
        judged.setdefault(q, {})[p] = 1
    chosen = set(random.Random(seed).sample(sorted(judged), count))
    found = {q: ["", [], []] for q in chosen}
    with tarfile.open(_fetch(MARCO + "top1000.dev.tar.gz", Path(folder) / "top1000.tar.gz")) as t:
        member = next(m for m in t if m.isfile())
        for line in io.TextIOWrapper(t.extractfile(member), encoding="utf8"):
            q, p, query, passage = line.rstrip("\n").split("\t")
            if q in found:
                found[q][0] = query
                found[q][1].append(p)
                found[q][2].append(passage)
    # Queries for which BM25 found nothing still count, with a score of zero.
    return [(*found[q], judged[q]) for q in sorted(chosen)]


def load_triples(shards=range(18), negatives=3, folder="data", seed=0):
    """(query, relevant passage, passage that only looks relevant) rows.

    The files have one row per query with 50 passages that BM25 ranks highly but nobody marked as
    relevant. A few of those are drawn per query, so a query comes back with a different one.
    """
    import pyarrow.parquet as pq

    rng, rows = random.Random(seed), []
    for s in shards:
        picked = [f"negative_{i}" for i in rng.sample(range(1, 51), negatives)]
        table = pq.read_table(_fetch(TRIPLES.format(s), Path(folder) / f"triples_{s}.parquet"),
                              columns=["query", "positive", *picked])
        queries, positives = table["query"].to_pylist(), table["positive"].to_pylist()
        for name in picked:
            rows += [r for r in zip(queries, positives, table[name].to_pylist()) if all(r)]
    rng.shuffle(rows)
    return rows
