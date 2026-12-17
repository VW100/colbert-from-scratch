"""BM25, the classic word-matching baseline, with the settings used by BEIR (k1 = 0.9, b = 0.4)."""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

# Lucene's English stop words
STOP = frozenset("a an and are as at be but by for if in into is it no not of on or such that the their then there these "
                 "they this to was will with".split())


@lru_cache(maxsize=1)
def _stemmer():
    from nltk.stem import PorterStemmer

    return lru_cache(maxsize=500_000)(PorterStemmer().stem)


def words(text: str) -> list[str]:
    stem = _stemmer()
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, texts, k1=0.9, b=0.4):
        postings, lengths = defaultdict(list), []
        for i, text in enumerate(texts):
            counts = Counter(words(text))
            lengths.append(sum(counts.values()))
            for w, n in counts.items():
                postings[w].append((i, n))
        lengths = np.array(lengths, np.float32)
        self.count, norm, self.postings = len(texts), k1 * (1 - b + b * lengths / lengths.mean()), {}
        for w, pairs in postings.items():
            docs, n = np.array(pairs).T
            rarity = math.log(1 + (self.count - len(docs) + 0.5) / (len(docs) + 0.5))
            self.postings[w] = docs, (rarity * n / (n + norm[docs])).astype(np.float32)

    def search(self, query: str, k=100):
        scores = np.zeros(self.count, np.float32)
        for w in words(query):
            if w in self.postings:
                docs, value = self.postings[w]
                scores[docs] += value
        best = np.argsort(-scores, kind="stable")[:k]
        return scores[best], best
