"""Ranking metrics, defined as in trec_eval. `ranked` is a list of ids and `relevant` maps id to grade."""
import math


def ndcg(ranked, relevant, k=10):
    """How close the top k is to the ideal order. 1 is perfect."""
    gain = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(relevant.values(), reverse=True)[:k]))
    return gain / ideal if ideal else 0.0


def recall(ranked, relevant, k=100):
    """Share of the relevant documents found in the top k."""
    good = {d for d, g in relevant.items() if g > 0}
    return len(good & set(ranked[:k])) / len(good)


def reciprocal_rank(ranked, relevant, k=10):
    """1 / position of the first relevant result, or 0 if it is not in the top k."""
    return next((1 / (i + 1) for i, d in enumerate(ranked[:k]) if relevant.get(d, 0) > 0), 0.0)
