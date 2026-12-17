"""Searching a collection: exactly, or through a compressed index like the one in ColBERTv2."""
from __future__ import annotations

import math

import torch


def _by_document(similarity, owner, count):
    """similarity: (q, tokens). Best match of each query vector in each document, added up."""
    best = torch.full((len(similarity), count), -torch.inf, device=similarity.device, dtype=similarity.dtype)
    return best.scatter_reduce_(1, owner.expand(len(similarity), -1), similarity, "amax").sum(0)


class Index:
    """Keeps every vector in half precision and compares a query with all of them."""

    def __init__(self, vectors: list[torch.Tensor]):
        self.lengths = torch.tensor([len(v) for v in vectors], device=vectors[0].device)
        self.vectors = torch.cat(vectors)
        self.owner = torch.repeat_interleave(self.lengths)

    @property
    def bytes(self) -> int:
        return self.vectors.numel() * self.vectors.element_size()

    def search(self, query, k=100):
        """Returns (scores, document numbers), best first."""
        scores = _by_document(query.to(self.vectors) @ self.vectors.T, self.owner, len(self.lengths)).float()
        return scores.topk(min(k, len(scores)))


def kmeans(x, count, rounds=8, chunk=32_768, seed=0):
    """Spherical k-means: centres are unit vectors and closeness is the dot product."""
    rng = torch.Generator(x.device).manual_seed(seed)
    centres = x[torch.randperm(len(x), generator=rng, device=x.device)[:count]].float()
    for _ in range(rounds):
        nearest = torch.cat([(part.float() @ centres.T).argmax(1) for part in x.split(chunk)])
        total = torch.zeros_like(centres).index_add_(0, nearest, x.float())
        empty = total.norm(dim=1) == 0
        total[empty] = centres[empty]
        centres = torch.nn.functional.normalize(total, dim=-1)
    return centres


class CompressedIndex:
    """Stores each vector as its nearest centre plus a coarse correction of `bits` bits per number.

    Searching starts from the centres nearest to each query vector and scores only the documents
    found there, after rebuilding their vectors.
    """

    def __init__(self, vectors: list[torch.Tensor], bits=2, centres=None, seed=0):
        assert 8 % bits == 0
        self.bits, device = bits, vectors[0].device
        self.lengths = torch.tensor([len(v) for v in vectors], device=device)
        self.starts = self.lengths.cumsum(0) - self.lengths
        flat = torch.cat(vectors)
        count = min(centres or 2 ** round(math.log2(16 * math.sqrt(len(flat)))), len(flat))
        rng = torch.Generator(device).manual_seed(seed)
        sample = flat[torch.randperm(len(flat), generator=rng, device=device)[:count * 64]]
        self.centres = kmeans(sample, count, seed=seed)
        self.code = self._nearest(flat).int()

        # Cut the corrections into ranges holding equally many values, and use each range's average.
        sample = sample[:32_768]
        rest = (sample.float() - self.centres[self._nearest(sample)]).flatten().sort().values
        levels = 2 ** bits
        self.edges = rest[[len(rest) * i // levels for i in range(1, levels)]]
        self.values = torch.stack([part.mean() for part in rest.tensor_split(levels)])
        self.packed = torch.cat([self._pack(torch.bucketize(part.float() - self.centres[c], self.edges))
                                 for part, c in zip(flat.split(65_536), self.code.split(65_536))])

        # For each centre, the documents that have a vector there.
        owner = torch.repeat_interleave(self.lengths)
        pairs = torch.unique(self.code.long() * len(vectors) + owner)
        self.list_docs = (pairs % len(vectors)).int()
        self.list_starts = torch.searchsorted(pairs // len(vectors), torch.arange(count + 1, device=device))

    def _nearest(self, vectors):
        return torch.cat([(part.float() @ self.centres.T).argmax(1) for part in vectors.split(32_768)])

    def _pack(self, level):
        per_byte = 8 // self.bits
        shifts = torch.arange(per_byte, device=level.device) * self.bits
        return (level.view(len(level), -1, per_byte) << shifts).sum(-1).to(torch.uint8)

    def _rebuild(self, rows):
        per_byte = 8 // self.bits
        shifts = torch.arange(per_byte, device=rows.device) * self.bits
        level = (self.packed[rows].long()[..., None] >> shifts) & (2 ** self.bits - 1)
        return torch.nn.functional.normalize(self.centres[self.code[rows]] + self.values[level].flatten(1), dim=-1)

    @property
    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.packed, self.code, self.centres, self.list_docs))

    def search(self, query, k=100, probes=4):
        query = query.float()
        near = (query @ self.centres.T).topk(min(probes, len(self.centres)), dim=1).indices.unique()
        docs = torch.cat([self.list_docs[a:b] for a, b in zip(self.list_starts[near].tolist(),
                                                              self.list_starts[near + 1].tolist())]).unique().long()
        lengths = self.lengths[docs]
        owner = torch.repeat_interleave(lengths)
        rows = self.starts[docs][owner] + torch.arange(len(owner), device=owner.device) - (lengths.cumsum(0) - lengths)[owner]
        scores = _by_document(query @ self._rebuild(rows).T, owner, len(docs))
        best = scores.topk(min(k, len(docs)))
        return best.values, docs[best.indices]
