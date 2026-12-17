"""ColBERT (Khattab and Zaharia, 2020): one small vector per word piece instead of one per text."""
from __future__ import annotations

import json
import string
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import normalize


class Encoder(nn.Module):
    """BERT followed by a projection to 128 numbers per token.

    kind="late" is ColBERT. kind="single" is the usual alternative, which squeezes a whole text into
    the vector of its first token. It is trained in the same way, to show what late interaction adds.
    """

    def __init__(self, bert, tokenizer, kind="late", dim=128, query_length=32, doc_length=180):
        super().__init__()
        if kind not in ("late", "single"):
            raise ValueError("kind must be late or single")
        self.bert, self.tok, self.kind = bert, tokenizer, kind
        self.query_length, self.doc_length = query_length, doc_length
        self.project = nn.Linear(bert.config.hidden_size, dim, bias=False) if kind == "late" else None
        # BERT reserves some unused word pieces. Two of them tell it whether it reads a query or a document.
        self.query_mark, self.doc_mark = tokenizer.convert_tokens_to_ids(["[unused0]", "[unused1]"])
        skip = {tokenizer.pad_token_id, *tokenizer.convert_tokens_to_ids(list(string.punctuation))}
        self.register_buffer("skip", torch.tensor(sorted(skip - {tokenizer.unk_token_id})), persistent=False)

    @classmethod
    def pretrained(cls, name="bert-base-uncased", **options):
        from transformers import AutoModel, AutoTokenizer

        return cls(AutoModel.from_pretrained(name, attn_implementation="sdpa", add_pooling_layer=False),
                   AutoTokenizer.from_pretrained(name), **options)

    @property
    def device(self):
        return self.skip.device

    def tokenize(self, texts, query: bool):
        """Returns token ids and the attention mask.

        Short queries are filled up with [MASK]. BERT turns these into guesses at what else the query
        could have said, so they act as extra search terms. The paper calls this query augmentation.
        """
        limit = self.query_length if query else self.doc_length
        batch = self.tok(texts, truncation=True, max_length=limit - 1, padding=True, return_tensors="pt")
        ids, mask = batch["input_ids"], batch["attention_mask"]
        mark = torch.full((len(ids), 1), self.query_mark if query else self.doc_mark)
        ids, mask = torch.cat([ids[:, :1], mark, ids[:, 1:]], 1), torch.cat([mask[:, :1], mask], 1)
        if query and self.kind == "late":
            room = self.query_length - ids.shape[1]
            ids = torch.nn.functional.pad(ids, (0, room), value=self.tok.pad_token_id)
            mask = torch.nn.functional.pad(mask, (0, room))
            ids = ids.masked_fill(mask == 0, self.tok.mask_token_id)
        return ids, mask

    def encode(self, ids, mask, query: bool):
        """Returns vectors (batch, tokens, dim) and a mask of the ones that count."""
        hidden = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state
        if self.kind == "single":
            return hidden[:, :1].float(), torch.ones(len(ids), 1, dtype=torch.bool, device=ids.device)
        keep = torch.ones_like(ids, dtype=torch.bool) if query else ~torch.isin(ids, self.skip)
        return normalize(self.project(hidden).float(), dim=-1), keep

    def forward(self, texts, query: bool):
        ids, mask = self.tokenize(texts, query)
        return self.encode(ids.to(self.device), mask.to(self.device), query)

    @torch.no_grad()
    def embed(self, texts, query: bool, batch_tokens=24_000):
        """Encodes many texts, longest first so that batches have little padding. Returns a list of tensors."""
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        out, at = [None] * len(texts), 0
        while at < len(order):
            limit = self.query_length if query else self.doc_length
            longest = min(limit, len(texts[order[at]]) // 3 + 4)
            rows = order[at:at + max(1, batch_tokens // longest)]
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                vectors, keep = self([texts[i] for i in rows], query)
            vectors = vectors.half() if self.device.type == "cuda" else vectors
            for i, v, k in zip(rows, vectors, keep):
                out[i] = v[k]
            at += len(rows)
        return out

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in self.state_dict().items()}, folder / "model.pt")
        self.bert.config.save_pretrained(folder)
        self.tok.save_pretrained(folder)
        (folder / "encoder.json").write_text(json.dumps(dict(
            kind=self.kind, query_length=self.query_length, doc_length=self.doc_length)))

    @classmethod
    def load(cls, folder, device="cpu"):
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        bert = AutoModel.from_config(AutoConfig.from_pretrained(folder), attn_implementation="sdpa", add_pooling_layer=False)
        model = cls(bert, AutoTokenizer.from_pretrained(folder), **json.loads((Path(folder) / "encoder.json").read_text()))
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(
            Path(folder) / "model.pt", map_location="cpu", weights_only=True).items()})
        return model.to(device).eval()


def maxsim(queries, docs, doc_keep):
    """Scores every query against every document.

    Each query vector looks for its best match in the document, and the matches are added up.
    queries: (Q, q, dim); docs: (D, d, dim); doc_keep: (D, d). Returns (Q, D).
    """
    similarity = torch.einsum("aqk,bdk->abqd", queries, docs)
    return similarity.masked_fill(~doc_keep[None, :, None], -torch.inf).amax(-1).sum(-1)
