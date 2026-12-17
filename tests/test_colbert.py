import math
import random
import string

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from colbert import CompressedIndex, Encoder, Index, maxsim
from colbert.bm25 import BM25, words
from colbert.data import load_triples
from colbert.metrics import ndcg, recall, reciprocal_rank
from colbert.train import parser, train

WORDS = [f"{kind}{i}" for kind in ("ask", "tell", "fill") for i in range(12)]


@pytest.fixture
def tiny(tmp_path):
    """A very small BERT with its own vocabulary, so that the tests need no downloads."""
    def make(kind="late", **options):
        vocab = ["[PAD]", "[unused0]", "[unused1]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *string.punctuation, *WORDS]
        (tmp_path / "vocab.txt").write_text("\n".join(vocab))
        torch.manual_seed(0)
        bert = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                    intermediate_size=64, max_position_embeddings=64, hidden_dropout_prob=0.0,
                                    attention_probs_dropout_prob=0.0), add_pooling_layer=False)
        return Encoder(bert, BertTokenizerFast(str(tmp_path / "vocab.txt")), kind, dim=16,
                       **{"query_length": 8, "doc_length": 24, **options}).eval()
    return make


def test_queries_are_filled_with_masks(tiny):
    m = tiny()
    ids, mask = m.tokenize(["ask1 ask2", "ask3"], query=True)
    names = m.tok.convert_ids_to_tokens(ids[1].tolist())
    assert names == ["[CLS]", "[unused0]", "ask3", "[SEP]", "[MASK]", "[MASK]", "[MASK]", "[MASK]"]
    assert mask[1].tolist() == [1, 1, 1, 1, 0, 0, 0, 0]
    vectors, keep = m(["ask1 ask2", "ask3"], query=True)
    assert vectors.shape == (2, 8, 16) and keep.all()
    torch.testing.assert_close(vectors.norm(dim=-1), torch.ones(2, 8))


def test_long_texts_are_cut_to_the_limit(tiny):
    m = tiny()
    long = " ".join(WORDS * 3)
    assert m.tokenize([long], True)[0].shape == (1, 8)
    ids = m.tokenize([long, "tell1"], False)[0]
    assert ids.shape[1] <= 24 and int((ids[0] != m.tok.pad_token_id).sum()) == 24


def test_punctuation_is_not_stored(tiny):
    with_marks, without = (tiny()([t], query=False)[1].sum() for t in ("tell1 , tell2 ! tell3 .", "tell1 tell2 tell3"))
    assert with_marks == without == 6  # [CLS], marker, three words, [SEP]


def test_batching_does_not_change_vectors(tiny):
    m, texts = tiny(), ["tell1", "tell2 tell3 , tell4 fill5 fill6", "tell7 tell8"]
    together = m.embed(texts, query=False)
    for t, v in zip(texts, together):
        torch.testing.assert_close(v, m.embed([t], query=False)[0], atol=1e-5, rtol=1e-4)


def test_maxsim_matches_loops():
    torch.manual_seed(0)
    q, d, keep = torch.randn(3, 4, 8), torch.randn(5, 6, 8), torch.rand(5, 6) > 0.3
    keep[:, 0] = True
    got = maxsim(q, d, keep)
    for i in range(3):
        for j in range(5):
            want = sum(max(float(q[i, a] @ d[j, b]) for b in range(6) if keep[j, b]) for a in range(4))
            assert got[i, j] == pytest.approx(want, abs=1e-4)


def clustered(count=300, dim=16, seed=0):
    """Documents whose vectors form groups, as real ones do."""
    rng = torch.Generator().manual_seed(seed)
    centres = torch.randn(40, dim, generator=rng)
    docs = []
    for _ in range(count):
        n = int(torch.randint(3, 12, (1,), generator=rng))
        v = centres[torch.randint(40, (n,), generator=rng)] + 0.35 * torch.randn(n, dim, generator=rng)
        docs.append(torch.nn.functional.normalize(v, dim=-1))
    return docs


def test_exact_search_matches_maxsim():
    docs = clustered()
    query = docs[17][:3]
    scores, found = Index(docs).search(query, k=300)
    keep = torch.arange(12) < torch.tensor([len(d) for d in docs])[:, None]
    want = maxsim(query[None], torch.nn.utils.rnn.pad_sequence(docs, batch_first=True, padding_value=0), keep[:, :max(map(len, docs))])[0]
    torch.testing.assert_close(scores, want[found], atol=1e-5, rtol=1e-5)
    assert (scores.diff() <= 0).all() and found[0] == 17


@pytest.mark.parametrize("bits", [1, 2, 4])
def test_packing_is_lossless(bits):
    index = CompressedIndex(clustered(60), bits=bits, centres=16)
    level = torch.randint(0, 2 ** bits, (50, 16))
    index.packed = index._pack(level)
    index.code, index.values = torch.zeros(50, dtype=torch.int32), torch.arange(2 ** bits).float()
    index.centres = torch.zeros(1, 16)
    expected = torch.nn.functional.normalize(level.float(), dim=-1)
    torch.testing.assert_close(index._rebuild(torch.arange(50)), expected)


def test_compressed_search_is_close_to_exact():
    docs = clustered()
    flat, errors = torch.cat(docs), []
    for bits in (1, 2, 4):
        index = CompressedIndex(docs, bits=bits, centres=64)
        errors.append(float((index._rebuild(torch.arange(len(flat))) - flat).norm(dim=1).mean()))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.1
    exact, small, overlap = Index(docs), CompressedIndex(docs, bits=4, centres=64), []
    for i in range(0, 300, 10):
        a, b = (set(x.search(docs[i][:4], k=10)[1].tolist()) for x in (exact, small))
        overlap.append(len(a & b) / 10)
    assert sum(overlap) / len(overlap) > 0.9


def test_metrics_by_hand():
    relevant = {"a": 2, "b": 1, "c": 0}
    ideal = 2 + 1 / math.log2(3)
    assert ndcg(["b", "x", "a"], relevant) == pytest.approx((1 + 2 / 2) / ideal)
    assert ndcg(["a", "b"], relevant) == pytest.approx(1)
    assert recall(["x", "a"], relevant) == 0.5 and recall(["c"], relevant) == 0
    assert reciprocal_rank(["x", "c", "b"], relevant) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"] * 10 + ["a"], relevant) == 0


def test_bm25_by_hand():
    pytest.importorskip("nltk")
    assert words("The running dogs, and 2 cats") == ["run", "dog", "2", "cat"]
    scores, order = BM25(["red fox", "red red dog sleeps", "blue bird"]).search("red", k=3)
    rarity, average = math.log(1 + (3 - 2 + 0.5) / 2.5), 8 / 3
    want = [rarity * n / (n + 0.9 * (0.6 + 0.4 * length / average)) for n, length in ((2, 4), (1, 2))]
    assert order[:2].tolist() == [1, 0] and scores[:2].tolist() == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize("kind", ["late", "single"])
def test_training_learns_which_words_belong_together(tiny, tmp_path, kind):
    """"ask7" must find the text with "tell7". They share no letters, so this has to be learned."""
    rng = random.Random(0)

    def passage(i):
        text = [f"tell{i}"] + [f"fill{rng.randrange(12)}" for _ in range(4)]
        rng.shuffle(text)
        return " ".join(text)

    triples = []
    for _ in range(4000):
        a, b = rng.sample(range(12), 2)
        triples.append((f"ask{a}", passage(a), passage(b)))
    args = parser().parse_args(["--out", str(tmp_path / "run"), "--kind", kind, "--steps", "300", "--batch", "8",
                                "--lr", "3e-3", "--warmup", "20", "--device", "cpu"])
    train(args, tiny(kind), triples)
    model = Encoder.load(tmp_path / "run") if kind == "single" else None
    if kind == "late":  # the projection size is fixed at 128 in saved models
        model = tiny(kind)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v
                               for k, v in torch.load(tmp_path / "run" / "model.pt").items()})
    index = Index(model.embed([passage(i) for i in range(12)], query=False))
    found = [int(index.search(q, 1)[1]) for q in model.embed([f"ask{i}" for i in range(12)], query=True)]
    assert sum(f == i for i, f in enumerate(found)) >= 11


def test_training_rows_come_from_the_files_layout(tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    columns = {"query": ["q0", "q1"], "positive": ["p0", "p1"]}
    columns |= {f"negative_{i}": [f"n0-{i}", f"n1-{i}" if i % 2 else None] for i in range(1, 51)}
    pq.write_table(pa.table(columns), tmp_path / "triples_0.parquet")
    rows = load_triples([0], negatives=50, folder=tmp_path)
    assert len(rows) == len(set(rows)) == 50 + 25  # missing passages are skipped
    assert all(p == f"p{q[1]}" and n.startswith(f"n{q[1]}-") for q, p, n in rows)
    assert len(load_triples([0], negatives=1, folder=tmp_path)) in (1, 2)
