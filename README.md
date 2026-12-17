# colbert-from-scratch

[![CI](https://github.com/VW100/colbert-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/VW100/colbert-from-scratch/actions/workflows/ci.yml)

A search engine that matches meaning instead of exact words. This is a from-scratch PyTorch reproduction of [ColBERT](https://arxiv.org/abs/2004.12832) (Khattab and Zaharia, 2020), with a compressed index in the style of [ColBERTv2](https://arxiv.org/abs/2112.01488), trained on two free Kaggle GPUs.

## Results

I trained ColBERT and a one-vector model on MS MARCO, about 3 hours each on one Tesla T4. Both used the same data, settings and number of steps. Then I tested them on five [BEIR](https://arxiv.org/abs/2104.08663) collections on subjects they never saw in training: science claims, nutrition, scientific papers, debate arguments and finance questions.

![Search quality on five BEIR collections](results/quality.png)

| nDCG@10 | SciFact | NFCorpus | SCIDOCS | ArguAna | FiQA |
|---|---|---|---|---|---|
| **ColBERT, this repository** | **.646** | **.293** | **.129** | **.374** | **.250** |
| ColBERT, published in BEIR | .671 | .305 | .145 | .233* | .317 |
| One vector per text, same training as mine | .378 | .218 | .086 | .230 | .149 |
| BM25, my implementation | .676 | .321 | .150 | .403 | .239 |
| BM25, published in BEIR | .665 | .325 | .158 | .315* | .236 |

\* Not comparable with my numbers: the published ArguAna scores let each question find its own text (see [Differences](#differences-from-the-paper)).

**Compute:** 22,000 steps of 32 questions per model, about 3 hours each on one Tesla T4. Both models trained at the same time on Kaggle's two free T4s, and scoring everything took another 1.5 hours. The paper trained for 200,000 steps. I compare with the original ColBERT rather than ColBERTv2, because this repository reproduces the original training; ColBERTv2 is trained differently, by distillation from a larger re-ranking model.

- **Late interaction carries over to new subjects.** On every collection, ColBERT beats the one-vector model trained the same way. On SciFact it scores .646 against .378.
- **Close to the paper on three of four comparable collections:** SciFact .646 against .671, NFCorpus .293 against .305, SCIDOCS .129 against .145. That came from 11% of the paper's training steps. FiQA is further behind, at .250 against .317.
- **Plain word matching is hard to beat.** BM25 still wins on four of the five collections. In the BEIR paper, too, ColBERT lost to BM25 on NFCorpus, SCIDOCS and ArguAna.

**MS MARCO**, the task both models were trained for. Each question comes with the 1,000 passages BM25 found for it, and the model reorders them. MRR@10 is the average of 1/rank of the first right answer, counting it as 0 if it is not in the top 10.

| Re-ranking BM25's top 1,000 (MS MARCO dev) | MRR@10 |
|---|---|
| ColBERT, this repository (1,000 random dev questions) | **27.6** ± 1.2 |
| One vector per text, same training | 24.7 ± 1.1 |
| ColBERT in the paper (all 6,980 dev questions, 200,000 steps) | 34.9 |

This is 7 points short of the paper. The likeliest reason is training length: 22,000 steps against the paper's 200,000. I have not tested that, though. The ± is the standard error.

![Training progress of both models](results/training.png)

On the training task, the two models end up almost level: the right passage comes first for 90.8% and 89.8% of questions. They separate only on new data, which shows what keeping a vector per word buys.

**Compressed index.** Each vector is stored as the nearest of a few thousand shared centres plus a 2-bit (or 1-bit) correction per number. This made the index about 6 times smaller with almost no loss:

| Collection | Index size: exact → 2-bit → 1-bit | nDCG@10: exact → 2-bit → 1-bit |
|---|---|---|
| SciFact (5,183 documents) | 313 → 55 → 36 MB | .646 → .644 → .640 |
| NFCorpus (3,633) | 219 → 41 → 27 MB | .293 → .289 → .287 |
| SCIDOCS (25,657) | 1,234 → 203 → 126 MB | .129 → .130 → .131 |
| ArguAna (8,674) | 382 → 65 → 41 MB | .374 → .373 → .378 |
| FiQA (57,638) | 1,872 → 300 → 183 MB | .250 → .251 → .242 |

The exact index already stores half-precision numbers. A compressed search only looks at documents that have a vector near one of the 4 closest centres to each query vector. Looking at 2 or 8 centres instead changed nDCG@10 by less than 0.002. The compressed search was faster than exact search on NFCorpus, SCIDOCS and FiQA (FiQA: 64 against 102 ms per question on a T4). It was slower on the two other collections, where rebuilding the vectors costs more than skipping documents saves.

Every number above is in [`results/scores.json`](results/scores.json). The training logs are in `results/train_*.json`.

## Use the trained model

Download `colbert-msmarco.zip` from the [release](https://github.com/VW100/colbert-from-scratch/releases/tag/v1.0) and unzip it. It runs on a CPU.

```python
from colbert import Encoder, Index

model = Encoder.load("colbert-msmarco")
docs = ["The Eiffel Tower was finished in 1889 for the World Fair in Paris.",
        "Photosynthesis lets plants turn sunlight, water and carbon dioxide into sugar.",
        "The Great Wall of China is thousands of kilometres long.",
        "Mitochondria produce most of the energy a cell uses."]
index = Index(model.embed(docs, query=False))
scores, found = index.search(model.embed(["what powers a cell"], query=True)[0], k=2)
print([docs[i] for i in found.tolist()])   # the mitochondria sentence comes first
```

It shares only the word "cell" with the question.

## How it works

Most neural search squeezes a whole text into one vector, and details get lost. ColBERT keeps **one small vector per word piece**. To score a document, each query word looks for its best match in it, and the matches are added up (*MaxSim*). Documents can be encoded in advance, so a search stays fast.

- **Extra search terms.** Short queries are filled up to 32 tokens with BERT's `[MASK]` token. BERT turns each one into a guess at what else the query could have said.
- **Training.** The model sees a question, a passage that answers it, and one that only looks similar, and learns to rank the right one first. Every other passage in the batch serves as an extra wrong answer.
- **Compression.** Keeping a vector per word takes a lot of space. The compressed index stores the nearest of a few thousand shared centres plus a 2-bit correction for each number. It also uses the centres to skip most documents during a search.

| File | Contents |
|---|---|
| [`model.py`](colbert/model.py) | The encoder and MaxSim |
| [`index.py`](colbert/index.py) | Exact search and the compressed index |
| [`train.py`](colbert/train.py) | Training on MS MARCO |
| [`bm25.py`](colbert/bm25.py) | BM25, the classic word-matching baseline |
| [`metrics.py`](colbert/metrics.py) | nDCG, recall and reciprocal rank, as in `trec_eval` |

## Run it

```
pip install -e ".[dev,train]"
python -m pytest
python -m colbert.train --kind late --out runs/late --steps 22000
# the one-vector model, for comparison
python -m colbert.train --kind single --out runs/single --steps 22000
python scripts/evaluate.py --models runs/late runs/single --out results/scores.json
```

The datasets download themselves.

## Differences from the paper

- **Training.** This run used 22,000 steps of 32 questions instead of 200,000. Each question is compared with all 64 passages in its batch, not just one wrong one. The learning rate is 1 × 10⁻⁵ with warm-up and linear decay; the paper used 3 × 10⁻⁶.
- **Wrong-but-similar passages.** For each question, 3 are drawn from the 50 top BM25 results in [sentence-transformers/msmarco-bm25](https://huggingface.co/datasets/sentence-transformers/msmarco-bm25), instead of from the official triples file.
- **Query padding.** The other query tokens do not attend to the `[MASK]` fillers. The paper does not say either way.
- **MS MARCO test.** It uses 1,000 random dev questions instead of all 6,980, which is why the score has a ± of 1.2.
- **Compressed index.** It follows ColBERTv2's idea: shared centres, 2-bit corrections, and about 16·√(vectors) centres. The search is simpler, though. Every candidate document found through the centres is scored in full, while ColBERTv2 narrows the candidates down further first.
- **BM25** is my own: Porter stemming, Lucene's stop words, and BEIR's settings (k1 = 0.9, b = 0.4). It lands within .012 of BEIR's published BM25 on SciFact, NFCorpus, SCIDOCS and FiQA.
- **ArguAna** has no published line in the chart. In ArguAna, almost every question (1,298 of 1,406) is itself one of the documents, so a search can trivially find the question's own text. I remove that document from the results, as later BEIR code does. BEIR's published numbers evidently kept it: with it left in, my BM25 drops from .403 to .301, close to BEIR's .315, because it ranks the question's own text first for 1,295 of 1,406 questions. So my ArguAna scores cannot be compared with the published ones.

MIT licence.
