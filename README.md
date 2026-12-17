# Rank Bench · Learning to rank for scientific search

Can a small supervised model improve a strong lexical retriever? This experiment searches **1,400 Cranfield documents** and evaluates 225 queries with query-disjoint cross-validation.

| Method | nDCG@10 | MRR@10 | Recall@10 |
| --- | ---: | ---: | ---: |
| Word TF-IDF | 0.3486 | 0.4936 | 0.3628 |
| Character TF-IDF | 0.3655 | 0.5085 | 0.3787 |
| BM25 | 0.3804 | **0.5322** | 0.3963 |
| Learned reranker | **0.3952** | 0.5301 | **0.4147** |

[Training and retrieval](retrieval.py) · [Measured results](report.json) · [Search API](api.py) · [CI](../../actions)

## What changed

The reranker improved nDCG@10 on 102 queries, lost on 72 and tied on 51. Mean lift over BM25 was 0.0149 with a paired query bootstrap interval of [0.0013, 0.0288] at 95% across 5,000 resamples. The interval reflects this query set and these predictions. It excludes uncertainty from refitting.

For a search page with several useful results, the recall increase is encouraging. For an assistant consuming just the first hit, BM25 remains competitive. MRR fell slightly. This experiment measures retrieval quality only.

## Reproduce the method

1. Parse titles and abstracts from the [Cranfield collection mirror](https://github.com/lorainemg/information-retrieval-system/tree/c87a743f47bd7f59174fca2835b34c26aa5a1028/resources/corpus/cran). Map query judgments by sequential position because source IDs skip numbers. Treat positive judgments as binary relevance. Ignore negative grades for gain and treat unjudged pairs as negatives.
2. Precompute a sparse BM25 matrix (k1 = 1.5, b = 0.75), word TF-IDF and character TF-IDF. Form the union of their top 50 positive matches per method.
3. Score each candidate using all three retrieval scores, term coverage, title coverage and normalized BM25. Fit a standardized pointwise logistic regressor on four folds of queries and evaluate on the fifth. Repeat for every fold.
4. Refit on all judgments for the local API only. Evaluation uses out-of-fold scores. Unjudged results may be useful and missing candidates cannot be recovered by reranking.

The API returns document IDs, titles, excerpts, ranker scores, BM25 scores and title overlap. The corpus is small and domain-specific. Larger deployments would need an inverted index and measurement of latency under load.

## Run locally

Use Python 3.12 from the repository root. The first run downloads benchmark data from a pinned Git revision and checks SHA-256 digests. Keep the fitted artifact local and load only models you trained.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python retrieval.py
python -m unittest -v
uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [interactive API docs](http://127.0.0.1:8000/docs) or run this in a second terminal.

```bash
curl -s http://127.0.0.1:8000/search -H 'Content-Type: application/json' \
  -d '{"text":"boundary layer separation on a swept wing"}'
```

### Docker

```bash
docker build -t rank-bench .
docker run --rm -p 127.0.0.1:8000:8000 rank-bench
```

The image trains during the build. GitHub Actions runs training and tests in Python and uploads the evaluation report. The [browser companion](https://jadon0509.github.io/Rank-Bench/) is a separate teaching exercise. The trained model runs through FastAPI.

[Harshit Singh Jadon](https://www.linkedin.com/in/jadon-harshit-singh) · [Portfolio](https://jadon0509.github.io/)
