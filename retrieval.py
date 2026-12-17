"""Cranfield retrieval and query-disjoint learning to rank."""
import json
import re
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import dataset


def records(path):
    for record in re.split(r"(?m)^\.I +", path.read_text(encoding="utf8"))[1:]:
        parts = re.split(r"(?m)^\.([A-Z])\s*?$", record)
        fields = {k: " ".join(v.split()) for k, v in zip(parts[1::2], parts[2::2])}
        yield int(parts[0]), fields


def load():
    root = dataset()
    documents = [(i, d["T"], d.get("W", "")) for i, d in records(root / "cran.all.1400")]
    # Judgment IDs are sequential positions, not the non-contiguous source IDs.
    queries = [d["W"] for _, d in records(root / "cran.qry")]
    relevant = defaultdict(set)
    for line in (root / "cranqrel").read_text().splitlines():
        q, doc, grade = map(int, line.split())
        if grade > 0:
            relevant[q - 1].add(doc)
    if len(documents) != 1400 or set(relevant) != set(range(len(queries))):
        raise ValueError("Unexpected corpus or judgment alignment")
    return documents, queries, relevant


def index(documents):
    ids, titles, bodies = zip(*documents)
    texts = [f"{title} {body}" for title, body in zip(titles, bodies)]
    vectorizer = CountVectorizer(stop_words="english")
    counts = vectorizer.fit_transform(texts).astype(float)
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    df = np.asarray((counts > 0).sum(axis=0)).ravel()
    idf = np.log1p((len(texts) - df + 0.5) / (df + 0.5))
    # BM25 with k1=1.5 and b=0.75, computed only at nonzero term positions.
    rows, cols = counts.nonzero()
    norm = 1.5 * (0.25 + 0.75 * lengths / lengths.mean())
    bm = counts.copy()
    bm.data = idf[cols] * counts.data * 2.5 / (counts.data + norm[rows])
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3)
    word = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    return dict(ids=np.array(ids), titles=titles, bodies=bodies, vocab=vectorizer,
                bm=bm, binary=counts.sign(), title=vectorizer.transform(titles).sign(),
                char=char, chars=char.fit_transform(texts),
                word=word, terms=word.fit_transform(texts))


def candidates(db, query, depth=50):
    tokens = db["vocab"].transform([query]).sign()
    def similarity(matrix, vector):
        return (matrix @ vector.T).toarray().ravel()
    bm = similarity(db["bm"], tokens)
    lexical = similarity(db["terms"], db["word"].transform([query]))
    char = similarity(db["chars"], db["char"].transform([query]))
    if not tokens.nnz and not char.any():
        return np.array([], dtype=int), np.empty((0, 6))
    pool = np.unique(np.concatenate([np.argsort(-s, kind="stable")[:depth]
                                     for s in (bm, lexical, char) if s.max() > 0]))
    pool = pool[(bm[pool] + lexical[pool] + char[pool]) > 0]
    denominator = max(tokens.nnz, 1)
    overlap = similarity(db["binary"], tokens) / denominator
    title = similarity(db["title"], tokens) / denominator
    x = np.column_stack([bm, lexical, char, overlap, title, bm / max(bm.max(), 1e-8)])
    return pool, x[pool]


def fit(batches):
    x = np.vstack([features for _, features, _ in batches])
    y = np.concatenate([labels for _, _, labels in batches])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
    return model.fit(x, y)


def metrics(ids, gold, k=10):
    if not gold or k < 1:
        raise ValueError("Expected positive cutoff and nonempty judgments")
    hits = [i for i, doc in enumerate(ids[:k]) if doc in gold and doc not in ids[:i]]
    gains = 1 / np.log2(np.arange(k) + 2)
    return np.array([gains[hits].sum() / gains[:len(gold)].sum(),
                     1 / (hits[0] + 1) if hits else 0, len(hits) / len(gold)])


def search(bundle, query, k=5):
    db, model = bundle
    pool, features = candidates(db, query)
    if not len(pool):
        return []
    scores = model.decision_function(features)
    return [dict(id=int(db["ids"][pool[j]]), title=db["titles"][pool[j]],
                 excerpt=db["bodies"][pool[j]][:300], score=float(scores[j]),
                 bm25=float(features[j, 0]), title_overlap=float(features[j, 4]))
            for j in np.argsort(-scores, kind="stable")[:k]]


def train():
    documents, queries, gold = load()
    db = index(documents)
    batches = []
    for i, query in enumerate(queries):
        pool, x = candidates(db, query)
        batches.append((pool, x, np.isin(db["ids"][pool], list(gold[i]))))
    results = defaultdict(list)
    groups = [" ".join(q.casefold().split()) for q in queries]
    for train_ids, test_ids in GroupKFold(5).split(queries, groups=groups):
        ranker = fit([batches[i] for i in train_ids])
        for i in test_ids:
            pool, x, _ = batches[i]
            scores = dict(bm25=x[:, 0], word=x[:, 1], char=x[:, 2],
                          reranker=ranker.decision_function(x))
            for method, values in scores.items():
                order = np.argsort(-values, kind="stable")
                if method != "reranker":
                    order = order[values[order] > 0]
                ranked = db["ids"][pool[order]].tolist()
                results[method].append(metrics(ranked, gold[i]))
    labels = ["ndcg10", "mrr10", "recall10"]
    report = {name: dict(zip(labels, np.mean(rows, axis=0))) for name, rows in results.items()}
    delta = (np.array(results["reranker"]) - np.array(results["bm25"]))[:, 0]
    bootstrap = np.random.default_rng(42).choice(delta, (5000, len(delta))).mean(axis=1)
    report["comparison"] = dict(queries=len(queries), documents=len(documents),
                                mean_delta=float(delta.mean()), worse=int((delta < 0).sum()),
                                better=int((delta > 0).sum()),
                                paired_95_ci=np.quantile(bootstrap, [.025, .975]).tolist())
    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump((db, fit(batches)), "artifacts/search.joblib", compress=3)
    Path("report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
