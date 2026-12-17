"""Integration checks run against a fresh local training run."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
import numpy as np

from api import app
from dataset import DIGESTS, dataset
from retrieval import load, metrics


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(Path("report.json").read_text())
        cls.client = cls.enterClassContext(TestClient(app))

    def test_ready(self):
        self.assertEqual(self.client.get("/health").json()["status"], "ready")

    def test_malformed_input(self):
        for text in [" ", "a" * 1001, None]:
            response = self.client.post("/search", json={"text": text})
            self.assertEqual(response.status_code, 422)

    def test_integrity(self):
        with TemporaryDirectory(dir=".") as tmp:
            (Path(tmp) / next(iter(DIGESTS))).write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                dataset(Path(tmp))

    def test_duplicate_hits(self):
        result = metrics([7, 7, 9], {7, 9}, 2)
        self.assertAlmostEqual(result[2], 0.5)
        self.assertAlmostEqual(result[1], 1.0)
        self.assertLess(result[0], 1)

    def test_no_hits(self):
        np.testing.assert_array_equal(metrics([], {1}), np.zeros(3))

    def test_alignment(self):
        docs, queries, gold = load()
        self.assertEqual((len(docs), len(queries)), (1400, 225))
        self.assertIn(184, gold[0])
        self.assertNotIn(486, gold[0])
        self.assertTrue(set.union(*gold.values()) <= {d[0] for d in docs})

    def test_search(self):
        result = self.client.post("/search", json={"text": "wing lift", "k": 3}).json()
        self.assertEqual(len({r["id"] for r in result}), 3)
        self.assertGreaterEqual(result[0]["score"], result[1]["score"])
        self.assertEqual(self.client.post("/search", json={"text": "!!!"}).json(), [])

    def test_invalid_depth(self):
        result = self.client.post("/search", json={"text": "wing", "k": 100})
        self.assertEqual(result.status_code, 422)

    def test_quality(self):
        self.assertGreater(self.report["bm25"]["ndcg10"], 0.35)
        self.assertGreater(self.report["reranker"]["recall10"], 0.39)
