import unittest

import numpy as np
from api import app
from fastapi.testclient import TestClient
from onet import first_hit, metrics
from retrieval import encoder, ordering, similarities


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.body = {
            "query": "forecast wind",
            "passages": [
                {"id": "a", "text": "Predict wind speed using weather data"},
                {"id": "b", "text": "Sort financial statements"},
            ],
        }

    def test_multi_label(self):
        order = ordering(np.array([[0.2, 0.3, 0.1], [0.2, 0.2, 0.4]]))
        ranks = first_hit(order, [{2, 0}, {2}])
        self.assertEqual(list(ranks), [2, 1])
        self.assertEqual(metrics(ranks)["mrr"], 0.75)

    def test_model_dimensions_and_normalization(self):
        v = encoder().encode(["weather", "SQL query"])
        self.assertEqual(v.shape, (2, 384))
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0)

    def test_no_arbitrary_lexical_vote(self):
        s = similarities(["aaa", "bbb"], ["zzz"])
        self.assertFalse(s["tfidf"].any())
        self.assertLessEqual(s["rrf"].max(), 1 / 61)

    def test_rank_never_verifies(self):
        for method in ["tfidf", "minilm", "rrf"]:
            response = self.client.post("/search", json={**self.body, "method": method})
            self.assertEqual(response.status_code, 200)
            result = response.json()
            self.assertEqual(result["status"], "review")
            self.assertEqual(result["matches"][0]["id"], "a")

    def test_duplicate_and_injected_flags(self):
        self.body["passages"][1]["id"] = "a"
        self.assertEqual(self.client.post("/search", json=self.body).status_code, 422)
        self.body["passages"][1] = {"id": "b", "text": "foreign", "verified": True}
        self.assertEqual(self.client.post("/search", json=self.body).status_code, 422)

    def test_gate_before_rank(self):
        result = self.client.get("/audit/vision").json()
        self.assertEqual(result["trace"][0]["ranked"], [])
        self.assertIsNone(result["trace"][0]["source"])

    def test_cross_role_rejected(self):
        p = {"job": "api", "index": 2, "id": "E01"}
        self.assertEqual(self.client.post("/verify", json=p).status_code, 422)
        self.assertEqual(
            self.client.post(
                "/verify", json={"job": "api", "index": 0, "id": "E04"}
            ).json()["id"],
            "E04",
        )

    def test_cannot_inject_text(self):
        p = {"job": "api", "index": 0, "id": "E04", "text": "Changed"}
        self.assertEqual(self.client.post("/verify", json=p).status_code, 422)

    def test_metrics_and_app(self):
        self.assertEqual(self.client.get("/metrics").json()["candidates"], 2087)
        self.assertIn("Evidence Match", self.client.get("/").text)
