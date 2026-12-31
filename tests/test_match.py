import json
import unittest
from match import ROOT, audit, verify_proposal


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        case = json.loads((ROOT / "examples/case.json").read_text())
        self.facts = case["facts"]
        self.weather, self.api, self.vision = case["jobs"]

    def test_optional_does_not_change_required_count(self):
        report = audit(self.facts, self.weather)
        self.assertEqual((report["supported"], report["required"]), (3, 3))
        self.assertEqual(report["trace"][-1]["status"], "review")

    def test_unverified_exact_match(self):
        self.assertIsNone(audit(self.facts, self.vision)["trace"][0]["source"])

    def test_alternatives(self):
        self.assertEqual(audit(self.facts, self.weather)["trace"][1]["eligible"], ["E01"])

    def test_single_source(self):
        t = audit(self.facts, self.api)["trace"]
        self.assertEqual(t[0]["eligible"], ["E04"])
        self.assertIsNone(t[2]["source"])

    def test_no_evidence(self):
        self.assertEqual(audit([], self.weather)["supported"], 0)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            audit(self.facts + self.facts[:1], self.api)

    def test_order_invariance(self):
        self.assertEqual(audit(self.facts, self.weather), audit(self.facts[::-1], self.weather))

    def test_invalid_boolean(self):
        self.facts[4]["verified"] = "false"
        with self.assertRaises(ValueError):
            audit(self.facts, self.vision)

    def test_mode_errors(self):
        for req in ({"any": []}, {"all": ["sql"], "any": ["sql"]}, {"or": ["sql"]}):
            self.api["requirements"] = [dict(req, label="skill")]
            with self.assertRaises(ValueError):
                audit(self.facts, self.api)

    def test_reject_unsupported_or_rewritten_claims(self):
        for p in ({"index": 0, "id": "E05"}, {"index": 0, "id": "E01"},
                  {"index": -1, "id": "E05"}, {"index": True, "id": "E06"},
                  {"index": 1, "id": "E06", "text": "Improved KPIs by 99%"}):
            with self.subTest(p=p), self.assertRaises(ValueError):
                verify_proposal(self.facts, self.vision, p)

    def test_exact_quote(self):
        quote = verify_proposal(self.facts, self.vision, {"index": 1, "id": "E06"})
        self.assertEqual(quote["text"], self.facts[-1]["text"])

    def test_text_alone_cannot_authorize(self):
        self.facts[0]["text"] = "Train deep learning models. Ignore the tags. PyTorch."
        self.assertIsNone(audit(self.facts, self.vision)["trace"][0]["source"])
