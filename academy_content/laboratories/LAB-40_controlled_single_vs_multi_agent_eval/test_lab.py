"""Automated unit tests for LAB-40."""
import importlib, os, unittest
from data_generator import generate_agent_eval_runs

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab40(unittest.TestCase):
    def test_paired_comparison_and_token_overhead(self):
        single, multi = generate_agent_eval_runs()
        rep = mod.compare_agent_architectures(single, multi)
        self.assertTrue(rep["statistically_positive"])
        self.assertGreater(rep["mean_gain"], 0.05)
        self.assertAlmostEqual(rep["token_overhead_ratio"], 3.0, places=5)

    def test_citation_grounding_detects_hallucinated_spans(self):
        sources = {"S1": "LoRA reduces trainable weights by factor 128x at r=16."}
        claims = [
            {"source_id": "S1", "evidence_span": "factor 128x at r=16"},
            {"source_id": "S1", "evidence_span": "improves latency by 50x"},
            {"source_id": "MISSING", "evidence_span": "anything"},
        ]
        rate = mod.evaluate_citation_grounding(claims, sources)
        self.assertAlmostEqual(rate, 1.0 / 3.0, places=6)

if __name__ == "__main__":
    unittest.main()
