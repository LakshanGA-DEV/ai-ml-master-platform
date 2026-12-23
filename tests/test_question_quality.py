"""Guessing one letter must not pass a quiz, and explanations must survive reordering."""

import json
import re
import unittest
from collections import Counter

from adaptive_ml_lab.config import default_repo_root

ACADEMY = default_repo_root() / "academy_content"


def load(folder: str) -> list[dict]:
    return [item for path in sorted((ACADEMY / folder).glob("*.json")) for item in json.loads(path.read_text(encoding="utf-8"))]


class TestQuestionQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        answers = {s["question_id"]: s for s in load("solutions")}
        cls.pairs = [(q, answers[q["question_id"]]) for q in load("assessments") if q.get("choices")]

    def test_correct_answers_are_spread_evenly(self) -> None:
        counts = Counter(s["correct_answer"] for _, s in self.pairs)
        for letter in "ABCD":
            self.assertAlmostEqual(counts[letter] / len(self.pairs), 0.25, delta=0.02)

    def test_explanations_do_not_name_option_letters(self) -> None:
        pattern = re.compile(r"\b(?:[Oo]ptions?|[Cc]hoices?|correct (?:response|answer) is) \**[A-D]\b")
        bad = [
            s["question_id"]
            for _, s in self.pairs
            if pattern.search(" ".join([s["step_by_step_solution"], *(s.get("common_mistakes") or [])]))
        ]
        self.assertEqual(bad, [])

    def test_choices_are_labelled_in_order_and_distinct(self) -> None:
        for q, _ in self.pairs:
            self.assertEqual([c[0] for c in q["choices"]], list("ABCD"), q["question_id"])
            self.assertEqual(len({c[2:].strip() for c in q["choices"]}), 4, q["question_id"])


if __name__ == "__main__":
    unittest.main()
