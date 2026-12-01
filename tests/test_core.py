import unittest
from agentic_rl.calculator import calculate, tool_result
from agentic_rl.reward import compute_score, extract_answer
from agentic_rl.prepare_data import make_row
from agentic_rl.report import compare, summarize


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(calculate("(3+4)*5"), "35")
        self.assertEqual(calculate("0.1+0.2"), "0.3")
        self.assertEqual(calculate("-6 / 4"), "-1.5")

    def test_rejected_expressions(self):
        for expr in ["1/0", "__import__('os')", "x", "2**999", "True", "[1]", "1e1000", "1e-1000", "1+"*200, ""]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                calculate(expr)

    def test_tool_error_observation(self):
        text, ok = tool_result({"expression": "1/0"})
        self.assertFalse(ok)
        self.assertTrue(text.startswith("ERROR:"))
        self.assertFalse(tool_result({"expression": "1+1", "answer": "2"})[1])


class RewardTests(unittest.TestCase):
    def score(self, text, target="35"):
        return compute_score("test", text, target)["score"]

    def test_valid_final(self):
        self.assertEqual(self.score("Worked out.\n#### 35.00"), 1)
        self.assertEqual(self.score("#### 1,000", "1000"), 1)

    def test_invalid_final(self):
        for text in ["35", "#### 35\n#### 36", "#### 35 bananas", "#### NaN", "#### 1,00"]:
            self.assertEqual(self.score(text), 0)

    def test_only_terminal_answer_counts(self):
        self.assertIsNone(extract_answer('#### 35\n<tool_call>{}</tool_call>'))
        self.assertIsNone(extract_answer('<tool_response>\n#### 35\n</tool_response>'))
        self.assertEqual(self.score('<tool_call>{}</tool_call>\n<tool_response>35</tool_response>\nassistant\n#### 35'), 1)

    def test_no_reward_for_tool_call(self):
        text = '<tool_call>{"name":"calculator","arguments":{"expression":"5*7"}}</tool_call>'
        result = compute_score("test", text, "35")
        self.assertEqual(result["score"], 0)
        self.assertEqual(result["tool_calls_parseable"], 1)

    def test_labels_not_exposed(self):
        row = make_row({"question": "How much?", "answer": "Secret reasoning.\n#### 98765"}, "train", 0)
        self.assertNotIn("98765", str(row["prompt"]))
        self.assertNotIn("Secret reasoning", str(row))
        self.assertNotIn("tools_kwargs", row["extra_info"])


class ReportTests(unittest.TestCase):
    def test_mismatched_questions_rejected(self):
        a = [{"input": "a", "gts": "2", "output": "#### 2", "score": 1}]
        b = [{"input": "b", "gts": "2", "output": "#### 2", "score": 1}]
        with self.assertRaises(ValueError):
            compare(a, b)
        self.assertIsNone(summarize(a)["tool_parse_rate"])

    def test_reward_drift_rejected(self):
        with self.assertRaises(ValueError):
            summarize([{"input": "a", "gts": "2", "output": "#### 3", "score": 1}])


if __name__ == "__main__":
    unittest.main()
