import io
import json
import unittest
from unittest.mock import patch
import analyze
from cross_design import canonical

ALPHA = "ABCDEFGHIJKLMNOP"


def make_rows():
    rows = []
    for i in range(analyze.N):
        g = ALPHA[i % 16]
        for m in analyze.MODELS:
            for v in range(5):
                rows.append(
                    {
                        "id": i,
                        "model": m,
                        "variant": v,
                        "gold": g,
                        "pred": g,
                        "conf": 0.5,
                    }
                )
    return rows


def as_text(rows):
    return chr(10).join(json.dumps(r) for r in rows) + chr(10)


def changed(rows, idx, key, val):
    out = [dict(r) for r in rows]
    out[idx][key] = val
    return out


class TestAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = make_rows()

    def check_text(self, text):
        with patch("builtins.open", return_value=io.StringIO(text)):
            with self.assertRaises(ValueError):
                analyze.read("synthetic.jsonl")

    def check_bad(self, rows):
        self.check_text(as_text(rows))

    def test_read_valid_6400(self):
        self.assertEqual(len(self.rows), 6400)
        with patch("builtins.open", return_value=io.StringIO(as_text(self.rows))) as op:
            data = analyze.read("synthetic.jsonl")
        self.assertEqual(op.call_count, 1)
        self.assertEqual(len(data["4B"]), analyze.N)
        self.assertEqual(len(data["8B"]), analyze.N)
        self.assertTrue(all(len(s) == 5 and None not in s for s in data["4B"].values()))
        self.assertEqual(data["4B"][0][0], ("A", "A", 0.5))

    def test_strict_invalid_inputs(self):
        self.check_bad(self.rows + [dict(self.rows[0])])
        self.check_bad(self.rows[:-1])
        self.check_text(as_text(self.rows)[:-10])
        for key, val in (
            ("conf", 0.05),
            ("conf", 1.01),
            ("conf", float("nan")),
            ("gold", "B"),
        ):
            self.check_bad(changed(self.rows, 1, key, val))

    def test_model_view_change_wrong_silent(self):
        def case(g, ps):
            return [(g, p, 0.5) for p in ps]

        data = {
            "4B": {
                0: case("A", ["B"] * 5),
                1: case("A", ["B", "C", "B", "C", "B"]),
                2: case("A", ["A", "B", "A", "A", "A"]),
            }
        }
        summary, rec = analyze.model_view(data, "4B")
        self.assertEqual(summary["all_wrong"], 2)
        self.assertEqual(summary["silent_wrong"], 1)
        self.assertEqual(summary["changed"], 2)
        self.assertEqual(summary["total_correct"], 4)
        self.assertTrue(rec[0]["same"])
        self.assertFalse(rec[1]["same"])
        self.assertEqual(rec[2]["h"], 4)

    def test_review_tie_expectation(self):
        rec = {}
        for i in range(200):
            rec[i] = (
                {"e0": 1, "e34": 0, "dis": 2, "c0": 0.5}
                if i < 100
                else {"e0": 0, "e34": 1, "dis": 1, "c0": 0.5}
            )
        out = analyze.review(rec)
        top = out["top_by_first_three_disagreement"]
        self.assertAlmostEqual(top["expected_v0_errors_caught"], 100.0)
        self.assertAlmostEqual(top["expected_v3_v4_errors_caught"], 28.0)
        self.assertAlmostEqual(out["random_control"]["expected_v0_errors_caught"], 64.0)
        self.assertAlmostEqual(
            out["top_by_one_minus_conf0"]["expected_v3_v4_errors_caught"], 64.0
        )

    def test_matched_imbalance_and_tie(self):
        def r(h, same):
            return {"h": h, "same": same}

        rec = {
            "4B": {0: r(5, True), 1: r(4, False), 2: r(0, True), 3: r(2, False)},
            "8B": {0: r(3, False), 1: r(2, False), 2: r(3, False), 3: r(2, False)},
        }
        out = analyze.matched(rec)
        self.assertFalse(out["skipped"])
        self.assertEqual((out["P"], out["N"]), (4, 3))
        self.assertAlmostEqual(out["kish_effective_sample_size"], 3.92)
        self.assertAlmostEqual(out["weighted_accuracy"]["4B"], 0.5)
        self.assertAlmostEqual(out["weighted_accuracy"]["8B"], 0.5)
        self.assertAlmostEqual(out["weighted_all_correct_rate"]["4B"], 3 / 14)
        self.assertAlmostEqual(out["weighted_all_wrong_rate"]["4B"], 2 / 7)
        self.assertAlmostEqual(out["weighted_silent_wrong_rate"]["4B"], 2 / 7)
        self.assertAlmostEqual(out["weighted_changed_rate"]["4B"], 0.5)
        self.assertAlmostEqual(out["weighted_changed_rate"]["8B"], 1.0)

    def test_canonical_groups_and_involution(self):
        for group in (0, 1, 2, 3):
            for i, ch in enumerate(ALPHA):
                expected = ALPHA[15 - i] if group in (1, 3) else ch
                self.assertEqual(canonical(ch, group), expected)
                self.assertEqual(canonical(expected, group), ch)


if __name__ == "__main__":
    unittest.main()
