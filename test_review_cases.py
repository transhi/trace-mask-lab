import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock
import review_cases


def r(c, v, g="GOLD", p="GOLD"):
    return {"case": c, "variant": v, "gold": g, "pred": p}


class ReviewCasesTest(unittest.TestCase):
    def test_categories_only_correct_order_and_no_leak(self):
        data = [
            r("z", "a"),
            r("z", "b"),
            r("é", "a", "GOLD_é", "GOLD_é"),
            r("é", "b", "GOLD_é", "GOLD_é"),
            r("m2", "a"),
            r("m2", "b", "GOLD", "WRONG"),
            r("m1", "a"),
            r("m1", "b", "GOLD", ""),
            r("n", "a", "GOLD", "WRONG"),
            r("n", "b"),
            r("s", "a", "GOLD", "x"),
            r("s", "b", "GOLD", "x"),
            r("e", "a", "GOLD", ""),
            r("e", "b", "GOLD", ""),
            r("c", "a", "GOLD", "x"),
            r("c", "b", "GOLD", "y"),
        ]
        data[0]["ignored"] = "extra"
        got = review_cases.group_cases(data)
        self.assertEqual(
            got["counts"],
            {
                "stable_wrong": 2,
                "changed_all_wrong": 1,
                "sometimes_correct": 3,
                "always_correct": 2,
            },
        )
        self.assertEqual(
            got["cases"],
            {
                "stable_wrong": ["e", "s"],
                "changed_all_wrong": ["c"],
                "sometimes_correct": ["m1", "m2", "n"],
                "always_correct": ["z", "é"],
            },
        )
        self.assertEqual(got["only_correct"], {"a": ["m1", "m2"], "b": ["n"]})
        self.assertEqual(set(got), {"counts", "cases", "only_correct"})
        dumped = json.dumps(got)
        self.assertNotIn("GOLD", dumped)
        self.assertNotIn("WRONG", dumped)
        self.assertNotIn('"x"', dumped)
        self.assertEqual(got, review_cases.group_cases(list(reversed(data))))

    def test_three_variants_omit_only_correct(self):
        got = review_cases.group_cases([r("x", "a"), r("x", "b"), r("x", "c")])
        self.assertEqual(set(got), {"counts", "cases"})
        self.assertEqual(
            got["counts"],
            {
                "stable_wrong": 0,
                "changed_all_wrong": 0,
                "sometimes_correct": 0,
                "always_correct": 1,
            },
        )
        self.assertEqual(got["cases"]["always_correct"], ["x"])

    def test_validation_delegated(self):
        invalid = [
            [],
            [r("x", "a")],
            [r("x", "a"), r("y", "a"), r("y", "b")],
            [r("x", "a", "G1", "G1"), r("x", "b", "G2", "G2")],
            [r("x", "a"), r("x", "a"), r("x", "b")],
        ]
        for data in invalid:
            with self.assertRaises(ValueError):
                review_cases.group_cases(data)

    def test_cli_invalid_stdin_exit2_no_leak(self):
        bad = '{"case":"secret-case","gold":"SECRET_GOLD","pred":"SECRET_PRED"'
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.object(sys, "stdin", io.StringIO(bad)),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            code = review_cases.main(["-"])
        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "error: invalid input\n")
        self.assertNotIn("SECRET", out.getvalue() + err.getvalue())


if __name__ == "__main__":
    unittest.main()
