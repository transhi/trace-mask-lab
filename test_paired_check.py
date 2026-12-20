'''Tests for paired_check.py using only the standard library.'''

import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import paired_check


SUMMARY_KEYS = {
    'cases',
    'correct_by_variant',
    'all_correct',
    'any_correct',
    'inconsistent',
    'pairwise',
}


def row(case, variant, gold, pred, **extra):
    item = {'case': case, 'variant': variant, 'gold': gold, 'pred': pred}
    item.update(extra)
    return item


def mixed_rows():
    return [
        row('case-1', 'gamma', 'cat', '', meta='ignored'),
        row('case-2', 'alpha', 'dog', 'dog'),
        row('case-3', 'beta', 'bird', 'cat'),
        row('case-1', 'alpha', 'cat', 'cat'),
        row('case-2', 'gamma', 'dog', 'dog'),
        row('case-3', 'alpha', 'bird', 'bird '),
        row('case-1', 'beta', 'cat', 'cat '),
        row('case-2', 'beta', 'dog', 'dog'),
        row('case-3', 'gamma', 'bird', 'bird'),
    ]


def expected_mixed_summary():
    return {
        'cases': 3,
        'correct_by_variant': {'alpha': 2, 'beta': 1, 'gamma': 2},
        'all_correct': 1,
        'any_correct': 3,
        'inconsistent': 2,
        'pairwise': [
            {'left': 'alpha', 'right': 'beta', 'left_only': 1, 'right_only': 0},
            {'left': 'alpha', 'right': 'gamma', 'left_only': 1, 'right_only': 1},
            {'left': 'beta', 'right': 'gamma', 'left_only': 0, 'right_only': 1},
        ],
    }


def two_variant_rows():
    return [
        row('c1', 'v1', 'g', 'g'),
        row('c1', 'v2', 'g', 'g'),
        row('c2', 'v1', 'g', 'g'),
        row('c2', 'v2', 'g', 'g'),
    ]


def run_cli(args, stdin_text=None):
    kwargs = {
        'cwd': str(HERE),
        'text': True,
        'capture_output': True,
        'timeout': 20,
    }
    if stdin_text is None:
        kwargs['stdin'] = subprocess.DEVNULL
    else:
        kwargs['input'] = stdin_text
    return subprocess.run(
        [sys.executable, '-B', 'paired_check.py', *args],
        **kwargs,
    )


class SummaryShapeMixin:
    def assertSummaryShape(self, data, *, cases=None, variant_count=None):
        self.assertIsInstance(data, dict)
        self.assertEqual(set(data.keys()), SUMMARY_KEYS)
        self.assertIs(type(data['cases']), int)
        if cases is not None:
            self.assertEqual(data['cases'], cases)

        counts = data['correct_by_variant']
        self.assertIsInstance(counts, dict)
        variants = list(counts.keys())
        self.assertGreaterEqual(len(variants), 2)
        if variant_count is not None:
            self.assertEqual(len(variants), variant_count)
        for variant in variants:
            self.assertIsInstance(variant, str)
            self.assertTrue(variant)
            self.assertIs(type(counts[variant]), int)
            self.assertGreaterEqual(counts[variant], 0)
            self.assertLessEqual(counts[variant], data['cases'])
        self.assertEqual(variants, sorted(variants))

        for field in ('all_correct', 'any_correct', 'inconsistent'):
            self.assertIs(type(data[field]), int)
            self.assertGreaterEqual(data[field], 0)
            self.assertLessEqual(data[field], data['cases'])
        self.assertLessEqual(data['all_correct'], data['any_correct'])

        pairs = data['pairwise']
        self.assertIsInstance(pairs, list)
        expected_pairs = [
            (variants[i], variants[j])
            for i in range(len(variants))
            for j in range(i + 1, len(variants))
        ]
        self.assertEqual(len(pairs), len(expected_pairs))
        for item, (left, right) in zip(pairs, expected_pairs):
            self.assertIsInstance(item, dict)
            self.assertEqual(
                set(item.keys()),
                {'left', 'right', 'left_only', 'right_only'},
            )
            self.assertEqual((item['left'], item['right']), (left, right))
            self.assertIs(type(item['left_only']), int)
            self.assertIs(type(item['right_only']), int)
            self.assertGreaterEqual(item['left_only'], 0)
            self.assertGreaterEqual(item['right_only'], 0)
            self.assertLessEqual(item['left_only'], data['cases'])
            self.assertLessEqual(item['right_only'], data['cases'])
            both = counts[left] - item['left_only']
            self.assertGreaterEqual(both, 0)
            self.assertEqual(both, counts[right] - item['right_only'])


class SummarizeTests(SummaryShapeMixin, unittest.TestCase):
    def test_mixed_unordered_generator_and_extra_fields(self):
        result = paired_check.summarize(iter(mixed_rows()))
        self.assertEqual(result, expected_mixed_summary())
        self.assertEqual(
            list(result['correct_by_variant'].keys()),
            ['alpha', 'beta', 'gamma'],
        )
        self.assertSummaryShape(result, cases=3, variant_count=3)

    def test_all_correct_only(self):
        rows = [
            row('one', 'beta', 'yes', 'yes'),
            row('two', 'alpha', 'no', 'no'),
            row('one', 'alpha', 'yes', 'yes'),
            row('two', 'beta', 'no', 'no'),
        ]
        result = paired_check.summarize(rows)
        expected = {
            'cases': 2,
            'correct_by_variant': {'alpha': 2, 'beta': 2},
            'all_correct': 2,
            'any_correct': 2,
            'inconsistent': 0,
            'pairwise': [
                {'left': 'alpha', 'right': 'beta', 'left_only': 0, 'right_only': 0},
            ],
        }
        self.assertEqual(result, expected)
        self.assertSummaryShape(result, cases=2, variant_count=2)

    def test_all_wrong_only_and_empty_prediction(self):
        rows = [
            row('empty', 'v2', 'g', ''),
            row('space', 'v1', 'h', 'h '),
            row('empty', 'v1', 'g', ''),
            row('space', 'v2', 'h', 'h '),
        ]
        result = paired_check.summarize(rows)
        expected = {
            'cases': 2,
            'correct_by_variant': {'v1': 0, 'v2': 0},
            'all_correct': 0,
            'any_correct': 0,
            'inconsistent': 0,
            'pairwise': [
                {'left': 'v1', 'right': 'v2', 'left_only': 0, 'right_only': 0},
            ],
        }
        self.assertEqual(result, expected)
        self.assertSummaryShape(result, cases=2, variant_count=2)

    def test_empty_input_raises_value_error(self):
        with self.assertRaises(ValueError):
            paired_check.summarize([])
        with self.assertRaises(ValueError):
            paired_check.summarize(iter(()))

    def test_malformed_rows_raise_value_error(self):
        valid_other = [
            row('c1', 'v2', 'g', 'g'),
            row('c2', 'v1', 'g', 'g'),
            row('c2', 'v2', 'g', 'g'),
        ]
        bad_rows = [
            'not a dict',
            {},
            {'case': 'c1', 'variant': 'v1', 'gold': 'g'},
            {'case': 'c1', 'variant': 'v1', 'gold': 'g', 'prediction': 'g'},
            {'case': 'c1', 'variant': 'v1', 'label': 'g', 'pred': 'g'},
            row('', 'v1', 'g', 'g'),
            row('c1', '', 'g', 'g'),
            row('c1', 'v1', '', 'g'),
            row('c1', 'v1', 'g', None),
            {'case': 1, 'variant': 'v1', 'gold': 'g', 'pred': 'g'},
            {'case': 'c1', 'variant': 2, 'gold': 'g', 'pred': 'g'},
            {'case': 'c1', 'variant': 'v1', 'gold': 3, 'pred': 'g'},
            {'case': 'c1', 'variant': 'v1', 'gold': 'g', 'pred': ['g']},
        ]
        for bad in bad_rows:
            with self.subTest(bad=repr(bad)):
                with self.assertRaises(ValueError):
                    paired_check.summarize([bad, *valid_other])

    def test_structural_violations_raise_value_error(self):
        valid = two_variant_rows()
        violations = {
            'single_variant': [
                row('c1', 'v1', 'g', 'g'),
                row('c2', 'v1', 'g', 'g'),
            ],
            'duplicate_same': valid + [row('c1', 'v1', 'g', 'g')],
            'duplicate_conflicting': valid + [row('c1', 'v1', 'g', 'other')],
            'missing_combination': valid[:-1],
            'extra_variant_in_one_case': [
                row('c1', 'v1', 'g', 'g'),
                row('c1', 'v2', 'g', 'g'),
                row('c2', 'v1', 'g', 'g'),
                row('c2', 'v3', 'g', 'g'),
            ],
            'gold_mismatch_same_case': [
                row('c1', 'v1', 'g', 'g'),
                row('c1', 'v2', 'h', 'g'),
                row('c2', 'v1', 'g', 'g'),
                row('c2', 'v2', 'g', 'g'),
            ],
            'inconsistent_variant_sets': [
                row('c1', 'v1', 'g', 'g'),
                row('c1', 'v2', 'g', 'g'),
                row('c2', 'v1', 'g', 'g'),
            ],
        }
        for name, rows in violations.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    paired_check.summarize(rows)


class CliTests(SummaryShapeMixin, unittest.TestCase):
    def assertFailure(self, proc, secrets=()):
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue(proc.stderr.strip())
        self.assertEqual(proc.stdout.strip(), '')
        combined = proc.stdout + proc.stderr
        for secret in secrets:
            self.assertNotIn(secret, combined)

    def test_cli_demo(self):
        proc = run_cli(['--demo'])
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, '')
        data = json.loads(proc.stdout)
        self.assertSummaryShape(data, cases=2, variant_count=3)

    def test_cli_stdin_valid(self):
        rows = mixed_rows()
        payload = json.dumps(rows)
        proc = run_cli(['-'], payload)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, '')
        data = json.loads(proc.stdout)
        self.assertEqual(data, expected_mixed_summary())
        self.assertEqual(data, paired_check.summarize(rows))
        self.assertSummaryShape(data, cases=3, variant_count=3)
        self.assertEqual(
            list(data['correct_by_variant'].keys()),
            ['alpha', 'beta', 'gamma'],
        )
        for case_id in ('case-1', 'case-2', 'case-3'):
            self.assertNotIn(case_id, proc.stdout)

    def test_cli_stdin_failures_do_not_echo_samples(self):
        secret_case = 'SECRET_CASE_7d1a'
        secret_gold = 'SECRET_GOLD_7d1a'
        secret_pred = 'SECRET_PRED_7d1a'
        bad_rows = [
            row(secret_case, 'v1', secret_gold, secret_pred),
            row(secret_case, 'v2', 'OTHER_GOLD', secret_pred),
        ]
        payloads = [
            ('empty', ''),
            ('malformed_json', 'not-json ' + secret_case + ' {'),
            ('semantic_error', json.dumps(bad_rows)),
        ]
        for name, payload in payloads:
            with self.subTest(name=name):
                proc = run_cli(['-'], payload)
                self.assertFailure(
                    proc,
                    (secret_case, secret_gold, secret_pred),
                )


if __name__ == '__main__':
    unittest.main()
