'''Paired cross-variant prediction checker.'''
from __future__ import annotations

import json
import sys
from itertools import combinations
from typing import Any, Iterable

_REQUIRED = ('case', 'variant', 'gold', 'pred')


def summarize(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    '''Validate rows and return the fixed summary dictionary.'''
    try:
        iterator = iter(rows)
    except TypeError:
        raise ValueError('rows must be an iterable of row objects') from None

    by_case: dict[str, dict[str, str]] = {}
    golds: dict[str, str] = {}
    all_variants: set[str] = set()
    for row in iterator:
        if not isinstance(row, dict):
            raise ValueError('each row must be an object')
        if any(key not in row for key in _REQUIRED):
            raise ValueError('row is missing a required field')
        case, variant, gold, pred = (row[key] for key in _REQUIRED)
        if not all(isinstance(item, str) for item in (case, variant, gold, pred)):
            raise ValueError('required fields must be strings')
        if not case or not variant or not gold:
            raise ValueError('case, variant, and gold must be non-empty')
        if case in golds and golds[case] != gold:
            raise ValueError('rows for a case must share one gold')
        if case not in by_case:
            by_case[case], golds[case] = {}, gold
        variants = by_case[case]
        if variant in variants:
            raise ValueError('duplicate case/variant row')
        variants[variant] = pred
        all_variants.add(variant)

    if not by_case:
        raise ValueError('input contains no rows')
    variant_list = sorted(all_variants)
    if len(variant_list) < 2:
        raise ValueError('at least two variants are required')
    expected = set(variant_list)
    if any(set(variants) != expected for variants in by_case.values()):
        raise ValueError('each case must contain the same complete variant set')

    correct = {variant: 0 for variant in variant_list}
    pairs = list(combinations(variant_list, 2))
    pair_counts = {pair: [0, 0] for pair in pairs}
    all_correct = any_correct = inconsistent = 0
    for case, variants in by_case.items():
        gold = golds[case]
        flags = {variant: variants[variant] == gold for variant in variant_list}
        all_correct += int(all(flags.values()))
        any_correct += int(any(flags.values()))
        inconsistent += int(len(set(variants.values())) > 1)
        for variant, hit in flags.items():
            correct[variant] += int(hit)
        for left, right in pairs:
            counts = pair_counts[(left, right)]
            if flags[left] and not flags[right]:
                counts[0] += 1
            elif flags[right] and not flags[left]:
                counts[1] += 1

    pairwise = [
        {'left': left, 'right': right, 'left_only': pair_counts[(left, right)][0],
         'right_only': pair_counts[(left, right)][1]}
        for left, right in pairs
    ]
    return {'cases': len(by_case), 'correct_by_variant': correct,
            'all_correct': all_correct, 'any_correct': any_correct,
            'inconsistent': inconsistent, 'pairwise': pairwise}


def _demo_rows() -> list[dict[str, str]]:
    return [
        {'case': 'demo-1', 'variant': 'canonical', 'gold': 'cat', 'pred': 'cat'},
        {'case': 'demo-1', 'variant': 'padded', 'gold': 'cat', 'pred': ' cat '},
        {'case': 'demo-1', 'variant': 'upper', 'gold': 'cat', 'pred': 'CAT'},
        {'case': 'demo-2', 'variant': 'canonical', 'gold': 'dog', 'pred': 'dog'},
        {'case': 'demo-2', 'variant': 'padded', 'gold': 'dog', 'pred': 'dog'},
        {'case': 'demo-2', 'variant': 'upper', 'gold': 'dog', 'pred': 'dog'},
    ]


def _load(source: str) -> Any:
    if source == '-':
        return json.load(sys.stdin)
    with open(source, 'r', encoding='utf-8') as handle:
        return json.load(handle)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args == ['--demo']:
        rows = _demo_rows()
    elif len(args) == 1 and args[0] != '--demo':
        try:
            rows = _load(args[0])
        except json.JSONDecodeError as exc:
            print(f'error: invalid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}', file=sys.stderr)
            return 2
        except (OSError, UnicodeError):
            print('error: could not read JSON input', file=sys.stderr)
            return 2
    else:
        print('usage: python paired_check.py FILE | - | --demo', file=sys.stderr)
        return 2
    try:
        summary = summarize(rows)
    except ValueError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, separators=(',', ':')))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())