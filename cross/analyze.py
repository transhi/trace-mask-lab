#!/usr/bin/env python3
'''Analyze offline trial predictions for the inventory design experiment.'''

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import design

CASES = ('EE', 'ER', 'RE', 'RR')
BASE_ARM = 'base'
BASE_SEED = 0
FRESH_FORMATS = ('fresh1', 'fresh2')
N_SCENARIOS = 160
EXPECTED_TEST_ROWS = 960
EXPECTED_MODELS = 13
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 20240517
VALID_DIGITS = frozenset('0123456789')

ARMS = tuple(design.ARMS)
SEEDS = tuple(design.SEEDS)
FORMATS = tuple(design.FORMATS)

CONTRASTS = (
    ('multi_noise_minus_single_noise', 'multi_noise', 'single_noise'),
    ('multi_clean_minus_single_clean', 'multi_clean', 'single_clean'),
    ('multi_noise_minus_multi_clean', 'multi_noise', 'multi_clean'),
    ('single_noise_minus_single_clean', 'single_noise', 'single_clean'),
)


class AnalysisError(Exception):
    '''Raised when trial inputs fail validation.'''


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AnalysisError(message)


def _reject_json_constant(value: str) -> None:
    raise ValueError(f'non-standard JSON constant: {value}')


def _load_json(path: Path) -> Any:
    try:
        with path.open('r', encoding='utf-8') as handle:
            return json.load(handle, parse_constant=_reject_json_constant)
    except (OSError, ValueError) as exc:
        raise AnalysisError(f'cannot read JSON file {path}: {exc}') from exc


def _json_clone(value: Any) -> Any:
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        return json.loads(encoded, parse_constant=_reject_json_constant)
    except (TypeError, ValueError) as exc:
        raise AnalysisError(f'design output is not JSON-compatible: {exc}') from exc


def _model_configs() -> list[tuple[str, int]]:
    configs = [(BASE_ARM, BASE_SEED)]
    configs.extend((arm, seed) for arm in ARMS for seed in SEEDS)
    return configs


def _load_and_check_test(
    root: Path,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[tuple[bool, str], dict[str, Any]]],
]:
    data = _load_json(root / 'data.json')
    _require(type(data) is dict, 'data.json must contain a JSON object')
    _require('test' in data, 'data.json has no test field')

    _, built_test = design.build()
    _require(type(built_test) is list, 'design.build()[1] must be a list')
    _require(
        data['test'] == _json_clone(built_test),
        'data.json test does not strictly match design.build()[1]',
    )
    return _validate_test(data['test'])


def _validate_test(
    rows: Any,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[tuple[bool, str], dict[str, Any]]],
]:
    _require(
        type(rows) is list and len(rows) == EXPECTED_TEST_ROWS,
        f'test must contain exactly {EXPECTED_TEST_ROWS} rows',
    )

    by_id: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    required = ('id', 'scenario', 'ops', 'case', 'dirty', 'fmt', 'prefix', 'gold')

    for index, row in enumerate(rows):
        _require(type(row) is dict, f'test row {index} must be an object')
        for key in required:
            _require(key in row, f'test row {index} is missing key {key}')

        row_id = row['id']
        scenario = row['scenario']
        ops = row['ops']
        case = row['case']
        dirty = row['dirty']
        fmt = row['fmt']
        prefix = row['prefix']
        gold = row['gold']

        _require(
            type(row_id) is str and row_id != '',
            f'test row {index} has invalid id',
        )
        _require(
            type(scenario) is str and scenario != '',
            f'test row {index} has invalid scenario',
        )
        _require(
            type(ops) is list and len(ops) == 5 and all(type(x) is int for x in ops),
            f'test row {index} has invalid ops',
        )
        _require(
            type(case) is str and case in CASES,
            f'test row {index} has invalid case',
        )
        _require(
            type(dirty) is bool,
            f'test row {index} has invalid dirty flag',
        )
        _require(
            type(fmt) is str and fmt in FORMATS,
            f'test row {index} has invalid format',
        )
        _require(type(prefix) is str, f'test row {index} has invalid prefix')
        _require(
            type(gold) is str and len(gold) == 1 and gold in VALID_DIGITS,
            f'test row {index} has invalid gold answer',
        )
        _require(row_id not in by_id, f'duplicate test id: {row_id}')

        by_id[row_id] = row
        grouped[scenario].append(row)

    _require(
        len(grouped) == N_SCENARIOS,
        f'test must contain exactly {N_SCENARIOS} scenarios',
    )
    expected_combos = {
        (dirty, fmt)
        for dirty in (False, True)
        for fmt in FORMATS
    }
    scenario_views: dict[str, dict[tuple[bool, str], dict[str, Any]]] = {}

    for scenario, scenario_rows in grouped.items():
        _require(
            len(scenario_rows) == 6,
            f'scenario {scenario} must have exactly 6 rows',
        )
        base_ops = scenario_rows[0]['ops']
        base_case = scenario_rows[0]['case']
        view: dict[tuple[bool, str], dict[str, Any]] = {}

        for row in scenario_rows:
            _require(
                row['ops'] == base_ops,
                f'scenario {scenario} has inconsistent ops',
            )
            _require(
                row['case'] == base_case,
                f'scenario {scenario} has inconsistent case',
            )
            combo = (row['dirty'], row['fmt'])
            _require(
                combo not in view,
                f'scenario {scenario} has duplicate format/dirty row',
            )
            view[combo] = row

        _require(
            set(view) == expected_combos,
            f'scenario {scenario} does not cover both dirty values and all formats',
        )
        scenario_views[scenario] = view

    return by_id, scenario_views


def _load_predictions(
    path: Path,
    test_by_id: dict[str, dict[str, Any]],
) -> dict[tuple[str, str, int], str]:
    configs = _model_configs()
    _require(
        len(configs) == EXPECTED_MODELS,
        'unexpected number of model configurations',
    )
    config_set = set(configs)
    expected_total = len(test_by_id) * len(configs)
    predictions: dict[tuple[str, str, int], str] = {}
    row_count = 0

    try:
        with path.open('r', encoding='utf-8') as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                row_count += 1
                line = raw_line.strip()
                _require(
                    line != '',
                    f'empty prediction line at line {line_number}',
                )
                try:
                    record = json.loads(
                        line,
                        parse_constant=_reject_json_constant,
                    )
                except ValueError as exc:
                    raise AnalysisError(
                        f'invalid JSON in predictions line {line_number}: {exc}'
                    ) from exc

                _require(
                    type(record) is dict,
                    f'prediction line {line_number} must be an object',
                )
                for key in ('id', 'arm', 'seed', 'token', 'pred', 'p_gold'):
                    _require(
                        key in record,
                        f'prediction line {line_number} is missing key {key}',
                    )

                row_id = record['id']
                arm = record['arm']
                seed = record['seed']
                token = record['token']
                pred = record['pred']
                p_gold = record['p_gold']

                _require(
                    type(row_id) is str and row_id in test_by_id,
                    f'prediction line {line_number} has unknown id',
                )
                _require(
                    type(arm) is str,
                    f'prediction line {line_number} has invalid arm',
                )
                _require(
                    type(seed) is int,
                    f'prediction line {line_number} has invalid seed',
                )
                _require(
                    (arm, seed) in config_set,
                    f'prediction line {line_number} has unsupported arm/seed pair',
                )
                _require(
                    type(token) is int,
                    f'prediction line {line_number} has invalid token count',
                )
                _require(
                    type(pred) is str,
                    f'prediction line {line_number} has invalid pred',
                )
                _require(
                    type(p_gold) is float
                    and math.isfinite(p_gold)
                    and 0.0 <= p_gold <= 1.0,
                    f'prediction line {line_number} has invalid p_gold',
                )

                key = (row_id, arm, seed)
                _require(
                    key not in predictions,
                    f'duplicate prediction row for id={row_id}, arm={arm}, seed={seed}',
                )
                predictions[key] = pred
    except (OSError, UnicodeError) as exc:
        raise AnalysisError(
            f'cannot read predictions file {path}: {exc}'
        ) from exc

    _require(
        row_count == expected_total,
        f'predictions must contain {expected_total} rows, found {row_count}',
    )
    _require(
        len(predictions) == expected_total,
        'predictions do not cover the required grid exactly',
    )

    for row_id in test_by_id:
        for arm, seed in configs:
            _require(
                (row_id, arm, seed) in predictions,
                f'missing prediction for id={row_id}, arm={arm}, seed={seed}',
            )

    return predictions


def _bounded_number(value: float) -> float:
    _require(math.isfinite(value), 'non-finite statistic')
    _require(
        -1.0 - 1e-12 <= value <= 1.0 + 1e-12,
        f'statistic outside [-1, 1]: {value}',
    )
    if value < -1.0:
        value = -1.0
    elif value > 1.0:
        value = 1.0
    rounded = round(value, 12)
    return 0.0 if rounded == 0.0 else rounded


def _build_performance(
    scenario_views: dict[str, dict[tuple[bool, str], dict[str, Any]]],
    predictions: dict[tuple[str, str, int], str],
) -> tuple[
    dict[tuple[str, int, bool, str], tuple[float, float, float]],
    list[dict[str, Any]],
]:
    performance: dict[
        tuple[str, int, bool, str],
        tuple[float, float, float],
    ] = {}
    groups: list[dict[str, Any]] = []

    for arm, seed in _model_configs():
        for dirty in (False, True):
            counts = {
                'stock': 0,
                'fresh1': 0,
                'fresh2': 0,
                'all3': 0,
            }
            invalid_count = 0

            for scenario, view in scenario_views.items():
                hits: dict[str, bool] = {}
                for fmt in FORMATS:
                    test_row = view[(dirty, fmt)]
                    pred = predictions[(test_row['id'], arm, seed)]
                    hit = pred == test_row['gold']
                    hits[fmt] = hit
                    counts[fmt] += int(hit)
                    if pred not in VALID_DIGITS:
                        invalid_count += 1

                all_three = (
                    hits['stock']
                    and hits['fresh1']
                    and hits['fresh2']
                )
                counts['all3'] += int(all_three)
                fresh_score = (
                    int(hits['fresh1']) + int(hits['fresh2'])
                ) / 2.0
                performance[(arm, seed, dirty, scenario)] = (
                    fresh_score,
                    1.0 if hits['stock'] else 0.0,
                    1.0 if all_three else 0.0,
                )

            groups.append({
                'arm': arm,
                'seed': seed,
                'dirty': dirty,
                'stock': counts['stock'],
                'fresh1': counts['fresh1'],
                'fresh2': counts['fresh2'],
                'all3': counts['all3'],
                'invalid': invalid_count,
            })

    return performance, groups


def _mean_difference(
    performance: dict[
        tuple[str, int, bool, str],
        tuple[float, float, float],
    ],
    scenarios: list[str],
    treatment: str,
    control: str,
    seed: int,
    dirty: bool,
    metric_index: int,
) -> float:
    total = 0.0
    for scenario in scenarios:
        treatment_value = performance[
            (treatment, seed, dirty, scenario)
        ][metric_index]
        control_value = performance[
            (control, seed, dirty, scenario)
        ][metric_index]
        total += treatment_value - control_value
    return total / len(scenarios)


def _metric_summary(
    performance: dict[
        tuple[str, int, bool, str],
        tuple[float, float, float],
    ],
    scenarios: list[str],
    treatment: str,
    control: str,
    dirty: bool,
    metric_index: int,
) -> dict[str, Any]:
    by_seed_raw = [
        (
            seed,
            _mean_difference(
                performance,
                scenarios,
                treatment,
                control,
                seed,
                dirty,
                metric_index,
            ),
        )
        for seed in SEEDS
    ]
    overall_raw = (
        math.fsum(value for _, value in by_seed_raw)
        / len(by_seed_raw)
    )
    return {
        'by_seed': [
            {'seed': seed, 'mean_diff': _bounded_number(value)}
            for seed, value in by_seed_raw
        ],
        'overall': _bounded_number(overall_raw),
    }


def _percentile(sorted_values: list[float], probability: float) -> float:
    _require(
        len(sorted_values) > 0,
        'cannot compute percentile of empty data',
    )
    position = (len(sorted_values) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return (
        sorted_values[lower]
        + (sorted_values[upper] - sorted_values[lower]) * fraction
    )


def _bootstrap_primary_ci(
    performance: dict[
        tuple[str, int, bool, str],
        tuple[float, float, float],
    ],
    scenario_views: dict[str, dict[tuple[bool, str], dict[str, Any]]],
    treatment: str,
    control: str,
    dirty: bool,
) -> list[float]:
    triple_differences: dict[
        tuple[str, int, int, int],
        list[float],
    ] = defaultdict(list)

    for scenario, view in scenario_views.items():
        row = view[(dirty, 'stock')]
        s, a, b, c, demand = row['ops']
        y = (s - a if a <= s else s) + b
        triple_key = (row['case'], y, c, demand)
        for seed in SEEDS:
            difference = (
                performance[(treatment, seed, dirty, scenario)][0]
                - performance[(control, seed, dirty, scenario)][0]
            )
            triple_differences[triple_key].append(difference)

    by_case: dict[str, list[float]] = defaultdict(list)
    for triple_key, values in triple_differences.items():
        _require(
            len(values) == 6,
            f'triple {triple_key} does not have two scenarios and three seeds',
        )
        by_case[triple_key[0]].append(
            math.fsum(values) / len(values)
        )

    for case in CASES:
        _require(
            len(by_case[case]) == 20,
            f'case {case} must contain exactly 20 triples',
        )

    rng = random.Random(BOOTSTRAP_SEED)
    samples: list[float] = []
    for _ in range(BOOTSTRAP_REPLICATES):
        total = 0.0
        for case in CASES:
            values = by_case[case]
            count = len(values)
            for _ in range(20):
                total += values[rng.randrange(count)]
        samples.append(total / (len(CASES) * 20))

    samples.sort()
    low = _percentile(samples, 0.025)
    high = _percentile(samples, 0.975)
    return [_bounded_number(low), _bounded_number(high)]


def _build_contrasts(
    performance: dict[
        tuple[str, int, bool, str],
        tuple[float, float, float],
    ],
    scenario_views: dict[str, dict[tuple[bool, str], dict[str, Any]]],
) -> list[dict[str, Any]]:
    scenarios = list(scenario_views)
    reports: list[dict[str, Any]] = []

    for name, treatment, control in CONTRASTS:
        _require(
            treatment in ARMS and control in ARMS,
            f'contrast uses unknown arm: {name}',
        )
        for dirty in (False, True):
            primary = _metric_summary(
                performance,
                scenarios,
                treatment,
                control,
                dirty,
                0,
            )
            primary['ci95'] = _bootstrap_primary_ci(
                performance,
                scenario_views,
                treatment,
                control,
                dirty,
            )
            reports.append({
                'contrast': name,
                'dirty': dirty,
                'primary': primary,
                'stock': _metric_summary(
                    performance,
                    scenarios,
                    treatment,
                    control,
                    dirty,
                    1,
                ),
                'all3': _metric_summary(
                    performance,
                    scenarios,
                    treatment,
                    control,
                    dirty,
                    2,
                ),
            })

    return reports


def _run(root: Path) -> dict[str, Any]:
    test_by_id, scenario_views = _load_and_check_test(root)
    predictions = _load_predictions(
        root / 'predictions.jsonl',
        test_by_id,
    )
    performance, groups = _build_performance(
        scenario_views,
        predictions,
    )
    contrasts = _build_contrasts(performance, scenario_views)
    return {'groups': groups, 'contrasts': contrasts}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print('usage: python -B analyze.py trial', file=sys.stderr)
        return 2
    try:
        report = _run(Path(argv[1]))
    except AnalysisError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
