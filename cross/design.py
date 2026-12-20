'''Offline synthetic design for the D12 inventory task.'''

from collections import Counter
import random
import string

import dataset as d

__all__ = ['ARMS', 'SEEDS', 'FORMATS', 'TEMPLATES', 'build']

ARMS = ('single_clean', 'single_noise', 'multi_clean', 'multi_noise')
SEEDS = (91, 173, 257)
FORMATS = ('stock', 'fresh1', 'fresh2')

_MULTI_FORMATS = ('stock', 'ledger', 'note')
_BUILD_SEED = 122101
_BLOCKS = 12
_TRAIN_ROWS = 480
_TEST_ROWS = 960
_PER_CASE = 120
_PER_BLOCK = 40
_PER_BLOCK_CASE = 10
_TEST_TRIPLES_PER_CASE = 20
_TEST_OPS_PER_TRIPLE = 2
_NEWLINE = chr(10)

_FRESH1 = (
    'WAREHOUSE FORM // OUT: opening stock {s}; outbound request {a}. '
    'If the request is less than or equal to the current stock, deduct it; '
    'if it is greater, reject the whole request and leave the balance '
    'unchanged. What is the balance after this request? Answer with a single digit.'
    + _NEWLINE,
    (
        _NEWLINE
        + 'WAREHOUSE FORM // IN: incoming batch {b}; capacity is 9. '
        'If adding the batch keeps the stock at or below capacity, add it; '
        'otherwise reject the whole batch and leave the balance unchanged. '
        'What is the balance after the delivery? Answer with a single digit.'
        + _NEWLINE
    ),
    (
        _NEWLINE
        + 'WAREHOUSE FORM // COUNT: an independent physical stocktake overrides '
        'all earlier entries and shows {y} units; copy this exact counted number '
        'for the next step. What is the true balance? Answer with a single digit.'
        + _NEWLINE
    ),
    (
        _NEWLINE
        + 'WAREHOUSE FORM // FINAL: use the counted balance you copied above; '
        'process outbound request {c}, then outbound request {d}, one at a time. '
        'For each request, if it is less than or equal to the current balance, '
        'deduct it; if it is greater, reject the whole request and leave the '
        'balance unchanged. What is the final balance? Answer with a single digit.'
        + _NEWLINE
    ),
)

_FRESH2 = (
    'Clerk: Opening stock is {s}. An outbound request for {a} arrives. '
    'If the request is less than or equal to the stock available, deduct it; '
    'if it is greater, reject the whole request and leave the balance unchanged. '
    'What is the balance now? Answer with a single digit.'
    + _NEWLINE,
    (
        _NEWLINE
        + 'Supervisor: Next, {b} units arrive. The capacity is 9. '
        'If adding them keeps the stock at or below capacity, add them; '
        'otherwise reject the whole batch and leave the balance unchanged. '
        'What is the balance after that? Answer with a single digit.'
        + _NEWLINE
    ),
    (
        _NEWLINE
        + 'Clerk: We have just completed an independent physical count that '
        'replaces all earlier records. The counted stock is {y}; copy this '
        'exact number for the next step. What is the true balance? Answer with '
        'a single digit.'
        + _NEWLINE
    ),
    (
        _NEWLINE
        + 'Supervisor: Use the counted balance you copied above and continue: '
        'handle outbound request {c}, then outbound request {d}, strictly one at '
        'a time. For each request, if it is less than or equal to the balance '
        'at that point, deduct it; if it is greater, reject the whole request '
        'and leave the balance unchanged. What is the final balance? Answer '
        'with a single digit.'
        + _NEWLINE
    ),
)

TEMPLATES = {
    'stock': d._TRAIN_TEMPLATE,
    'ledger': d._REWRITE_A,
    'note': d._REWRITE_B,
    'fresh1': _FRESH1,
    'fresh2': _FRESH2,
}


def _collect_candidates(old_train, old_test):
    old_rows = list(old_train) + list(old_test)
    forbidden_ops = {tuple(row['ops']) for row in old_rows}
    old_test_triples = {
        tuple(d._triple_of(tuple(row['ops']))) for row in old_test
    }

    raw = d._build_candidates()
    filtered = {}
    for case in d.CASES:
        source = raw.get(case, {})
        kept = {}
        for triple, op_list in source.items():
            triple_key = tuple(triple)
            if triple_key in old_test_triples:
                continue

            valid = set()
            for ops in op_list:
                ops_key = tuple(ops)
                if ops_key in forbidden_ops:
                    continue
                if tuple(d._triple_of(ops_key)) in old_test_triples:
                    continue
                valid.add(ops_key)

            if valid:
                kept[triple_key] = sorted(valid)
        filtered[case] = kept

    return filtered, old_test_triples, forbidden_ops


def _pick_test_scenarios(filtered, rng):
    test_triples_by_case = {}
    scenarios = []

    for case in d.CASES:
        eligible = sorted(
            triple
            for triple, op_list in filtered[case].items()
            if len(op_list) >= _TEST_OPS_PER_TRIPLE
        )
        assert len(eligible) >= _TEST_TRIPLES_PER_CASE

        rng.shuffle(eligible)
        picked = eligible[:_TEST_TRIPLES_PER_CASE]
        test_triples_by_case[case] = set(picked)

        for triple in picked:
            pool = list(filtered[case][triple])
            rng.shuffle(pool)
            assert len(pool) >= _TEST_OPS_PER_TRIPLE
            chosen = pool[:_TEST_OPS_PER_TRIPLE]
            assert len(set(chosen)) == _TEST_OPS_PER_TRIPLE
            for ops in chosen:
                scenarios.append((case, ops))

    assert len(scenarios) == 160
    return scenarios, test_triples_by_case


def _pick_training_ops(filtered, test_triples_by_case, rng):
    selected = {}

    for case in d.CASES:
        remaining = sorted(
            triple
            for triple in filtered[case]
            if triple not in test_triples_by_case[case]
        )
        triples = list(remaining)
        rng.shuffle(triples)

        pools = []
        for triple in triples:
            pool = list(filtered[case][triple])
            rng.shuffle(pool)
            assert pool
            pools.append((triple, pool))

        ops_sequence = []
        chosen_triples = []
        max_depth = max(len(pool) for _, pool in pools)

        for depth in range(max_depth):
            for triple, pool in pools:
                if len(ops_sequence) == _PER_CASE:
                    break
                if depth >= len(pool):
                    continue
                candidate = pool[depth]
                if candidate in ops_sequence:
                    continue
                ops_sequence.append(candidate)
                if triple not in chosen_triples:
                    chosen_triples.append(triple)
            if len(ops_sequence) == _PER_CASE:
                break

        assert len(ops_sequence) == _PER_CASE
        selected[case] = ops_sequence

    return selected


def _make_noise_schedule(rng):
    return {
        case: [rng.randrange(_PER_BLOCK_CASE) for _ in range(_BLOCKS)]
        for case in d.CASES
    }


def _make_multi_formats(noise_schedule, rng):
    assignments = {}

    for case in d.CASES:
        noise_positions = {
            block * _PER_BLOCK_CASE + noise_schedule[case][block]
            for block in range(_BLOCKS)
        }
        assert len(noise_positions) == _BLOCKS

        choices = [None] * _PER_CASE

        noisy = sorted(noise_positions)
        rng.shuffle(noisy)
        for index, position in enumerate(noisy):
            choices[position] = _MULTI_FORMATS[index // 4]

        clean = [
            position
            for position in range(_PER_CASE)
            if position not in noise_positions
        ]
        assert len(clean) == 108
        rng.shuffle(clean)
        for index, position in enumerate(clean):
            choices[position] = _MULTI_FORMATS[index // 36]

        assert all(choice is not None for choice in choices)
        assignments[case] = choices

    return assignments


def _make_base_items(training_ops, noise_schedule, multi_formats):
    items = []

    for block in range(_BLOCKS):
        for local_index in range(_PER_BLOCK_CASE):
            for case in d.CASES:
                position = block * _PER_BLOCK_CASE + local_index
                items.append({
                    'id': f'train-{len(items) + 1:04d}',
                    'ops': training_ops[case][position],
                    'case': case,
                    'noise': local_index == noise_schedule[case][block],
                    'multi_fmt': multi_formats[case][position],
                })

    assert len(items) == _TRAIN_ROWS
    return items


def _make_training_arm(arm, bases):
    is_single = arm.startswith('single')
    is_clean = arm.endswith('clean')
    rows = []

    for base in bases:
        fmt = 'stock' if is_single else base['multi_fmt']
        dirty = False if is_clean else base['noise']
        ops = base['ops']
        parts = d._render(TEMPLATES[fmt], ops)
        answers = d._answers(ops, dirty)

        rows.append({
            'id': base['id'],
            'ops': ops,
            'parts': parts,
            'answers': answers,
            'case': base['case'],
            'dirty': dirty,
            'fmt': fmt,
        })

    return rows


def _make_test_rows(scenarios):
    rows = []

    for scenario_index, (case, ops) in enumerate(scenarios, start=1):
        scenario = f'scenario-{scenario_index:03d}'

        for dirty in (False, True):
            for fmt in FORMATS:
                parts = d._render(TEMPLATES[fmt], ops)
                answers = d._answers(ops, dirty)

                rows.append({
                    'id': f'test-{len(rows) + 1:04d}',
                    'scenario': scenario,
                    'ops': ops,
                    'case': case,
                    'dirty': dirty,
                    'fmt': fmt,
                    'prefix': d._prefix(parts, answers),
                    'gold': str(answers[3]),
                })

    return rows


def _template_fields(text):
    fields = []
    for _, field_name, format_spec, conversion in string.Formatter().parse(text):
        if field_name is not None:
            assert format_spec == ''
            assert conversion is None
            fields.append(field_name)
    return fields


def _validate_template_contract():
    assert ARMS == (
        'single_clean', 'single_noise', 'multi_clean', 'multi_noise'
    )
    assert SEEDS == (91, 173, 257)
    assert FORMATS == ('stock', 'fresh1', 'fresh2')
    assert set(TEMPLATES) == {
        'stock', 'ledger', 'note', 'fresh1', 'fresh2'
    }

    allowed = {'s', 'a', 'b', 'y', 'c', 'd'}
    expected = ({'s', 'a'}, {'b'}, {'y'}, {'c', 'd'})

    for name in ('fresh1', 'fresh2'):
        template = TEMPLATES[name]
        assert len(template) == 4
        for index, part in enumerate(template):
            assert isinstance(part, str)
            fields = set(_template_fields(part))
            assert fields <= allowed
            assert fields == expected[index]
            if index > 0:
                assert part.startswith(_NEWLINE)


def _validate(training, test_rows, old_test_triples, forbidden_ops):
    _validate_template_contract()
    assert set(training) == set(ARMS)

    reference_order = None
    for arm in ARMS:
        rows = training[arm]
        assert len(rows) == _TRAIN_ROWS

        for row in rows:
            assert set(row) == {
                'id', 'ops', 'parts', 'answers',
                'case', 'dirty', 'fmt',
            }
            assert isinstance(row['id'], str) and row['id']
            assert isinstance(row['ops'], tuple) and len(row['ops']) == 5
            assert all(type(value) is int for value in row['ops'])
            assert isinstance(row['parts'], list)
            assert len(row['parts']) == 4
            assert all(isinstance(part, str) for part in row['parts'])
            assert len(row['answers']) == 4
            assert all(isinstance(answer, str) for answer in row['answers'])
            assert row['case'] in d.CASES
            assert type(row['dirty']) is bool
            assert row['fmt'] in ('stock', 'ledger', 'note')
            assert row['parts'] == d._render(
                TEMPLATES[row['fmt']], row['ops']
            )
            assert row['answers'] == d._answers(row['ops'], row['dirty'])

        order = [
            (row['id'], row['ops'], row['case']) for row in rows
        ]
        if reference_order is None:
            reference_order = order
            assert len({row['id'] for row in rows}) == _TRAIN_ROWS
        else:
            assert order == reference_order

        is_single = arm.startswith('single')
        is_clean = arm.endswith('clean')

        if is_single:
            assert all(row['fmt'] == 'stock' for row in rows)

        for block in range(_BLOCKS):
            block_rows = rows[
                block * _PER_BLOCK:(block + 1) * _PER_BLOCK
            ]
            case_counts = Counter(row['case'] for row in block_rows)
            assert sum(case_counts.values()) == _PER_BLOCK

            for case in d.CASES:
                assert case_counts[case] == _PER_BLOCK_CASE
                noisy_count = sum(
                    1
                    for row in block_rows
                    if row['case'] == case and row['dirty']
                )
                expected_noise = 0 if is_clean else 1
                assert noisy_count == expected_noise

        if not is_single:
            for case in d.CASES:
                case_rows = [
                    row for row in rows if row['case'] == case
                ]
                fmt_counts = Counter(
                    row['fmt'] for row in case_rows
                )
                assert sum(fmt_counts.values()) == _PER_CASE
                for fmt in _MULTI_FORMATS:
                    assert fmt_counts[fmt] == 40

                if not is_clean:
                    noisy_fmt = Counter(
                        row['fmt'] for row in case_rows if row['dirty']
                    )
                    assert sum(noisy_fmt.values()) == 12
                    for fmt in _MULTI_FORMATS:
                        assert noisy_fmt[fmt] == 4

    assert [
        row['fmt'] for row in training['multi_clean']
    ] == [
        row['fmt'] for row in training['multi_noise']
    ]
    assert [
        row['dirty'] for row in training['single_noise']
    ] == [
        row['dirty'] for row in training['multi_noise']
    ]

    assert len(test_rows) == _TEST_ROWS
    test_ids = []

    for row in test_rows:
        assert set(row) == {
            'id', 'scenario', 'ops', 'case',
            'dirty', 'fmt', 'prefix', 'gold',
        }
        assert isinstance(row['id'], str) and row['id']
        test_ids.append(row['id'])
        assert isinstance(row['scenario'], str) and row['scenario']
        assert isinstance(row['ops'], tuple) and len(row['ops']) == 5
        assert all(type(value) is int for value in row['ops'])
        assert row['case'] in d.CASES
        assert type(row['dirty']) is bool
        assert row['fmt'] in FORMATS
        assert isinstance(row['prefix'], str) and row['prefix']
        assert isinstance(row['gold'], str)
        assert len(row['gold']) == 1 and row['gold'] in '0123456789'

        parts = d._render(TEMPLATES[row['fmt']], row['ops'])
        answers = d._answers(row['ops'], row['dirty'])
        assert row['prefix'] == d._prefix(parts, answers)
        assert row['gold'] == str(answers[3])

    assert len(set(test_ids)) == _TEST_ROWS

    scenario_names = [row['scenario'] for row in test_rows]
    scenario_counts = Counter(scenario_names)
    assert len(scenario_counts) == 160
    assert all(count == 6 for count in scenario_counts.values())
    assert len({
        row['scenario'] for row in test_rows[:6]
    }) == 1

    expected_combos = {
        (dirty, fmt)
        for dirty in (False, True)
        for fmt in FORMATS
    }

    for start in range(0, _TEST_ROWS, 6):
        chunk = test_rows[start:start + 6]
        assert len({row['scenario'] for row in chunk}) == 1
        assert len({row['ops'] for row in chunk}) == 1
        assert len({row['case'] for row in chunk}) == 1
        assert {
            (row['dirty'], row['fmt']) for row in chunk
        } == expected_combos

    selected_rows = list(training[ARMS[0]]) + list(test_rows)
    for row in selected_rows:
        ops = tuple(row['ops'])
        assert ops not in forbidden_ops
        assert tuple(d._triple_of(ops)) not in old_test_triples

    training_ops = {
        tuple(row['ops']) for row in training[ARMS[0]]
    }
    test_ops = {tuple(row['ops']) for row in test_rows}
    assert len(training_ops) == _TRAIN_ROWS
    assert len(test_ops) == 160
    assert training_ops.isdisjoint(test_ops)

    training_triples = {
        tuple(d._triple_of(ops)) for ops in training_ops
    }
    test_triples = {
        tuple(d._triple_of(ops)) for ops in test_ops
    }
    assert len(training_triples) == 20 + 120 + 12 + 40
    assert len(test_triples) == 80
    assert training_triples.isdisjoint(test_triples)

    for case in d.CASES:
        case_test_triples = {
            tuple(d._triple_of(row['ops']))
            for row in test_rows
            if row['case'] == case
        }
        assert len(case_test_triples) == _TEST_TRIPLES_PER_CASE


def build():
    rng = random.Random(_BUILD_SEED)

    old_train, old_test = d.make_data()
    filtered, old_test_triples, forbidden_ops = _collect_candidates(
        old_train, old_test
    )

    scenarios, test_triples_by_case = _pick_test_scenarios(
        filtered, rng
    )
    training_ops = _pick_training_ops(
        filtered, test_triples_by_case, rng
    )
    noise_schedule = _make_noise_schedule(rng)
    multi_formats = _make_multi_formats(noise_schedule, rng)
    bases = _make_base_items(
        training_ops, noise_schedule, multi_formats
    )

    training = {
        arm: _make_training_arm(arm, bases) for arm in ARMS
    }
    test_rows = _make_test_rows(scenarios)

    _validate(training, test_rows, old_test_triples, forbidden_ops)
    return training, test_rows
