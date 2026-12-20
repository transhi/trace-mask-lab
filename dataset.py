'''Synthetic single-SKU inventory logs for Trace Mask Lab.'''

import random

CAPACITY = 9
SEED = 20250309
ARM = ('full', 'drop', 'first', 'trace', 'matched')
ARMS = ARM
CASES = ('EE', 'ER', 'RE', 'RR')
SPLITS = ('same', 'rewrite')

_TRAIN_TEMPLATE = (
    'Inventory log (max 9). Start {s}. Shipment {a}: reject it whole if it exceeds current stock; otherwise subtract it.\nStock after step 1 =\n',
    '\nRestock {b}: if stock plus {b} is at most 9, add {b}; otherwise reject the whole restock.\nStock after step 2 =\n',
    '\nIndependent physical count after step 2 is {y}; copy that exact count as the audited stock.\nAudited stock =\n',
    '\nFrom the audited stock, ship {c} then {d}; reject any shipment larger than the stock at that moment.\nFinal stock =\n',
)

_REWRITE_A = (
    'Stock ledger, capacity 9. Opening balance {s}. Dispatch {a}: subtract it if stock is at least {a}; otherwise refuse the whole dispatch.\nBalance after movement 1 =\n',
    '\nInbound lot {b}: if current stock plus {b} stays within 9, add {b}; otherwise refuse the whole lot.\nBalance after movement 2 =\n',
    '\nA separate verified count after movement 2 equals {y}; copy this measured value exactly into the verified balance.\nVerified balance =\n',
    '\nStarting from the verified balance, process dispatches {c} and {d} in order; refuse any dispatch exceeding stock at that point.\nClosing balance =\n',
)

_REWRITE_B = (
    'Warehouse note (limit 9): begin at {s}. For dispatch {a}, reject it whole when {a} exceeds stock; else deduct it.\nStock after dispatch =\n',
    '\nReceipt {b}: if stock plus {b} is at most 9, add the whole receipt; otherwise reject it whole.\nStock after receipt =\n',
    '\nIndependent stocktake after receipt gives {y} units; copy {y} as the true audited balance.\nAudited balance =\n',
    '\nUse the audited balance for dispatches {c} then {d}, rejecting any dispatch larger than the stock then present.\nFinal balance =\n',
)
_REWRITE_TEMPLATES = (_REWRITE_A, _REWRITE_B)

def _ship(stock, amount):
    return stock - amount if amount <= stock else stock

def _final_case(balance, c, d):
    first_ok = c <= balance
    after_first = balance - c if first_ok else balance
    second_ok = d <= after_first
    final = after_first - d if second_ok else after_first
    case = ('E' if first_ok else 'R') + ('E' if second_ok else 'R')
    return case, final

def _true_y(ops):
    s, a, b, c, d = ops
    return _ship(s, a) + b

def _triple_of(ops):
    s, a, b, c, d = ops
    return (_ship(s, a) + b, c, d)

def _delta_ok(x, delta, b):
    return (1 <= x <= 8 and 1 <= x + delta <= 8
            and x + b <= CAPACITY and x + delta + b <= CAPACITY)

def _valid_deltas(x, b):
    return [delta for delta in (1, -1, 2, -2) if _delta_ok(x, delta, b)]

def _choose_delta(s, a):
    x = _ship(s, a)
    if not (1 <= x <= 8):
        raise ValueError('no valid dirty delta')
    orders = (
        (1, -1, 2, -2),
        (-1, 1, -2, 2),
        (2, -2, 1, -1),
        (-2, 2, -1, 1),
    )
    order = orders[(s * 5 + a * 3) % len(orders)]
    for delta in order:
        if 1 <= x + delta <= 8:
            return delta
    raise ValueError('no valid dirty delta')

def _answers(ops, dirty):
    s, a, b, c, d = ops
    x = _ship(s, a)
    y = x + b
    _, final = _final_case(y, c, d)
    if dirty:
        delta = _choose_delta(s, a)
        return [str(x + delta), str(y + delta), str(y), str(final)]
    return [str(x), str(y), str(y), str(final)]

def _render(template, ops):
    s, a, b, c, d = ops
    y = _ship(s, a) + b
    vals = {'s': s, 'a': a, 'b': b, 'c': c, 'd': d, 'y': y}
    return [segment.format(**vals) for segment in template]

def _prefix(parts, answers):
    return (parts[0] + answers[0] + parts[1] + answers[1]
            + parts[2] + answers[2] + parts[3])

def _build_candidates():
    groups = {case: {} for case in CASES}
    for s in range(1, CAPACITY + 1):
        for a in range(1, CAPACITY + 1):
            x = _ship(s, a)
            if not (1 <= x <= 8):
                continue
            delta = _choose_delta(s, a)
            for b in range(1, CAPACITY + 1):
                if not _delta_ok(x, delta, b):
                    continue
                y = x + b
                for c in range(1, CAPACITY + 1):
                    for d in range(1, CAPACITY + 1):
                        case, _ = _final_case(y, c, d)
                        groups[case].setdefault((y, c, d), []).append((s, a, b, c, d))
    return groups

def _ordered_case_triples(groups, rng):
    triples = sorted(groups)
    for _ in range(200):
        trial = list(triples)
        rng.shuffle(trial)
        same = trial[:40]
        rewrite = trial[40:80]
        tail = trial[80:200]
        if (len({t[0] for t in same}) >= 3
                and len({t[0] for t in rewrite}) >= 3
                and len({t[0] for t in tail}) >= 2):
            return trial
    buckets = {}
    for triple in triples:
        buckets.setdefault(triple[0], []).append(triple)
    ys = sorted(buckets)
    for y in ys:
        rng.shuffle(buckets[y])
    ordered = []
    while True:
        moved = False
        for y in ys:
            if buckets[y]:
                ordered.append(buckets[y].pop())
                moved = True
        if not moved:
            break
    return ordered

def keep(row, arm):
    if arm not in ARM:
        raise ValueError(f'unknown arm: {arm}')
    dirty = bool(row.get('dirty', False))
    control = bool(row.get('control', False))
    if arm == 'full':
        return [True, True, True, True]
    if arm == 'drop':
        return [not dirty, not dirty, not dirty, not dirty]
    mask = [True, True, True, True]
    if dirty and arm in ('first', 'trace', 'matched'):
        mask[0] = False
    if arm == 'trace' and dirty:
        mask[1] = False
    if arm == 'matched' and control:
        mask[1] = False
    return mask

def make_data():
    groups = _build_candidates()
    test_specs = {split: [] for split in SPLITS}
    train_by_case = {}
    triple_sets = {'train': set(), 'same': set(), 'rewrite': set()}
    for ci, case in enumerate(CASES):
        case_groups = groups[case]
        triples = sorted(case_groups)
        if len(triples) < 80:
            raise RuntimeError(f'insufficient triples for {case}')
        rng_case = random.Random(SEED + 1009 * (ci + 1))
        order = _ordered_case_triples(case_groups, rng_case)
        same_triples = order[:40]
        rewrite_triples = order[40:80]
        train_triples = order[80:]
        for triple in same_triples:
            pool = list(case_groups[triple])
            rng_case.shuffle(pool)
            test_specs['same'].append((case, pool[0], _TRAIN_TEMPLATE))
        for i, triple in enumerate(rewrite_triples):
            pool = list(case_groups[triple])
            rng_case.shuffle(pool)
            template = _REWRITE_TEMPLATES[i % len(_REWRITE_TEMPLATES)]
            test_specs['rewrite'].append((case, pool[0], template))
        pools = []
        for triple in train_triples:
            pool = list(case_groups[triple])
            rng_case.shuffle(pool)
            pools.append(pool)
        train_ops = []
        depth = 0
        while len(train_ops) < 120:
            moved = False
            for pool in pools:
                if depth < len(pool):
                    train_ops.append(pool[depth])
                    moved = True
                    if len(train_ops) == 120:
                        break
            if not moved:
                break
            depth += 1
        if len(train_ops) != 120:
            raise RuntimeError(f'insufficient training 5-tuples for {case}')
        train_by_case[case] = train_ops
        triple_sets['same'].update(same_triples)
        triple_sets['rewrite'].update(rewrite_triples)
        triple_sets['train'].update(_triple_of(ops) for ops in train_ops)

    rng = random.Random(SEED + 7919)
    train = []
    for block_idx in range(480 // 40):
        block_rows = []
        for case in CASES:
            start = block_idx * 10
            group = train_by_case[case][start:start + 10]
            if len(group) != 10:
                raise RuntimeError('insufficient training rows')
            dirty_pos = rng.randrange(10)
            control_pos = rng.randrange(10)
            for i, ops in enumerate(group):
                dirty = i == dirty_pos
                control = i == control_pos
                block_rows.append({
                    'id': '',
                    'parts': _render(_TRAIN_TEMPLATE, ops),
                    'answers': _answers(ops, dirty),
                    'dirty': dirty,
                    'control': control,
                    'ops': list(ops),
                    'case': case,
                })
        rng.shuffle(block_rows)
        for row in block_rows:
            row['id'] = f'train-{len(train):04d}'
            train.append(row)

    test = []
    for split in SPLITS:
        pair_specs = list(test_specs[split])
        if len(pair_specs) != len(CASES) * 40:
            raise RuntimeError(f'insufficient test pairs for {split}')
        rng.shuffle(pair_specs)
        for i, (case, ops, template) in enumerate(pair_specs):
            pair_id = f'{split}-{i:03d}'
            parts = _render(template, ops)
            clean_ans = _answers(ops, False)
            dirty_ans = _answers(ops, True)
            gold = clean_ans[3]
            for suffix, dirty, answers in (
                ('clean', False, clean_ans),
                ('dirty', True, dirty_ans),
            ):
                test.append({
                    'id': f'test-{pair_id}-{suffix}',
                    'prefix': _prefix(parts, answers),
                    'gold': gold,
                    'dirty': dirty,
                    'pair': pair_id,
                    'split': split,
                    'ops': list(ops),
                    'case': case,
                })
    assert triple_sets['train'].isdisjoint(triple_sets['same'])
    assert triple_sets['train'].isdisjoint(triple_sets['rewrite'])
    assert triple_sets['same'].isdisjoint(triple_sets['rewrite'])
    return train, test

def _self_check():
    train, test = make_data()
    assert len(train) == 480 and len(test) == 640
    for row in train:
        assert len(row['parts']) == 4 and len(row['answers']) == 4
        assert all(len(a) == 1 and '0' <= a <= '9' for a in row['answers'])
        ops = row['ops']
        s, a, b, c, d = ops
        x = _ship(s, a)
        y = x + b
        delta = _choose_delta(s, a)
        assert row['answers'][2] == str(y)
        assert str(y) in row['parts'][2]
        assert delta in (1, -1, 2, -2)
        assert 1 <= x <= 8 and 1 <= x + delta <= 8
        assert delta in _valid_deltas(x, b)
        assert y <= 9 and y + delta <= 9
        case, final = _final_case(y, c, d)
        assert row['case'] == case
        assert row['answers'][3] == str(final)
        if row['dirty']:
            assert row['answers'][0] == str(x + delta)
            assert row['answers'][1] == str(y + delta)
        else:
            assert row['answers'][0] == str(x)
            assert row['answers'][1] == str(y)
    for start in range(0, 480, 40):
        block = train[start:start + 40]
        assert sum(r['dirty'] for r in block) == 4
        assert sum(r['control'] for r in block) == 4
        for case in CASES:
            group = [r for r in block if r['case'] == case]
            assert len(group) == 10
            assert sum(r['dirty'] for r in group) == 1
            assert sum(r['control'] for r in group) == 1
    for case in CASES:
        assert sum(1 for r in train if r['case'] == case) == 120
    for split in SPLITS:
        rows = [r for r in test if r['split'] == split]
        assert len(rows) == 320
        pairs = {}
        for row in rows:
            assert len(row['gold']) == 1 and '0' <= row['gold'] <= '9'
            pairs.setdefault(row['pair'], []).append(row)
        assert len(pairs) == 160
        for group in pairs.values():
            clean = [r for r in group if not r['dirty']]
            dirty = [r for r in group if r['dirty']]
            assert len(clean) == 1 and len(dirty) == 1
            assert clean[0]['gold'] == dirty[0]['gold']
            assert clean[0]['ops'] == dirty[0]['ops']
        for case in CASES:
            assert sum(1 for g in pairs.values() if g[0]['case'] == case) == 40
    seen = set()
    for row in train:
        ops = tuple(row['ops'])
        assert ops not in seen
        seen.add(ops)
    for row in test:
        if not row['dirty']:
            ops = tuple(row['ops'])
            assert ops not in seen
            seen.add(ops)
    assert len(seen) == 800
    train_triples = {_triple_of(r['ops']) for r in train}
    same_triples = {_triple_of(r['ops']) for r in test if r['split'] == 'same' and not r['dirty']}
    rewrite_triples = {_triple_of(r['ops']) for r in test if r['split'] == 'rewrite' and not r['dirty']}
    assert train_triples.isdisjoint(same_triples)
    assert train_triples.isdisjoint(rewrite_triples)
    assert same_triples.isdisjoint(rewrite_triples)
    assert len(same_triples) == 160 and len(rewrite_triples) == 160
    for case in CASES:
        c_train = {_triple_of(r['ops']) for r in train if r['case'] == case}
        c_same = {_triple_of(r['ops']) for r in test if r['split'] == 'same' and not r['dirty'] and r['case'] == case}
        c_rewrite = {_triple_of(r['ops']) for r in test if r['split'] == 'rewrite' and not r['dirty'] and r['case'] == case}
        assert len(c_same) == 40 and len(c_rewrite) == 40
        assert len({t[0] for t in c_train}) >= 2
        assert len({t[0] for t in c_same}) >= 3
        assert len({t[0] for t in c_rewrite}) >= 3
    sample = {'dirty': True, 'control': True}
    assert keep(sample, 'full') == [True, True, True, True]
    assert keep(sample, 'drop') == [False, False, False, False]
    assert keep(sample, 'first') == [False, True, True, True]
    assert keep(sample, 'trace') == [False, False, True, True]
    assert keep(sample, 'matched') == [False, False, True, True]
    assert keep({'dirty': False, 'control': True}, 'matched') == [True, False, True, True]
    assert make_data() == (train, test)

if __name__ == '__main__':
    _self_check()
