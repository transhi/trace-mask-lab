'''Strict standalone paired evaluation for Trace Mask Lab.'''
import json
import math
import random
import sys
from pathlib import Path

ARMS = ('full', 'drop', 'first', 'trace', 'matched')
SEEDS = {'base': (0,), **{a: (91, 173) for a in ARMS}}
GROUPS = ('base',) + ARMS
TRACE_SEEDS = (91, 173)
REFS = ('matched', 'first', 'full', 'drop', 'base')
BOOT_N, BOOT_SEED = 2000, 20240517
REQ_T = ('id', 'prefix', 'gold', 'dirty', 'pair', 'split')
REQ_P = ('id', 'arm', 'seed', 'token', 'pred', 'p_gold')


def _bad(msg):
    raise ValueError(msg)


def _digit1(s):
    return isinstance(s, str) and len(s) == 1 and '0' <= s <= '9'


def _check_test(test):
    if not isinstance(test, list):
        _bad('test must be a list')
    row_by_id, pairs = {}, {}
    for i, r in enumerate(test):
        if not isinstance(r, dict):
            _bad(f'test[{i}] is not an object')
        for k in REQ_T:
            if k not in r:
                _bad(f'test[{i}] missing {k}')
        rid = r['id']
        if not isinstance(rid, str) or not rid:
            _bad(f'test[{i}] bad id')
        if rid in row_by_id:
            _bad(f'duplicate test id: {rid!r}')
        if not isinstance(r['prefix'], str):
            _bad(f'test[{i}] bad prefix')
        if not _digit1(r['gold']):
            _bad(f'test[{i}] gold must be one ASCII digit')
        if type(r['dirty']) is not bool:
            _bad(f'test[{i}] dirty must be bool')
        if not isinstance(r['pair'], str) or not r['pair']:
            _bad(f'test[{i}] bad pair')
        if not isinstance(r['split'], str) or not r['split']:
            _bad(f'test[{i}] bad split')
        if r['split'] == 'all':
            _bad('reserved split name: all')
        row_by_id[rid] = r
        pairs.setdefault(r['pair'], []).append(r)
    pair_map = {}
    for pid, rs in pairs.items():
        if len(rs) != 2:
            _bad(f'pair {pid!r} must have exactly two rows')
        dirty = [r for r in rs if r['dirty']]
        clean = [r for r in rs if not r['dirty']]
        if len(dirty) != 1 or len(clean) != 1:
            _bad(f'pair {pid!r} must have one clean and one dirty row')
        if dirty[0]['gold'] != clean[0]['gold']:
            _bad(f'pair {pid!r} clean/dirty gold mismatch')
        if dirty[0]['split'] != clean[0]['split']:
            _bad(f'pair {pid!r} clean/dirty split mismatch')
        pair_map[pid] = {'clean': clean[0], 'dirty': dirty[0]}
    return row_by_id, pair_map


def _check_preds(preds, row_by_id):
    if not isinstance(preds, list):
        _bad('preds must be a list')
    pm = {}
    for i, p in enumerate(preds):
        if not isinstance(p, dict):
            _bad(f'preds[{i}] is not an object')
        for k in REQ_P:
            if k not in p:
                _bad(f'preds[{i}] missing {k}')
        rid = p['id']
        if not isinstance(rid, str) or rid not in row_by_id:
            _bad(f'preds[{i}] unknown id: {rid!r}')
        arm = p['arm']
        if not isinstance(arm, str) or arm not in SEEDS:
            _bad(f'preds[{i}] unknown arm: {arm!r}')
        seed = p['seed']
        if type(seed) is not int or seed not in SEEDS[arm]:
            _bad(f'preds[{i}] invalid seed for {arm}: {seed!r}')
        if type(p['token']) is not int:
            _bad(f'preds[{i}] token must be int')
        if not isinstance(p['pred'], str):
            _bad(f'preds[{i}] pred must be str')
        pg = p['p_gold']
        if type(pg) not in (int, float) or not math.isfinite(pg) or not (0.0 <= pg <= 1.0):
            _bad(f'preds[{i}] invalid p_gold')
        key = (rid, arm, seed)
        if key in pm:
            _bad(f'duplicate prediction (id,arm,seed): {key!r}')
        pm[key] = p
    expected = {
        (rid, arm, seed)
        for rid in row_by_id
        for arm, seeds in SEEDS.items()
        for seed in seeds
    }
    missing = expected - set(pm)
    if missing:
        base = any(k[1] == 'base' for k in missing)
        sample = sorted(missing)[:3]
        _bad(('missing baseline; ' if base else '') + f'missing {len(missing)} predictions, e.g. {sample!r}')
    return pm


def _cmp_flags(tf, rf):
    n = len(tf)
    if n == 0:
        return None, 0, 0, None
    wins = sum(1 for a, b in zip(tf, rf) if a and not b)
    losses = sum(1 for a, b in zip(tf, rf) if b and not a)
    return (sum(tf) - sum(rf)) / n, wins, losses, wins - losses


def _boot(vals):
    n = len(vals)
    if n == 0:
        return None, None, None
    mean = sum(vals) / n
    if n == 1:
        return mean, mean, mean
    rng = random.Random(BOOT_SEED)
    out = [sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT_N)]
    out.sort()

    def q(x):
        k = (len(out) - 1) * x
        i = int(k)
        j = min(i + 1, len(out) - 1)
        return out[i] + (out[j] - out[i]) * (k - i)

    return mean, q(0.025), q(0.975)


def summarize(test, preds):
    row_by_id, pair_map = _check_test(test)
    pm = _check_preds(preds, row_by_id)
    correct = {k: p['pred'] == row_by_id[k[0]]['gold'] for k, p in pm.items()}
    invalid = {k: not _digit1(p['pred']) for k, p in pm.items()}
    pgold = {k: float(p['p_gold']) for k, p in pm.items()}

    by_split = {}
    for r in row_by_id.values():
        by_split.setdefault(r['split'], []).append(r)
    split_names = sorted(by_split) + ['all']
    split_rows = {s: by_split.get(s, []) for s in split_names if s != 'all'}
    split_rows['all'] = list(row_by_id.values())
    split_pairs = {s: [] for s in split_names}
    for pid, pr in pair_map.items():
        split_pairs[pr['clean']['split']].append(pid)
        split_pairs['all'].append(pid)
    for v in split_pairs.values():
        v.sort()

    def ok(rid, arm, seed):
        return correct[(rid, arm, seed)]

    def p_ok(pid, arm, seed):
        pr = pair_map[pid]
        return ok(pr['clean']['id'], arm, seed) and ok(pr['dirty']['id'], arm, seed)

    def row_flags(rows, arm, seed):
        return [ok(r['id'], arm, seed) for r in rows]

    def pair_flags(pids, arm, seed):
        return [p_ok(pid, arm, seed) for pid in pids]

    groups = []
    for split in split_names:
        rs = split_rows[split]
        pids = split_pairs[split]
        drow = [r for r in rs if r['dirty']]
        crow = [r for r in rs if not r['dirty']]
        for arm in GROUPS:
            for seed in SEEDS[arm]:
                d_ok = sum(ok(r['id'], arm, seed) for r in drow)
                c_ok = sum(ok(r['id'], arm, seed) for r in crow)
                both = sum(p_ok(pid, arm, seed) for pid in pids)
                pgm = sum(pgold[(r['id'], arm, seed)] for r in rs) / len(rs) if rs else None
                groups.append({
                    'split': split,
                    'arm': arm,
                    'seed': seed,
                    'n': len(rs),
                    'n_dirty': len(drow),
                    'n_clean': len(crow),
                    'n_pairs': len(pids),
                    'dirty_acc': d_ok / len(drow) if drow else None,
                    'clean_acc': c_ok / len(crow) if crow else None,
                    'pair_both_rate': both / len(pids) if pids else None,
                    'invalid': sum(invalid[(r['id'], arm, seed)] for r in rs),
                    'p_gold_mean': pgm,
                })

    comps = []
    for split in split_names:
        rs = split_rows[split]
        pids = split_pairs[split]
        drow = [r for r in rs if r['dirty']]
        crow = [r for r in rs if not r['dirty']]
        for ref in REFS:
            for seed in TRACE_SEEDS:
                rseed = 0 if ref == 'base' else seed
                d = _cmp_flags(row_flags(drow, 'trace', seed), row_flags(drow, ref, rseed))
                c = _cmp_flags(row_flags(crow, 'trace', seed), row_flags(crow, ref, rseed))
                b = _cmp_flags(pair_flags(pids, 'trace', seed), pair_flags(pids, ref, rseed))
                comps.append({
                    'split': split,
                    'ref': ref,
                    'seed': seed,
                    'ref_seed': rseed,
                    'dirty_diff': d[0],
                    'dirty_wins': d[1],
                    'dirty_losses': d[2],
                    'dirty_net': d[3],
                    'clean_diff': c[0],
                    'clean_wins': c[1],
                    'clean_losses': c[2],
                    'clean_net': c[3],
                    'pair_both_diff': b[0],
                    'pair_wins': b[1],
                    'pair_losses': b[2],
                    'pair_net': b[3],
                    'primary': split == 'rewrite',
                })

    boot = []
    for split in split_names:
        pids = split_pairs[split]
        for ref in REFS:
            dv, cv, bv = [], [], []
            for pid in pids:
                pr = pair_map[pid]
                ds, cs, bs = [], [], []
                for seed in TRACE_SEEDS:
                    rseed = 0 if ref == 'base' else seed
                    ds.append(int(ok(pr['dirty']['id'], 'trace', seed)) - int(ok(pr['dirty']['id'], ref, rseed)))
                    cs.append(int(ok(pr['clean']['id'], 'trace', seed)) - int(ok(pr['clean']['id'], ref, rseed)))
                    bs.append(int(p_ok(pid, 'trace', seed)) - int(p_ok(pid, ref, rseed)))
                dv.append(sum(ds) / len(TRACE_SEEDS))
                cv.append(sum(cs) / len(TRACE_SEEDS))
                bv.append(sum(bs) / len(TRACE_SEEDS))
            for metric, vals in (('dirty_acc', dv), ('clean_acc', cv), ('pair_both_rate', bv)):
                mean, lo, hi = _boot(vals)
                boot.append({
                    'split': split,
                    'ref': ref,
                    'metric': metric,
                    'n_pairs': len(vals),
                    'mean': mean,
                    'ci95_low': lo,
                    'ci95_high': hi,
                    'resamples': BOOT_N,
                    'seed': BOOT_SEED,
                    'primary': split == 'rewrite' and metric == 'dirty_acc',
                })

    return {
        'primary_endpoint': {
            'split': 'rewrite',
            'metric': 'dirty_acc',
            'present': 'rewrite' in by_split,
        },
        'splits': split_names,
        'bootstrap': {
            'cluster': 'pair',
            'resamples': BOOT_N,
            'seed': BOOT_SEED,
            'confidence': 0.95,
        },
        'groups': groups,
        'comparisons': comps,
        'cluster_bootstrap': boot,
    }


def main(argv):
    if len(argv) != 2:
        raise SystemExit('usage: python score.py TRIAL_DIR')
    root = Path(argv[1])
    with (root / 'data.json').open('r', encoding='utf-8') as f:
        data = json.load(f)
    preds = []
    with (root / 'predictions.jsonl').open('r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                preds.append(json.loads(line))
    if not isinstance(data, dict) or 'test' not in data:
        _bad('data.json must contain test')
    result = summarize(data['test'], preds)
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write('\n')


if __name__ == '__main__':
    try:
        main(sys.argv)
    except (ValueError, OSError) as e:
        raise SystemExit(f'error: {e}')
