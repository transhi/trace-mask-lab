import json
import math
import sys
from collections import Counter, defaultdict

MODELS = ("4B", "8B")
FIELDS = {"id", "model", "variant", "gold", "pred", "conf"}
N = 640
K = 128


def read(path):
    d = {m: {} for m in MODELS}
    gs = {}
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                raise ValueError("blank line")
            r = json.loads(line)
            if not isinstance(r, dict) or set(r) != FIELDS:
                raise ValueError("fields")
            i, m, v, g, p, c = (
                r[k] for k in ("id", "model", "variant", "gold", "pred", "conf")
            )
            if type(i) is not int or i < 0:
                raise ValueError("id")
            if m not in MODELS:
                raise ValueError("model")
            if type(v) is not int or not 0 <= v < 5:
                raise ValueError("variant")
            if not (isinstance(g, str) and len(g) == 1 and "A" <= g <= "P"):
                raise ValueError("gold")
            if not (isinstance(p, str) and len(p) == 1 and "A" <= p <= "P"):
                raise ValueError("pred")
            if isinstance(c, bool) or not isinstance(c, (int, float)):
                raise ValueError("conf")
            c = float(c)
            if not math.isfinite(c) or c < 1 / 16 or c > 1:
                raise ValueError("conf range")
            if i in gs and gs[i] != g:
                raise ValueError("gold mismatch")
            gs[i] = g
            slots = d[m].setdefault(i, [None] * 5)
            if slots[v] is not None:
                raise ValueError("duplicate")
            slots[v] = (g, p, c)
            n += 1
    if set(d["4B"]) != set(d["8B"]):
        raise ValueError("id mismatch")
    ids = set(d["4B"])
    if len(ids) != N or n != N * 10:
        raise ValueError("count")
    for m in MODELS:
        for slots in d[m].values():
            if None in slots:
                raise ValueError("missing")
    return d


def model_view(data, m):
    hist = [0] * 6
    byv = [0] * 5
    tc = silent = all_wrong = changed = 0
    rec = {}
    for i, slots in data[m].items():
        ps = [x[1] for x in slots]
        h = sum(x[1] == x[0] for x in slots)
        same = len(set(ps)) == 1
        hist[h] += 1
        tc += h
        all_wrong += h == 0
        silent += h == 0 and same
        changed += not same
        for v, x in enumerate(slots):
            byv[v] += x[1] == x[0]
        rec[i] = {
            "h": h,
            "same": same,
            "e0": ps[0] != slots[0][0],
            "e34": (ps[3] != slots[3][0]) + (ps[4] != slots[4][0]),
            "dis": 3 - max(Counter(ps[:3]).values()),
            "c0": slots[0][2],
        }
    summary = {
        "hit_histogram": {str(k): hist[k] for k in range(6)},
        "total_cases": len(rec),
        "total_correct": tc,
        "correct_by_variant": {str(v): byv[v] for v in range(5)},
        "silent_wrong": silent,
        "changed": changed,
        "all_wrong": all_wrong,
    }
    return summary, rec


def review(rec):
    vals = list(rec.values())
    n = len(vals)

    def top(key, reverse):
        groups = defaultdict(list)
        for r in vals:
            groups[key(r)].append(r)
        left = K
        e0 = e34 = 0.0
        for k in sorted(groups, reverse=reverse):
            if not left:
                break
            g = groups[k]
            take = min(left, len(g))
            q = take / len(g)
            e0 += q * sum(r["e0"] for r in g)
            e34 += q * sum(r["e34"] for r in g)
            left -= take
        return {"expected_v0_errors_caught": e0, "expected_v3_v4_errors_caught": e34}

    return {
        "review_size": K,
        "case_count": n,
        "random_control": {
            "expected_v0_errors_caught": K * sum(r["e0"] for r in vals) / n,
            "expected_v3_v4_errors_caught": K * sum(r["e34"] for r in vals) / n,
        },
        "top_by_first_three_disagreement": top(lambda r: r["dis"], True),
        "top_by_one_minus_conf0": top(lambda r: r["c0"], False),
    }


def matched(rec):
    ids = sorted(rec["4B"])
    ds = {}
    pos = neg = 0
    for i in ids:
        d = rec["4B"][i]["h"] - rec["8B"][i]["h"]
        ds[i] = d
        pos += max(d, 0)
        neg += max(-d, 0)
    if pos == 0 or neg == 0:
        return {
            "P": pos,
            "N": neg,
            "skipped": True,
            "reason": "P or N is zero; common matched weighting is undefined",
        }
    m = min(pos, neg)
    w = {i: (m / pos if d > 0 else m / neg if d < 0 else 1.0) for i, d in ds.items()}
    sw = sum(w.values())
    sw2 = sum(x * x for x in w.values())

    def acc(mod):
        return sum(w[i] * rec[mod][i]["h"] / 5 for i in ids) / sw

    a4, a8 = acc("4B"), acc("8B")
    assert math.isclose(a4, a8)

    def rate(mod, fn):
        return sum(w[i] for i in ids if fn(rec[mod][i])) / sw

    return {
        "P": pos,
        "N": neg,
        "skipped": False,
        "kish_effective_sample_size": sw * sw / sw2,
        "weighted_accuracy": {"4B": a4, "8B": a8},
        "weighted_all_correct_rate": {
            mod: rate(mod, lambda r: r["h"] == 5) for mod in MODELS
        },
        "weighted_all_wrong_rate": {
            mod: rate(mod, lambda r: r["h"] == 0) for mod in MODELS
        },
        "weighted_silent_wrong_rate": {
            mod: rate(mod, lambda r: r["h"] == 0 and r["same"]) for mod in MODELS
        },
        "weighted_changed_rate": {
            mod: rate(mod, lambda r: not r["same"]) for mod in MODELS
        },
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python analyze.py predictions.jsonl")
    data = read(sys.argv[1])
    out = {}
    recs = {}
    for m in MODELS:
        summary, rec = model_view(data, m)
        recs[m] = rec
        summary["review_simulation"] = review(rec)
        out[m] = summary
    print(
        json.dumps(
            {"models": out, "matched_analysis": matched(recs)},
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
