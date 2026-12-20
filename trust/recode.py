import json
import os
import sys

from analyze import read
from cross_design import canonical


def _read_jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: recode.py raw13 raw14 OUT")
    p13, p14, out = sys.argv[1:4]

    from cross_audit import _load_crossed

    d = read(p13)
    _load_crossed(p14, d, {m: set(d[m]) for m in d})

    r13 = _read_jsonl(p13)
    r14 = _read_jsonl(p14)

    ids = {r["id"] for r in r13}
    if len(ids) != 640 or {r["id"] for r in r14} - ids:
        raise SystemExit("bad ids")

    by13 = {}
    gold = {}
    for r in r13:
        i = r["id"]
        by13.setdefault(i, []).append(r)
        g = r["gold"]
        if i in gold and gold[i] != g:
            raise SystemExit("inconsistent gold")
        gold[i] = g

    norm14 = []
    by14 = {}
    for r in r14:
        i = r["id"]
        g = r["variant"] // 5
        cg = canonical(r["gold"], g)
        cp = canonical(r["pred"], g)
        if gold[i] != cg:
            raise SystemExit("inconsistent gold")
        item = (r, cg, cp, g)
        norm14.append(item)
        by14.setdefault(i, []).append(item)

    order = sorted(ids)
    anon = {i: n for n, i in enumerate(order)}
    maps = {}
    for i in order:
        seq = sorted(by13[i], key=lambda r: (r["model"], r["variant"]))
        seq14 = sorted(
            by14.get(i, ()),
            key=lambda x: (x[0]["model"], x[0]["variant"]),
        )
        if len(seq) != 10 or len(seq14) != 40:
            raise SystemExit("bad row count")
        letters = {gold[i]: "A"}
        for r in seq:
            for c in (r["gold"], r["pred"]):
                if c not in letters:
                    letters[c] = chr(ord("A") + len(letters))
        for r, cg, cp, g in seq14:
            for c in (cg, cp):
                if c not in letters:
                    letters[c] = chr(ord("A") + len(letters))
        maps[i] = letters

    rows13 = []
    for r in r13:
        m = maps[r["id"]]
        rows13.append(
            {
                "model": r["model"],
                "id": anon[r["id"]],
                "variant": r["variant"],
                "gold": m[r["gold"]],
                "pred": m[r["pred"]],
                "conf": r["conf"],
            }
        )

    rows14 = []
    for r, cg, cp, g in norm14:
        m = maps[r["id"]]
        rows14.append(
            {
                "model": r["model"],
                "id": anon[r["id"]],
                "variant": r["variant"],
                "gold": canonical(m[cg], g),
                "pred": canonical(m[cp], g),
                "conf": r["conf"],
            }
        )

    rows13.sort(key=lambda x: (x["model"], x["id"], x["variant"]))
    rows14.sort(key=lambda x: (x["model"], x["id"], x["variant"]))

    os.makedirs(out, exist_ok=False)
    nl = "\n"
    for name, rows in (("original.jsonl", rows13), ("crossed.jsonl", rows14)):
        with open(os.path.join(out, name), "x", encoding="utf-8", newline=nl) as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")) + nl)


if __name__ == "__main__":
    main()
