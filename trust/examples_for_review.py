from pathlib import Path
import json
import sys
from analyze import read
from cross_audit import _load_crossed


def _row(case, variant, gold, pred):
    return {
        "case": str(case),
        "variant": str(variant),
        "gold": str(gold),
        "pred": str(pred),
    }


def _write(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write("[\n")
        for n, row in enumerate(rows):
            if n:
                f.write(",\n")
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        f.write("\n]\n")


def _item(d, model, i, v):
    gold, pred, _ = d[model][i][v]
    return str(gold), str(pred)


def main(argv):
    if len(argv) != 4:
        raise SystemExit("usage: examples_for_review.py ORIGINAL CROSSED NEW_DIR")
    original, crossed, out = argv[1], argv[2], argv[3]
    d = read(original)
    c = _load_crossed(crossed, d, {m: set(d[m]) for m in d})
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=False)

    rows = []
    for i in range(640):
        case = f"{i:03d}"
        for model in ("4B", "8B"):
            gold, pred = _item(d, model, i, 0)
            rows.append(_row(case, model, gold, pred))
    _write(out_dir / "switch-example.json", rows)

    rows = []
    for i in range(640):
        for v in range(5):
            case = f"{i:03d}-v{v}"
            gold, before = _item(d, "8B", i, v)
            after = str(c[("8B", i, 15 + v)])
            rows.append(_row(case, "before", gold, before))
            rows.append(_row(case, "after", gold, after))
    _write(out_dir / "order-example.json", rows)

    rows = []
    for i in range(640):
        case = f"{i:03d}"
        for v in range(5):
            gold, pred = _item(d, "8B", i, v)
            rows.append(_row(case, f"v{v}", gold, pred))
    _write(out_dir / "banking-example.json", rows)


if __name__ == "__main__":
    main(sys.argv)
