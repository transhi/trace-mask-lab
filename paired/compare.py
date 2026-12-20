import json
import math
import os
import sys

import dataset

MODELS = {
    ("base", 0): "base:0",
    ("trace", 91): "trace:91",
    ("trace", 173): "trace:173",
}
MODEL_NAMES = ("base:0", "trace:91", "trace:173")
FMTS = ("original", "stock", "ledger", "note")


def die(msg):
    raise SystemExit("compare.py: " + msg)


def main():
    if len(sys.argv) not in (2, 3):
        die("usage: compare.py TRIAL_DIR [ORIGINAL_D10_DIR]")

    _, test = dataset.make_data()
    if len(test) != 640:
        die("dataset test split does not have 640 rows")

    rows = {}
    for row in test:
        if not isinstance(row, dict):
            die("bad dataset row")
        for key in ("id", "dirty", "split", "gold"):
            if key not in row:
                die("dataset row lacks required field")
        ident = row["id"]
        dirty = row["dirty"]
        split = row["split"]
        gold = row["gold"]
        if not isinstance(ident, str):
            die("dataset id is not a string")
        if ident in rows:
            die("duplicate dataset id")
        if type(dirty) is not bool:
            die("dataset dirty is not boolean")
        if split not in ("same", "rewrite"):
            die("dataset split is invalid")
        if not isinstance(gold, str) or len(gold) != 1 or gold not in "0123456789":
            die("dataset gold is not one digit")
        rows[ident] = row

    trial = {}
    trial_count = 0
    trial_path = os.path.join(sys.argv[1], "predictions.jsonl")
    with open(trial_path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            trial_count += 1
            try:
                rec = json.loads(line)
            except Exception:
                die("invalid JSON in trial predictions at line %d" % lineno)
            if not isinstance(rec, dict):
                die("trial prediction is not an object at line %d" % lineno)
            for key in ("id", "arm", "seed", "fmt", "pred", "token", "p_gold"):
                if key not in rec:
                    die("trial prediction lacks a required field at line %d" % lineno)
            ident = rec["id"]
            arm = rec["arm"]
            seed = rec["seed"]
            fmt = rec["fmt"]
            if not isinstance(ident, str) or ident not in rows:
                die("unknown trial id at line %d" % lineno)
            if not isinstance(arm, str) or type(seed) is not int:
                die("bad trial model at line %d" % lineno)
            model = MODELS.get((arm, seed))
            if model is None:
                die("unexpected trial model at line %d" % lineno)
            if fmt not in FMTS:
                die("unexpected trial format at line %d" % lineno)
            if not isinstance(rec["pred"], str):
                die("trial pred is not a string at line %d" % lineno)
            if type(rec["token"]) is not int:
                die("trial token is not an integer at line %d" % lineno)
            p = rec["p_gold"]
            if type(p) not in (int, float):
                die("trial p_gold is not numeric at line %d" % lineno)
            if not (0.0 <= p <= 1.0):
                die("trial p_gold is out of range at line %d" % lineno)
            if not math.isfinite(p):
                die("trial p_gold is not finite at line %d" % lineno)
            key = (ident, model, fmt)
            if key in trial:
                die("duplicate trial prediction at line %d" % lineno)
            trial[key] = rec

    if trial_count != 7680 or len(trial) != 7680:
        die("trial prediction coverage is not 7680 unique rows")

    previous_diff = None
    if len(sys.argv) == 3:
        old_tokens = {}
        old_path = os.path.join(sys.argv[2], "predictions.jsonl")
        with open(old_path, "r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                try:
                    rec = json.loads(line)
                except Exception:
                    die("invalid JSON in previous predictions at line %d" % lineno)
                if not isinstance(rec, dict):
                    die("previous prediction is not an object at line %d" % lineno)
                if "arm" not in rec or "seed" not in rec:
                    die("previous prediction lacks model fields at line %d" % lineno)
                arm = rec["arm"]
                seed = rec["seed"]
                if not isinstance(arm, str) or type(seed) is not int:
                    die("bad previous model at line %d" % lineno)
                model = MODELS.get((arm, seed))
                if model is None:
                    continue
                if "id" not in rec or "token" not in rec:
                    die("previous prediction lacks id or token at line %d" % lineno)
                ident = rec["id"]
                if not isinstance(ident, str) or ident not in rows:
                    die("unknown previous id at line %d" % lineno)
                token = rec["token"]
                if type(token) is not int:
                    die("previous token is not an integer at line %d" % lineno)
                key = (ident, model)
                if key in old_tokens:
                    die("duplicate previous prediction at line %d" % lineno)
                old_tokens[key] = token

        if len(old_tokens) != 1920:
            die("previous prediction coverage is not 1920 unique rows")

        by_model = {model: 0 for model in MODEL_NAMES}
        total = 0
        for ident in rows:
            for model in MODEL_NAMES:
                if trial[(ident, model, "original")]["token"] != old_tokens[(ident, model)]:
                    total += 1
                    by_model[model] += 1
        previous_diff = {
            "n": 1920,
            "different": total,
            "by_model": by_model,
        }

    groups = {
        "dirty_true": [ident for ident, row in rows.items() if row["dirty"]],
        "dirty_false": [ident for ident, row in rows.items() if not row["dirty"]],
        "split_all": list(rows),
        "split_same": [ident for ident, row in rows.items() if row["split"] == "same"],
        "split_rewrite": [ident for ident, row in rows.items() if row["split"] == "rewrite"],
        "dirty_true_same": [ident for ident, row in rows.items() if row["dirty"] and row["split"] == "same"],
        "dirty_true_rewrite": [ident for ident, row in rows.items() if row["dirty"] and row["split"] == "rewrite"],
        "dirty_false_same": [ident for ident, row in rows.items() if not row["dirty"] and row["split"] == "same"],
        "dirty_false_rewrite": [ident for ident, row in rows.items() if not row["dirty"] and row["split"] == "rewrite"],
    }

    def correct(rec, gold):
        pred = rec["pred"]
        return len(pred) == 1 and pred == gold

    def stats(ids, model):
        stock_correct = 0
        ledger_correct = 0
        note_correct = 0
        stock_only_ledger = 0
        ledger_only_stock = 0
        stock_only_note = 0
        note_only_stock = 0

        for ident in ids:
            gold = rows[ident]["gold"]
            stock_ok = correct(trial[(ident, model, "stock")], gold)
            ledger_ok = correct(trial[(ident, model, "ledger")], gold)
            note_ok = correct(trial[(ident, model, "note")], gold)

            stock_correct += stock_ok
            ledger_correct += ledger_ok
            note_correct += note_ok

            if stock_ok and not ledger_ok:
                stock_only_ledger += 1
            if ledger_ok and not stock_ok:
                ledger_only_stock += 1
            if stock_ok and not note_ok:
                stock_only_note += 1
            if note_ok and not stock_ok:
                note_only_stock += 1

        all_three_correct = 0
        same_text_token_changes = 0
        all_three_original_substituted = 0
        for ident in ids:
            gold = rows[ident]["gold"]
            prefix = rows[ident]["prefix"]
            if prefix.startswith("Inventory log"):
                fmt = "stock"
            elif prefix.startswith("Stock ledger"):
                fmt = "ledger"
            elif prefix.startswith("Warehouse note"):
                fmt = "note"
            else:
                raise ValueError("unknown prefix: " + prefix)
            checks = {
                "stock": correct(trial[(ident, model, "stock")], gold),
                "ledger": correct(trial[(ident, model, "ledger")], gold),
                "note": correct(trial[(ident, model, "note")], gold),
            }
            all_three_correct += all(checks.values())
            orig = trial[(ident, model, "original")]
            same_text_token_changes += orig["token"] != trial[(ident, model, fmt)]["token"]
            checks[fmt] = correct(orig, gold)
            all_three_original_substituted += all(checks.values())
        return {
            "n": len(ids),
            "stock_correct": stock_correct,
            "all_three_correct": all_three_correct,
            "same_text_token_changes": same_text_token_changes,
            "all_three_original_substituted": all_three_original_substituted,
            "ledger_correct": ledger_correct,
            "note_correct": note_correct,
            "stock_vs_ledger": {
                "stock_only_correct": stock_only_ledger,
                "ledger_only_correct": ledger_only_stock,
            },
            "stock_vs_note": {
                "stock_only_correct": stock_only_note,
                "note_only_correct": note_only_stock,
            },
        }

    model_results = {}
    for model in MODEL_NAMES:
        model_results[model] = {
            group_name: stats(ids, model)
            for group_name, ids in groups.items()
        }

    summary = {
        "models": model_results,
        "original_token_differences": previous_diff,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
