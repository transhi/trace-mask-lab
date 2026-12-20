import json
import sys
from analyze import read
from cross_design import canonical

MODELS = ("4B", "8B")
FIELDS = {"id", "model", "variant", "gold", "pred", "conf"}


def _letter(value):
    return type(value) is str and len(value) == 1 and "A" <= value <= "P"


def _load_crossed(path, d, base_ids):
    current = {}
    total = 0
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"blank line at {line_no}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {line_no}") from exc
            if type(row) is not dict or set(row) != FIELDS:
                raise ValueError(f"bad fields at {line_no}")
            model, item_id, variant = row["model"], row["id"], row["variant"]
            gold, pred, conf = row["gold"], row["pred"], row["conf"]
            if model not in MODELS:
                raise ValueError(f"bad model at {line_no}")
            if type(item_id) is not int or item_id not in base_ids[model]:
                raise ValueError(f"bad id at {line_no}")
            if type(variant) is not int or not 0 <= variant < 20:
                raise ValueError(f"bad variant at {line_no}")
            if not _letter(gold) or not _letter(pred):
                raise ValueError(f"bad letter at {line_no}")
            bad_conf = (
                type(conf) not in (int, float)
                or conf != conf
                or not 0.0625 <= conf <= 1.0
            )
            if bad_conf:
                raise ValueError(f"bad conf at {line_no}")
            group, within = divmod(variant, 5)
            if canonical(gold, group) != d[model][item_id][within][0]:
                raise ValueError(f"gold mismatch at {line_no}")
            key = (model, item_id, variant)
            if key in current:
                raise ValueError(f"duplicate at {line_no}")
            current[key] = canonical(pred, group)
            total += 1
    if total != len(MODELS) * 640 * 20:
        raise ValueError(f"crossed count {total} != 25600")
    for model in MODELS:
        if {key[1] for key in current if key[0] == model} != base_ids[model]:
            raise ValueError(f"incomplete ids for {model}")
    return current


def main(original_path, crossed_path):
    d = read(original_path)
    if not isinstance(d, dict) or set(d) != set(MODELS):
        raise ValueError("original must contain exactly 4B and 8B")
    base_ids = {model: set(d[model]) for model in MODELS}
    if any(len(ids) != 640 for ids in base_ids.values()):
        raise ValueError("original must contain 640 ids per model")
    if base_ids["4B"] != base_ids["8B"]:
        raise ValueError("original model id sets differ")
    current = _load_crossed(crossed_path, d, base_ids)
    result = {}
    for model in MODELS:
        original = d[model]
        sw, all_right = [], []
        for item_id in base_ids[model]:
            preds = [original[item_id][v][1] for v in range(5)]
            golds = [original[item_id][v][0] for v in range(5)]
            if len(set(preds)) == 1 and all(preds[v] != golds[v] for v in range(5)):
                sw.append((item_id, preds[0]))
            if all(preds[v] == golds[v] for v in range(5)):
                all_right.append(item_id)
        groups = {}
        for group in range(4):
            diff = w2r = r2w = current_right = 0
            for item_id in base_ids[model]:
                for v in range(5):
                    gold, old_pred, _ = original[item_id][v]
                    new_pred = current[(model, item_id, 5 * group + v)]
                    old_ok, new_ok = old_pred == gold, new_pred == gold
                    diff += new_pred != old_pred
                    w2r += (not old_ok) and new_ok
                    r2w += old_ok and (not new_ok)
                    current_right += new_ok
            stuck_orig = all_wrong_changed = hit_1_4 = hit_5 = hit_any = sw_right = 0
            for item_id, old_wrong in sw:
                golds = [original[item_id][v][0] for v in range(5)]
                preds = [current[(model, item_id, 5 * group + v)] for v in range(5)]
                hits = sum(preds[v] == golds[v] for v in range(5))
                hit_any += hits >= 1
                hit_5 += hits == 5
                hit_1_4 += 1 <= hits <= 4
                same_old = all(pred == old_wrong for pred in preds)
                stuck_orig += same_old
                all_wrong_changed += hits == 0 and not same_old
                sw_right += hits
            no_longer = sum(
                not all(
                    current[(model, item_id, 5 * group + v)] == original[item_id][v][0]
                    for v in range(5)
                )
                for item_id in all_right
            )
            groups[str(group)] = {
                "predictions_total": len(base_ids[model]) * 5,
                "different_from_original": diff,
                "original_wrong_now_correct": w2r,
                "original_correct_now_wrong": r2w,
                "current_correct_total": current_right,
                "original_same_wrong_subset": {
                    "subset_total": len(sw),
                    "still_same_original_wrong_all5": stuck_orig,
                    "still_all_wrong_not_original_all5": all_wrong_changed,
                    "correct_1_to_4": hit_1_4,
                    "correct_all5": hit_5,
                    "correct_at_least1": hit_any,
                    "current_correct_predictions": sw_right,
                },
                "original_all_correct_subset": {
                    "subset_total": len(all_right),
                    "no_longer_all_correct": no_longer,
                },
            }
        stuck_all = hit_all = all_right_all = 0
        for item_id, old_wrong in sw:
            stuck, all_ok, hit = True, True, False
            for group in (1, 2, 3):
                golds = [original[item_id][v][0] for v in range(5)]
                preds = [current[(model, item_id, 5 * group + v)] for v in range(5)]
                stuck = stuck and all(pred == old_wrong for pred in preds)
                for v in range(5):
                    ok = preds[v] == golds[v]
                    hit = hit or ok
                    all_ok = all_ok and ok
            stuck_all += stuck
            hit_all += hit
            all_right_all += all_ok
        result[model] = {
            "groups": groups,
            "original_sw_interventions": {
                "original_sw_total": len(sw),
                "same_original_wrong_in_groups_1_2_3": stuck_all,
                "at_least_one_correct_in_groups_1_2_3": hit_all,
                "all_correct_in_groups_1_2_3": all_right_all,
            },
        }
    json.dump(result, sys.stdout, sort_keys=True)
    print()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python cross_audit.py original.jsonl crossed.jsonl")
    main(sys.argv[1], sys.argv[2])
