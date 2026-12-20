#!/usr/bin/env python3
"""Paired case bootstrap for prediction audit metrics."""

import json
import random
import sys
from collections import Counter

MODELS = ("4B", "8B")
BOOTSTRAPS = 2000
BUDGET = 128
SAMPLE_SIZE = 640
SEED = 20261221


def load_cases(path):
    import analyze

    data = analyze.read(path)
    cases = {}
    for model, by_case in data.items():
        for case_id, variants in by_case.items():
            for variant, row in enumerate(variants):
                gold, pred, conf = row
                cases.setdefault(int(case_id), {}).setdefault(str(model), {})[
                    variant
                ] = (str(pred), str(gold), float(conf))
    return cases


def make_features(cases):
    features = {}
    for case_id, by_model in cases.items():
        features[case_id] = {}
        for model in MODELS:
            rows = [by_model[model][v] for v in range(5)]
            preds = [r[0] for r in rows]
            golds = [r[1] for r in rows]
            confs = [r[2] for r in rows]
            correct = sum(p == g for p, g in zip(preds, golds))
            same_answer = len(set(preds)) == 1
            features[case_id][model] = {
                "correct": correct,
                "all_correct": int(correct == 5),
                "changed": int(len(set(preds)) > 1),
                "stable_wrong": int(
                    same_answer and all(p != g for p, g in zip(preds, golds))
                ),
                "v0_err": int(preds[0] != golds[0]),
                "v34_err": int(preds[3] != golds[3]) + int(preds[4] != golds[4]),
                "conf0": confs[0],
                "disagreement": 3 - max(Counter(preds[:3]).values()),
            }
    return features


def capture(counts, features, model, score_key, reverse):
    groups = {}
    for case_id, weight in counts.items():
        feat = features[case_id][model]
        score = feat[score_key]
        group = groups.get(score)
        if group is None:
            groups[score] = [
                weight,
                weight * feat["v0_err"],
                weight * feat["v34_err"],
            ]
        else:
            group[0] += weight
            group[1] += weight * feat["v0_err"]
            group[2] += weight * feat["v34_err"]

    remaining = BUDGET
    captured_v0 = 0.0
    captured_v34 = 0.0
    for score in sorted(groups, reverse=reverse):
        if remaining <= 0:
            break
        size, err_v0, err_v34 = groups[score]
        if size <= remaining:
            captured_v0 += err_v0
            captured_v34 += err_v34
            remaining -= size
        else:
            fraction = remaining / size
            captured_v0 += err_v0 * fraction
            captured_v34 += err_v34 * fraction
            remaining = 0
    return captured_v0, captured_v34


def summarize(counts, features):
    total = sum(counts.values())
    rates = {}
    for model in MODELS:
        totals = Counter()
        for case_id, weight in counts.items():
            feat = features[case_id][model]
            for key in ("correct", "all_correct", "changed", "stable_wrong"):
                totals[key] += weight * feat[key]
        rates[model] = {
            "acc5": totals["correct"] / (5.0 * total),
            "all_correct": totals["all_correct"] / total,
            "changed": totals["changed"] / total,
            "stable_wrong": totals["stable_wrong"] / total,
        }

    result = {
        "acc5_diff_pp": 100.0 * (rates["8B"]["acc5"] - rates["4B"]["acc5"]),
        "all_correct_diff_pp": 100.0
        * (rates["8B"]["all_correct"] - rates["4B"]["all_correct"]),
        "answer_change_diff_pp": 100.0
        * (rates["8B"]["changed"] - rates["4B"]["changed"]),
        "stable_all_wrong_diff_pp": 100.0
        * (rates["8B"]["stable_wrong"] - rates["4B"]["stable_wrong"]),
    }

    for model in MODELS:
        low_v0, low_v34 = capture(counts, features, model, "conf0", reverse=False)
        dis_v0, dis_v34 = capture(counts, features, model, "disagreement", reverse=True)
        result[f"{model}_v0_gain"] = low_v0 - dis_v0
        result[f"{model}_v34_gain"] = low_v34 - dis_v34
    return result


def main():
    cases = load_cases(sys.argv[1])
    features = make_features(cases)
    ids = sorted(features)

    point = summarize({case_id: 1 for case_id in ids}, features)
    rng = random.Random(SEED)
    draws = {key: [] for key in point}

    for _ in range(BOOTSTRAPS):
        counts = Counter(rng.choices(ids, k=SAMPLE_SIZE))
        values = summarize(counts, features)
        for key in draws:
            draws[key].append(values[key])

    interval = {}
    for key, values in draws.items():
        values.sort()
        interval[key] = [values[50], values[1949]]

    def clean(value):
        value = round(float(value), 8)
        return 0.0 if value == 0.0 else value

    output = {
        "point_estimate": {key: clean(point[key]) for key in point},
        "ci95": {
            key: [clean(interval[key][0]), clean(interval[key][1])] for key in interval
        },
    }
    print(json.dumps(output, sort_keys=True))


if __name__ == "__main__":
    main()
