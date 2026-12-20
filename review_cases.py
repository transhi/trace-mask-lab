"""Classify paired prediction cases into review categories."""

from __future__ import annotations

import json
import sys
from typing import Any, Iterable

import paired_check

_CATEGORIES = (
    "stable_wrong",
    "changed_all_wrong",
    "sometimes_correct",
    "always_correct",
)


def group_cases(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Validate rows once and group case IDs by prediction behavior."""
    try:
        items = list(rows)
    except TypeError:
        paired_check.summarize(rows)  # raises native ValueError
        raise AssertionError("unreachable")
    paired_check.summarize(items)
    grouped: dict[str, list[Any]] = {}
    variants: set[str] = set()
    preds_by_variant: dict[str, dict[str, str]] = {}
    for row in items:
        variants.add(row["variant"])
        grouped.setdefault(row["case"], [row["gold"], []])[1].append(row["pred"])
        preds_by_variant.setdefault(row["case"], {})[row["variant"]] = row["pred"]
    cases: dict[str, list[str]] = {name: [] for name in _CATEGORIES}
    for case, (gold, preds) in grouped.items():
        hits = [pred == gold for pred in preds]
        if all(hits):
            category = "always_correct"
        elif any(hits):
            category = "sometimes_correct"
        elif len(set(preds)) == 1:
            category = "stable_wrong"
        else:
            category = "changed_all_wrong"
        cases[category].append(case)
    for values in cases.values():
        values.sort()
    counts = {name: len(cases[name]) for name in _CATEGORIES}
    result: dict[str, Any] = {"counts": counts, "cases": cases}
    if len(variants) == 2:
        only_correct: dict[str, list[str]] = {name: [] for name in sorted(variants)}
        for case, (gold, _) in grouped.items():
            matched = [
                variant
                for variant, pred in preds_by_variant[case].items()
                if pred == gold
            ]
            if len(matched) == 1:
                only_correct[matched[0]].append(case)
        for values in only_correct.values():
            values.sort()
        result["only_correct"] = only_correct
    return result


def _load(source: str) -> Any:
    if source == "-":
        return json.load(sys.stdin)
    with open(source, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print("error: expected exactly one input", file=sys.stderr)
        return 2
    try:
        result = group_cases(_load(args[0]))
    except (json.JSONDecodeError, OSError, UnicodeError, ValueError, TypeError):
        print("error: invalid input", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
