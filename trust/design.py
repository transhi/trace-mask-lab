import csv
import hashlib
from pathlib import Path

CSV_NAME = "test.csv"
CSV_SHA256 = "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"
EXPECTED_DATA_ROWS = 3080

NEWLINE = chr(10)
SEPARATOR = NEWLINE + NEWLINE

LABELS = (
    "pending_cash_withdrawal",
    "declined_cash_withdrawal",
    "cash_withdrawal_not_recognised",
    "cash_withdrawal_charge",
    "pending_card_payment",
    "declined_card_payment",
    "card_payment_not_recognised",
    "card_payment_fee_charged",
    "pending_transfer",
    "declined_transfer",
    "transfer_not_received_by_recipient",
    "failed_transfer",
    "pending_top_up",
    "top_up_failed",
    "top_up_reverted",
    "balance_not_updated_after_bank_transfer",
)

INSTRUCTIONS = (
    "Which intent best describes this customer's message?",
    "Route this customer request to the best matching category.",
    "What issue is the customer contacting support about? Select the closest intent.",
    "Assign the following banking inquiry to one category.",
    "Choose the label that best captures the customer's main concern.",
)

PER_LABEL = 40
LETTERS = "ABCDEFGHIJKLMNOP"
EXPECTED_EXAMPLES = len(LABELS) * PER_LABEL * len(INSTRUCTIONS)


def _validate_labels(labels):
    if len(labels) != 16:
        raise ValueError("There must be exactly 16 labels")
    if len(set(labels)) != len(labels):
        raise ValueError("Labels must be unique")
    for label in labels:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Labels must be non-empty strings")
    return tuple(labels)


def _load_rows():
    path = Path(__file__).resolve().parent / CSV_NAME
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != CSV_SHA256:
        raise ValueError("Unexpected SHA-256 for test.csv")

    rows = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Missing CSV header")
        if "text" not in reader.fieldnames or "category" not in reader.fieldnames:
            raise ValueError("CSV must contain text and category columns")
        for index, row in enumerate(reader):
            text = row.get("text")
            category = row.get("category")
            if text is None or category is None:
                raise ValueError("CSV row is missing a required field")
            rows.append((index, text, category))

    if len(rows) != EXPECTED_DATA_ROWS:
        raise ValueError(f"Expected {EXPECTED_DATA_ROWS} data rows, got {len(rows)}")
    return rows


def _select_rows(rows):
    counts = {label: 0 for label in LABELS}
    selected = []
    for index, text, category in rows:
        if category in counts and counts[category] < PER_LABEL:
            if not text or not text.strip():
                raise ValueError("Selected customer text must be non-empty")
            counts[category] += 1
            selected.append((index, text, category))
    missing = [label for label in LABELS if counts[label] != PER_LABEL]
    if missing:
        raise ValueError(
            f"Expected {PER_LABEL} rows for each label; missing: {missing}"
        )
    return selected


def _option_data(index, gold_label):
    ordered = sorted(
        LABELS,
        key=lambda label: hashlib.sha256(
            f"banking-v1|{index}|{label}".encode("utf-8")
        ).hexdigest(),
    )
    lines = []
    gold_letter = None
    for letter, label in zip(LETTERS, ordered):
        if label == gold_label:
            gold_letter = letter
        lines.append(f"{letter}. {label.replace('_', ' ')}")
    if gold_letter is None:
        raise ValueError("Gold label is not among the candidate labels")
    return NEWLINE.join(lines), gold_letter


def examples():
    _validate_labels(LABELS)
    rows = _select_rows(_load_rows())
    result = []
    for index, text, category in rows:
        options_block, gold = _option_data(index, category)
        for variant, instruction in enumerate(INSTRUCTIONS):
            prompt = (
                instruction
                + SEPARATOR
                + "Customer: "
                + text
                + SEPARATOR
                + options_block
                + SEPARATOR
                + "Reply with one letter (A to P)."
            )
            result.append(
                {
                    "id": int(index),
                    "variant": int(variant),
                    "prompt": prompt,
                    "gold": gold,
                }
            )
    if len(result) != EXPECTED_EXAMPLES:
        raise ValueError("Unexpected number of examples")
    return result
