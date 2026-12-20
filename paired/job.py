import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from transformers import AutoTokenizer
from peft import PeftModel
import d10
import dataset

FORMATS = ("original", "stock", "ledger", "note")
TEMPLATES = (
    ("stock", dataset._TRAIN_TEMPLATE),
    ("ledger", dataset._REWRITE_A),
    ("note", dataset._REWRITE_B),
)
MODELS = ("base", "trace91", "trace173")


def load_base(model_path, device, dtype):
    return d10.load(model_path, device, dtype)


def main():
    t0 = time.perf_counter()
    if len(sys.argv) != 3:
        raise SystemExit("usage: python -B job.py /local/model trial")

    model_path = sys.argv[1]
    trial = Path(sys.argv[2])
    if not trial.is_dir():
        raise SystemExit("trial must exist")
    if any(trial.iterdir()):
        raise SystemExit("trial must be empty")

    smoke = os.environ.get("SMOKE") == "1"

    train, test = dataset.make_data()
    if smoke:
        test = test[:4]
        assert len(test) == 4, len(test)
    else:
        assert len(test) == 640, len(test)

    formats = {"original": [dict(row) for row in test]}
    for name, _ in TEMPLATES:
        formats[name] = []

    for row in test:
        ans = dataset._answers(row["ops"], row["dirty"])
        assert ans[-1] == row["gold"]
        matched = 0
        for name, template in TEMPLATES:
            parts = dataset._render(template, row["ops"])
            prefix = dataset._prefix(parts, ans)
            if prefix == row["prefix"]:
                matched += 1
            new_row = dict(row)
            new_row["prefix"] = prefix
            formats[name].append(new_row)
        assert matched == 1, (row["id"], matched)

    env_trial = os.environ.get("D10_TRIAL")
    if env_trial:
        d10_trial = Path(env_trial)
    else:
        d10_trial = Path(__file__).resolve().parent.parent / "D10" / "trial"

    adapters = {
        "trace91": d10_trial / "trace91",
        "trace173": d10_trial / "trace173",
    }
    for path in adapters.values():
        assert path.is_dir(), path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    counts = {model: {fmt: 0 for fmt in FORMATS} for model in MODELS}

    def evaluate_all(model, tag, arm, seed, handle):
        for fmt in FORMATS:
            rows = formats[fmt]
            test_enc = [d10.enc_test(tok, row) for row in rows]
            got = d10.evaluate(
                model, tok, rows, test_enc, arm, seed, device, dtype
            )
            assert len(got) == len(rows), (tag, fmt, len(got), len(rows))
            for i, item in enumerate(got):
                assert item["id"] == rows[i]["id"], (
                    tag, fmt, i, item.get("id"), rows[i]["id"]
                )
                item["fmt"] = fmt
            d10.put(handle, got)
            counts[tag][fmt] = len(got)

    with (trial / "predictions.jsonl").open("x", encoding="utf-8") as handle:
        model = load_base(model_path, device, dtype)
        model.eval()
        evaluate_all(model, "base", "base", 0, handle)
        del model
        d10.cleanup()

        for tag, seed in (("trace91", 91), ("trace173", 173)):
            base = load_base(model_path, device, dtype)
            base.eval()
            model = PeftModel.from_pretrained(
                base,
                str(adapters[tag]),
                local_files_only=True,
                is_trainable=False,
            )
            model.eval()
            evaluate_all(model, tag, "trace", seed, handle)
            del model
            del base
            d10.cleanup()

    total = sum(counts[model][fmt] for model in MODELS for fmt in FORMATS)
    summary = {
        "smoke": smoke,
        "counts": counts,
        "total_rows": total,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    with (trial / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
