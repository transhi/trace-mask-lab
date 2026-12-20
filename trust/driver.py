import gc
import json
import math
import os
import platform
import sys
import time
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from design import examples

LETTERS = tuple("ABCDEFGHIJKLMNOP")
BATCH, MAX_LEN = 32, 2048
SMOKE = os.environ.get("SMOKE") == "1"


def tokenize_rows(tok, rows):
    singles = [tok.encode(ch, add_special_tokens=False) for ch in LETTERS]
    if any(len(x) != 1 for x in singles):
        raise ValueError("option letter is not one token")
    singles = [x[0] for x in singles]
    option_ids, records = None, []
    for r in rows:
        text = tok.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prefix = text + "Answer:\n"
        ids = tok.encode(prefix, add_special_tokens=False)
        if not ids or len(ids) > MAX_LEN:
            raise ValueError("bad sequence length")
        cur = []
        for ch, sid in zip(LETTERS, singles):
            if tok.encode(prefix + ch, add_special_tokens=False) != ids + [sid]:
                raise ValueError("option token boundary changed by prefix")
            cur.append(sid)
        if option_ids is None:
            option_ids = cur
        elif cur != option_ids:
            raise ValueError("inconsistent option token ids")
        records.append(ids)
    if len(set(option_ids)) != 16:
        raise ValueError("option token ids are not unique")
    return records, option_ids


def model_info(model, option_ids):
    c = model.config
    return {
        "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "hidden_size": getattr(c, "hidden_size", None),
        "num_hidden_layers": getattr(c, "num_hidden_layers", None),
        "num_attention_heads": getattr(c, "num_attention_heads", None),
        "num_key_value_heads": getattr(c, "num_key_value_heads", None),
        "vocab_size": getattr(c, "vocab_size", None),
        "max_position_embeddings": getattr(c, "max_position_embeddings", None),
        "lm_head_shape": list(model.lm_head.weight.shape),
        "option_token_ids": list(option_ids),
    }


def main():
    if len(sys.argv) != 4:
        raise SystemExit(f"usage: python {sys.argv[0]} PATH_8B OUTDIR PATH_4B")
    eight, out, four = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    pred_path, summary_path = (
        os.path.join(out, "predictions.jsonl"),
        os.path.join(out, "summary.json"),
    )
    if os.path.exists(pred_path) or os.path.exists(summary_path):
        raise FileExistsError("refusing to overwrite existing output")
    rows = list(examples())
    if not rows:
        raise ValueError("no examples")
    if SMOKE:
        rows = rows[:20]
    if any(r["gold"] not in LETTERS for r in rows):
        raise ValueError("invalid gold label")
    n = len(rows)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    print(f"device={device} dtype={dtype} samples={n} smoke={SMOKE}")
    models, seconds, global_opts = {}, {}, None
    total_t0 = time.perf_counter()
    with open(pred_path, "x", encoding="utf-8") as pred_f:
        for tag, path in (("4B", four), ("8B", eight)):
            t0 = time.perf_counter()
            tok = AutoTokenizer.from_pretrained(
                path, local_files_only=True, trust_remote_code=False
            )
            model = AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                trust_remote_code=False,
                dtype=dtype,
                attn_implementation="sdpa",
            )
            model.to(device).eval()
            tok.padding_side = "right"
            records, option_ids = tokenize_rows(tok, rows)
            if global_opts is None:
                global_opts = option_ids
            elif option_ids != global_opts:
                raise ValueError("option token ids differ across models")
            pad_id = (
                tok.pad_token_id
                if tok.pad_token_id is not None
                else (tok.eos_token_id or 0)
            )
            order = sorted(range(n), key=lambda i: len(records[i]))
            results, done = [None] * n, 0
            with torch.inference_mode():
                for k in range(0, n, BATCH):
                    batch_idx = order[k : k + BATCH]
                    lens = [len(records[i]) for i in batch_idx]
                    mlen = max(lens)
                    ids = torch.full(
                        (len(batch_idx), mlen), pad_id, dtype=torch.long, device=device
                    )
                    mask = torch.zeros_like(ids)
                    for j, i in enumerate(batch_idx):
                        seq = records[i]
                        ids[j, : len(seq)] = torch.tensor(
                            seq, dtype=torch.long, device=device
                        )
                        mask[j, : len(seq)] = 1
                    hidden = model.model(
                        input_ids=ids, attention_mask=mask, use_cache=False
                    ).last_hidden_state
                    last = torch.tensor(lens, dtype=torch.long, device=device) - 1
                    h = hidden[
                        torch.arange(len(batch_idx), device=device), last
                    ].float()
                    w = model.lm_head.weight[option_ids].float()
                    probs = torch.softmax(F.linear(h, w), dim=-1)
                    if not torch.isfinite(probs).all():
                        raise ValueError("non-finite probabilities")
                    confs, preds = probs.max(dim=-1)
                    for j, i in enumerate(batch_idx):
                        conf = float(confs[j].item())
                        if not math.isfinite(conf):
                            raise ValueError("non-finite confidence")
                        r = rows[i]
                        results[i] = {
                            "id": int(r["id"]),
                            "variant": int(r["variant"]),
                            "gold": r["gold"],
                            "pred": LETTERS[int(preds[j].item())],
                            "conf": conf,
                            "model": tag,
                        }
                    done += len(batch_idx)
                    print(f"{tag} {done}/{n}")
            models[tag] = model_info(model, option_ids)
            for r in results:
                pred_f.write(json.dumps(r, separators=(",", ":")) + "\n")
            pred_f.flush()
            seconds[tag] = time.perf_counter() - t0
            print(f"{tag} total: {n}")
            del model, tok, hidden, h, w, probs, confs, preds, ids, mask, last
            gc.collect()
            device.type == "cuda" and torch.cuda.empty_cache()
    seconds["total"] = time.perf_counter() - total_t0
    summary = {
        "models": models,
        "seconds": seconds,
        "samples": n,
        "smoke": SMOKE,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "hardware": {
            "device": str(device),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "cpu_count": os.cpu_count(),
        },
    }
    with open(summary_path, "x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"done total: {n}")


if __name__ == "__main__":
    main()
