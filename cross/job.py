import json
import os
import platform
import sys
import time
from pathlib import Path

import torch

import d10
import design


TRAIN_BLOCK = 40


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: python -B job.py MODEL_DIR EMPTY_OUT_DIR')

    started = time.time()
    model_path = sys.argv[1]
    out = Path(sys.argv[2])

    if not out.is_dir():
        raise RuntimeError('output directory missing')
    if any(out.iterdir()):
        raise RuntimeError('output directory not empty')

    os.environ['HF_HUB_OFFLINE'] = '1'
    smoke = os.environ.get('SMOKE') == '1'

    train_by_arm, test_rows = design.build()
    train_by_arm = {arm: list(rows) for arm, rows in train_by_arm.items()}
    test_rows = list(test_rows)

    if smoke:
        train_by_arm = {arm: rows[:40] for arm, rows in train_by_arm.items()}
        test_rows = test_rows[:6]

    arms = design.ARMS
    seeds = design.SEEDS

    for arm in arms:
        if arm not in train_by_arm:
            raise RuntimeError(f'missing training arm: {arm}')

    lengths = [len(train_by_arm[arm]) for arm in arms]
    if len(set(lengths)) != 1:
        raise RuntimeError('training arms have different lengths')

    train_count = lengths[0]
    if train_count == 0:
        raise RuntimeError('no training data')
    if train_count % TRAIN_BLOCK != 0:
        raise RuntimeError('training rows must be a multiple of block size')

    with open(out / 'data.json', 'w', encoding='utf-8') as handle:
        json.dump({'train': train_by_arm, 'test': test_rows}, handle, ensure_ascii=False)

    blocks = [
        list(range(start, min(start + TRAIN_BLOCK, train_count)))
        for start in range(0, train_count, TRAIN_BLOCK)
    ]
    epochs = 1 if smoke else 2

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32

    tok = d10.AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
    )
    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError('tokenizer has no pad token')
        tok.pad_token = tok.eos_token
    tok.padding_side = 'right'

    train_enc_by_arm = {
        arm: [d10.enc_train(tok, row) for row in train_by_arm[arm]]
        for arm in arms
    }
    test_enc = [d10.enc_test(tok, row) for row in test_rows]

    masks = {
        arm: [[True] * 4 for _ in train_by_arm[arm]]
        for arm in arms
    }

    prediction_rows = 0
    total_steps = 0

    with open(out / 'predictions.jsonl', 'w', encoding='utf-8') as pred_handle:
        with open(out / 'steps.jsonl', 'w', encoding='utf-8') as step_handle:
            model = d10.load(model_path, device, dtype)
            model.eval()
            rows = d10.evaluate(model, tok, test_rows, test_enc, 'base', 0, device, dtype)
            d10.put(pred_handle, rows)
            prediction_rows += len(rows)
            print(f'eval arm=base seed=0 rows={len(rows)}', flush=True)
            del model
            d10.cleanup()

            for arm in arms:
                train_enc = train_enc_by_arm[arm]
                for seed in seeds:
                    model = d10.load(model_path, device, dtype)

                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)

                    config = d10.LoraConfig(
                        task_type='CAUSAL_LM',
                        r=8,
                        lora_alpha=16,
                        target_modules=['q_proj', 'v_proj'],
                        lora_dropout=0.0,
                        bias='none',
                    )
                    model = d10.get_peft_model(model, config)
                    model.to(device)

                    for name, param in model.named_parameters():
                        param.requires_grad = ('lora_A' in name or 'lora_B' in name)

                    print(
                        f'lora arm={arm} seed={seed} sha256={d10.lora_sha(model)}',
                        flush=True,
                    )

                    total_steps += d10.train(
                        model,
                        tok,
                        train_enc,
                        blocks,
                        masks,
                        arm,
                        seed,
                        epochs,
                        device,
                        dtype,
                        step_handle,
                    )

                    model.eval()
                    rows = d10.evaluate(
                        model,
                        tok,
                        test_rows,
                        test_enc,
                        arm,
                        seed,
                        device,
                        dtype,
                    )
                    d10.put(pred_handle, rows)
                    prediction_rows += len(rows)
                    print(f'eval arm={arm} seed={seed} rows={len(rows)}', flush=True)
                    del model
                    d10.cleanup()

    summary = {
        'smoke': smoke,
        'steps': total_steps,
        'prediction_rows': prediction_rows,
        'elapsed_sec': round(time.time() - started, 3),
        'versions': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'transformers': d10.transformers.__version__,
            'peft': d10.peft.__version__,
        },
    }
    with open(out / 'summary.json', 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
