'''Offline single-GPU Qwen3 LoRA trace-mask trial.'''
import gc, hashlib, json, math, os, platform, random, sys, time
from contextlib import nullcontext
from pathlib import Path
import peft, torch, torch.nn.functional as F, transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from dataset import keep, make_data
from score import summarize

ARMS = ('full', 'drop', 'first', 'trace', 'matched')
SEEDS = (91, 173)
TRAIN_BLOCK = 40
TRAIN_BLOCKS = 12
EVAL_BATCH = 24
LR = 1e-4
CLIP = 1.0


def ac(device, dtype):
    if device.type == 'cuda' and dtype == torch.bfloat16:
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return nullcontext()


def load(path, device, dtype):
    m = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=False, dtype=dtype, attn_implementation='sdpa')
    m.config.use_cache = False
    return m.to(device)


def core(m):
    b = m.get_base_model() if hasattr(m, 'get_base_model') else m
    bb = getattr(b, 'model', None) or getattr(b, 'transformer', None)
    head = getattr(b, 'lm_head', None) or b.get_output_embeddings()
    if bb is None or head is None:
        raise RuntimeError('unsupported model layout')
    return bb, head


def one(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) != 1 or tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False) != text:
        raise RuntimeError('answer token mismatch')
    return ids[0]


def enc_train(tok, row):
    parts, answers = row['parts'], row['answers']
    if len(parts) != 4 or len(answers) != 4:
        raise RuntimeError('bad training row')
    ids, positions, targets = [], [], []
    for part, answer in zip(parts, answers):
        ids.extend(tok.encode(part, add_special_tokens=False))
        if not ids:
            raise RuntimeError('empty prefix before answer')
        positions.append(len(ids) - 1)
        target = one(tok, answer)
        targets.append(target)
        ids.append(target)
    full = ''.join(value for pair in zip(parts, answers) for value in pair)
    full_ids = tok.encode(full, add_special_tokens=False)
    decoded = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decoded != full or ids != full_ids:
        raise RuntimeError('sequence round-trip mismatch')
    return {'ids': ids, 'pos': positions, 'tgt': targets}


def enc_test(tok, row):
    ids = tok.encode(row['prefix'], add_special_tokens=False)
    if not ids:
        raise RuntimeError('empty test prefix')
    return {'ids': ids, 'gold': one(tok, row['gold'])}


def pad(seqs, tok, device):
    count, width = len(seqs), max(len(seq) for seq in seqs)
    input_ids = torch.full((count, width), tok.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(input_ids)
    for row, seq in enumerate(seqs):
        input_ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[row, :len(seq)] = 1
    return input_ids, mask


def put(handle, rows):
    for row in rows:
        print(json.dumps(row, ensure_ascii=False, separators=(',', ':')), file=handle, flush=True)


def choose_pairs(rows, count):
    chosen = set()
    for row in rows:
        if len(chosen) < count:
            chosen.add(row['pair'])
    return [row for row in rows if row['pair'] in chosen]


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def lora_sha(m):
    h = hashlib.sha256()
    for name, param in sorted(m.named_parameters()):
        if param.requires_grad:
            data = param.detach().cpu().contiguous()
            h.update(name.encode())
            h.update(str(data.dtype).encode())
            h.update(str(tuple(data.shape)).encode())
            h.update(memoryview(data.view(torch.uint8).reshape(-1).numpy()))
    return h.hexdigest()


@torch.inference_mode()
def evaluate(m, tok, test, test_enc, arm, seed, device, dtype):
    bb, head = core(m)
    out = []
    for start in range(0, len(test), EVAL_BATCH):
        idxs = list(range(start, min(start + EVAL_BATCH, len(test))))
        input_ids, mask = pad([test_enc[i]['ids'] for i in idxs], tok, device)
        last = [len(test_enc[i]['ids']) - 1 for i in idxs]
        with ac(device, dtype):
            hidden = bb(input_ids=input_ids, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
            rows = torch.arange(len(idxs), device=device)
            pos = torch.tensor(last, dtype=torch.long, device=device)
            h = hidden[rows, pos]
            logits = head(h).float()
        if not torch.isfinite(logits).all():
            raise RuntimeError('non-finite eval logits')
        probs = torch.softmax(logits, dim=-1)
        pred = logits.argmax(dim=-1)
        gold = torch.tensor([test_enc[i]['gold'] for i in idxs], dtype=torch.long, device=device)
        pg = probs.gather(1, gold[:, None]).squeeze(1)
        if not torch.isfinite(pg).all():
            raise RuntimeError('non-finite gold probability')
        for j, test_index in enumerate(idxs):
            token_id = int(pred[j])
            text = tok.decode([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            out.append({'id': test[test_index]['id'], 'arm': arm, 'seed': seed, 'token': token_id, 'pred': text, 'p_gold': float(pg[j])})
        del h, logits, probs, pg
    return out


def train(m, tok, train_enc, blocks, masks, arm, seed, epochs, device, dtype, step_handle):
    bb, head = core(m)
    m.train()
    params = [p for p in m.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError('no trainable parameters')
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    step = 0
    for _epoch in range(epochs):
        order = list(range(len(blocks)))
        random.Random(seed).shuffle(order)
        for block_index in order:
            step += 1
            idxs = blocks[block_index]
            input_ids, mask = pad([train_enc[i]['ids'] for i in idxs], tok, device)
            selected, targets = [], []
            for row, index in enumerate(idxs):
                flags = masks[arm][index]
                if len(flags) != 4:
                    raise RuntimeError('bad keep mask')
                for answer_index, flag in enumerate(flags):
                    if flag:
                        selected.append((row, train_enc[index]['pos'][answer_index]))
                        targets.append(train_enc[index]['tgt'][answer_index])
            optimizer.zero_grad(set_to_none=True)
            with ac(device, dtype):
                hidden = bb(input_ids=input_ids, attention_mask=mask, use_cache=False, return_dict=True).last_hidden_state
                loss = None
                if targets:
                    rows = torch.tensor([item[0] for item in selected], dtype=torch.long, device=device)
                    pos = torch.tensor([item[1] for item in selected], dtype=torch.long, device=device)
                    h = hidden[rows, pos]
                    logits = head(h).float()
                    labels = torch.tensor(targets, dtype=torch.long, device=device)
                    loss = F.cross_entropy(logits, labels)
            tokens = len(targets)
            if loss is None:
                loss_value, grad_norm = 0.0, 0.0
                del hidden
            else:
                if not torch.isfinite(loss).all():
                    raise RuntimeError('non-finite loss')
                loss_value = float(loss.detach().item())
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(params, CLIP)
                if not torch.isfinite(grad).all():
                    raise RuntimeError('non-finite grad norm')
                grad_norm = float(grad.item())
                optimizer.step()
                del h, logits, loss, hidden
            if not math.isfinite(loss_value) or not math.isfinite(grad_norm):
                raise RuntimeError('non-finite step metric')
            record = {'arm': arm, 'seed': seed, 'step': step, 'loss': loss_value, 'tokens': tokens, 'grad_norm': grad_norm}
            print(json.dumps(record, ensure_ascii=False, separators=(',', ':')), file=step_handle, flush=True)
    return step


def save_adapter(m, outdir):
    base = m.get_base_model() if hasattr(m, 'get_base_model') else m
    base.config._name_or_path = 'base_model'
    for config in m.peft_config.values():
        config.base_model_name_or_path = 'base_model'
    outdir.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(outdir))
    config_path = outdir / 'adapter_config.json'
    if config_path.exists():
        obj = json.loads(config_path.read_text(encoding='utf-8'))
        for key, value in list(obj.items()):
            if isinstance(value, str) and os.path.isabs(value):
                obj[key] = 'base_model'
        config_path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    if len(sys.argv) != 3:
        raise SystemExit('usage: python -B -u job.py MODEL_DIR EMPTY_OUT_DIR')
    started = time.time()
    model_path, out = sys.argv[1], Path(sys.argv[2])
    if not out.is_dir():
        raise RuntimeError('output directory missing')
    if any(out.iterdir()):
        raise RuntimeError('output directory not empty')
    smoke = os.environ.get('SMOKE') == '1'
    train_rows, test_rows = make_data()
    train_rows, test_rows = list(train_rows), list(test_rows)
    if smoke:
        train_rows = train_rows[:40]
        test_rows = choose_pairs(test_rows, 8)
    with open(out / 'data.json', 'w', encoding='utf-8') as handle:
        json.dump({'train': train_rows, 'test': test_rows}, handle, ensure_ascii=False)
    if not smoke and len(train_rows) != TRAIN_BLOCK * TRAIN_BLOCKS:
        raise RuntimeError('expected 480 training rows')
    blocks = [list(range(i, min(i + TRAIN_BLOCK, len(train_rows)))) for i in range(0, len(train_rows), TRAIN_BLOCK)]
    if not blocks:
        raise RuntimeError('no training data')
    epochs = 1 if smoke else 2
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        if tok.eos_token_id is None:
            raise RuntimeError('tokenizer has no pad token')
        tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    train_enc = [enc_train(tok, row) for row in train_rows]
    test_enc = [enc_test(tok, row) for row in test_rows]
    masks = {arm: [keep(row, arm) for row in train_rows] for arm in ARMS}
    expected = {'full': 160, 'drop': 144, 'first': 156, 'trace': 152, 'matched': 152}
    for arm in ARMS:
        for block in blocks:
            actual = sum(sum(masks[arm][index]) for index in block)
            if actual != expected[arm]:
                raise RuntimeError(f'bad position count arm={arm}: {actual} != {expected[arm]}')
    preds, total_steps = [], 0
    with open(out / 'predictions.jsonl', 'w', encoding='utf-8') as pred_handle, open(out / 'steps.jsonl', 'w', encoding='utf-8') as step_handle:
        model = load(model_path, device, dtype)
        model.eval()
        rows = evaluate(model, tok, test_rows, test_enc, 'base', 0, device, dtype)
        put(pred_handle, rows)
        preds.extend(rows)
        print(f'eval arm=base seed=0 rows={len(rows)}', flush=True)
        del model
        cleanup()
        for arm in ARMS:
            for seed in SEEDS:
                model = load(model_path, device, dtype)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                config = LoraConfig(task_type='CAUSAL_LM', r=8, lora_alpha=16, target_modules=['q_proj', 'v_proj'], lora_dropout=0.0, bias='none')
                model = get_peft_model(model, config)
                model.to(device)
                for name, param in model.named_parameters():
                    param.requires_grad = ('lora_A' in name or 'lora_B' in name)
                print(f'lora arm={arm} seed={seed} sha256={lora_sha(model)}', flush=True)
                total_steps += train(model, tok, train_enc, blocks, masks, arm, seed, epochs, device, dtype, step_handle)
                if arm == 'trace':
                    save_adapter(model, out / f'trace{seed}')
                model.eval()
                rows = evaluate(model, tok, test_rows, test_enc, arm, seed, device, dtype)
                put(pred_handle, rows)
                preds.extend(rows)
                print(f'eval arm={arm} seed={seed} rows={len(rows)}', flush=True)
                del model
                cleanup()
    score = summarize(test_rows, preds)
    summary = {'elapsed_sec': round(time.time() - started, 3), 'versions': {'python': platform.python_version(), 'torch': torch.__version__, 'transformers': transformers.__version__, 'peft': peft.__version__}, 'steps': total_steps, 'score': score, 'smoke': smoke, 'epochs': epochs, 'train_rows': len(train_rows), 'test_rows': len(test_rows), 'prediction_rows': len(preds)}
    with open(out / 'summary.json', 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f'final steps={total_steps} elapsed={summary["elapsed_sec"]}', flush=True)


if __name__ == '__main__':
    main()
