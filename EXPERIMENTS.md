# Reproducing the stock ledger experiments

[中文](EXPERIMENTS.zh-CN.md) · [Home](README.md)

We tested two decisions. Is it worth marking every label that inherits an earlier error? On this task the extra masking did not pay off. Is a familiar template enough for acceptance testing? The paired tests below show how many cases a single template missed.

The generator creates synthetic single-item ledgers. It supplies inputs, answers and known locations of injected errors. The small integer state space makes independent answer checking cheap. No original business records or model weights are included.

## D10 · Which targets should contribute to the loss?

Example `train-0037` starts with 7 items. Shipping 6 leaves 1, restocking 5 gives 6, an independent count confirms 6. Then ship 3 and refuse a request for 9 because only 3 remain. The logged targets are **2, 7, 6, 3**. The second figure is wrong relative to reality and arithmetically consistent with the first mistake.

We used 480 rows with exactly 48 such errors. Each row supplies four one-token targets. All five arms see the same inputs. A mask removes direct loss at a position. Earlier text stays in the context. At evaluation time each prompt already includes the correct count. Only the final stock digit is predicted by full-vocabulary argmax. Non-digit predictions count as incorrect.

| Arm | Loss targets kept in each batch of 40 | Rule |
|---|---:|---|
| full | 160 | Keep all four per row |
| drop | 144 | Suppress supervision on all four targets of each corrupted row |
| first | 156 | Suppress the first error |
| trace | 152 | Suppress both erroneous balances |
| matched | 152 | Suppress the first error and as many second balances sampled independently within each batch and shipment outcome category |

Two epochs of 12 batches each, AdamW at 0.0001, gradient clipping at 1, no weight decay. LoRA on Qwen3-8B query and value projections, rank 8, alpha 16, dropout 0. Seeds 91 and 173. Initial trainable weights and batch order were matched within each seed. The baseline uses no adapter.

Two test splits have 160 cases each, both clean and corrupted history for every case. Training and the two splits are disjoint on the triple of audited count and last two shipment requests. We balance the four patterns of accepted or refused requests in each split. The rewrite split uses two alternative ledger formats.

| Correct out of 160 | Familiar, corrupted history | Rewritten, corrupted history | Rewritten, clean history |
|---|---:|---:|---:|
| base | 62 | 33 | 42 |
| full | 141 / 148 | 79 / 79 | 76 / 76 |
| drop | 140 / 148 | 77 / 75 | 75 / 76 |
| first | 142 / 143 | 79 / 78 | 78 / 79 |
| trace | 141 / 146 | 79 / 77 | 78 / 76 |
| matched | 143 / 146 | 79 / 78 | 77 / 77 |

The primary test compared trace against first and matched on rewritten prompts with a corrupted history. We required gains on both seeds, an average gain of at least 5 percentage points against each, positive lower bounds on both paired intervals and a clean-history loss of at most 2 points. Trace averaged −0.31 points against each control. Both intervals included zero. The intervals resample scenarios after averaging seeds and do not estimate variation over new training runs. See [full summary](results/d10-summary.json). We found no reason to prefer a more detailed error mask here.

## D11 · Keep the case fixed

D10 changed cases along with formats. D11 was a follow-up after seeing those scores. We reloaded the two retained trace adapters and the base model, then rendered all 320 held-out cases in each format. We kept the order of events and numeric values fixed. The wording, length and arrangement of instructions change together.

| History | Model | stock | ledger | note | All three |
|---|---|---:|---:|---:|---:|
| Corrupted | Base | 120 | 50 | 74 | 1 |
| Corrupted | Trace 91 | 284 | 160 | 153 | 100 |
| Corrupted | Trace 173 | 293 | 157 | 149 | 97 |
| Clean | Base | 105 | 88 | 80 | 51 |
| Clean | Trace 91 | 298 | 163 | 153 | 108 |
| Clean | Trace 173 | 295 | 164 | 148 | 109 |

All columns have denominator 320. The all-three metric was added after looking at the paired results. In the corrupted split for trace 91, stock alone beat ledger on 137 cases and lost to it on 13. The drop in scores on both rewrites also appears with clean histories. Neither causation by a particular token nor generalization beyond these tasks follows.

Replaying D10 in the original batches reproduced all 1,920 next-token IDs. Regrouping examples by format changed 15 IDs for otherwise identical prompts. Replacing those predictions with the originals changed the two all-three counts on corrupted histories to 99 and 97. We have not isolated the cause of these changes. See [paired results](results/d11-comparison.json).

## Commands

For CPU checks use only the Python standard library.

```sh
python -B dataset.py
python -B -m unittest -q test_lab test_paired_check
python -B paired_check.py results/format-example.json
```

The GPU experiment used Python 3.12.3, torch 2.8.0+cu128, transformers 4.57.6, peft 0.18.0, accelerate 1.16.0 and tokenizers 0.22.2 on one RTX PRO 6000. Provide your local [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) directory. The tokenizer.json SHA-256 in our run was `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`. Fresh training runs can vary with software and hardware.

Run from the project root in a POSIX shell with new output directories. The trainer evaluates 11 model configurations and saves only the two trace adapters. The replay script imports the original trainer under a different name so it can reuse the exact encoding and inference functions.

```sh
set -eu
MODEL=/path/to/Qwen3-8B
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
unset SMOKE
mkdir trial
python -B job.py "$MODEL" trial
python -B score.py trial > d10-rescore.json

mkdir replay-kit replay-trial
cp dataset.py score.py paired/job.py paired/compare.py replay-kit/
cp job.py replay-kit/d10.py
export D10_TRIAL="$PWD/trial"
python -B replay-kit/job.py "$MODEL" replay-trial
python -B replay-kit/compare.py replay-trial trial > d11-rescore.json
```

Compare `d10-rescore.json` with the `score` field in your own `trial/summary.json`. In the D11 report inspect `original_token_differences` before comparing formats. Keep trial directories private if you substitute your own inputs.

## Related work

[Sclar et al.](https://arxiv.org/abs/2310.11324) study prompt formatting sensitivity. [Liu et al.](https://arxiv.org/abs/2606.11643) study training with multiple answer formats. The ledger experiments use their own synthetic tasks and vary the prompt while keeping the answer a single digit. These are independent experiments.
