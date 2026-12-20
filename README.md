# Trace Mask Lab

[中文](README.zh-CN.md) · [Banking results](trust/README.md) · [Stock ledger experiments](EXPERIMENTS.md) · [MITNC-1.0](LICENSE)

**Two models finish two answers apart. Would you switch?**

We asked Qwen3-4B and Qwen3-8B to route the same 640 [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) messages to one of 16 categories. On our default instruction they got 446 and 444 right. Switching from 4B to 8B would fix **51** classifications and break **53** that were correct. That gives you 104 requests to check. Do the losses include errors you care more about than the gains?

**Get those IDs from your existing evaluation logs.** Trace Mask Lab compares answers against your reference labels. It runs locally with Python 3.10+ and the standard library. No model calls or uploads.

## Try it with the included results

```sh
python paired_check.py results/switch-example.json
python review_cases.py results/switch-example.json > review.json
```

Open `review.json`. Under `only_correct`, the `4B` list contains the 53 regressions, starting with `027`, `037`, `039`. The `8B` list contains the 51 gains. With your own data, use those IDs to pull the original requests and check the cost of each kind of mistake.

| Decision | Input file for either command | What to check |
|---|---|---|
| Change a prompt layout? | [order-example.json](results/order-example.json) | Same 8B model. Reversing the options and assigning fresh letters gained 43 correct predictions overall. `only_correct.before` lists 301 regressions across 3,200 message–instruction pairs. |
| Accept the answer if the model repeats it? | [banking-example.json](results/banking-example.json) | Five instructions on the same messages. `cases.stable_wrong` finds 103 items where 8B repeated the same incorrect class five times. |
| Trust one familiar template? | [format-example.json](results/format-example.json) | An inventory adapter got 284 of 320 right in the familiar format. Only 100 passed all three. |

## Use your own results

Save a UTF-8 JSON array with four string fields. Use `case` for the same request, `variant` for a model version or prompt, `gold` for the reference and `pred` for the prediction. Here the newer version loses one case.

```json
[
  {"case":"a","variant":"before","gold":"return","pred":"return"},
  {"case":"a","variant":"after","gold":"return","pred":"exchange"},
  {"case":"b","variant":"before","gold":"refund","pred":"refund"},
  {"case":"b","variant":"after","gold":"refund","pred":"refund"}
]
```

Run `python review_cases.py my-eval.json` for IDs or `python paired_check.py my-eval.json` for scores. Both accept `-` for standard input. In Python use `review_cases.group_cases(rows)` or `paired_check.summarize(rows)`.

- Use the same two or more variants for every case, exactly once each. Keep one gold label per case. Empty predictions count as misses. Exact matching preserves spaces and case. Convert shuffled choice letters back to category names before comparing.
- The four ID lists are `always_correct`, `sometimes_correct`, `stable_wrong` and `changed_all_wrong`. The last group changes answers without ever getting one right. With two variants, `only_correct` also splits the mixed group by which version succeeded.
- `inconsistent` includes switches between two wrong answers. In `pairwise`, `left_only` counts cases only the left variant got right. Compare all-correct rates with the same set of variants.
- Check that the task meaning survived edits and that your expected cases and variants are present. The scripts can catch incomplete pairs but cannot detect a case missing from the entire file. They cannot judge whether the reference label is right. Keep sensitive logs local.

Run `python -B -m unittest -q test_paired_check test_review_cases test_lab` to test the tools.

## More evidence

[Banking prompt tests](trust/README.md) compare the two models, simulate reviewing 20% of cases, and check how much the order of choices matters. The included replay files contain recoded predictions without customer text. [Data source and attribution](trust/README.md#data).

## Training experiments

A stock ledger contains an error, a second value calculated from that error, and a later independent count. Should supervised training skip the first value, skip both, or discard the entire example? We compared five loss masks, then replayed a fixed set of cases under three presentations. [Reproduce the experiments](EXPERIMENTS.md) with your own local Qwen3-8B installation.

The inventory sample is the noisy-history split for seed 91. The second adapter scored 293 in the familiar format and 97 across all three. Both receive the correct physical count before the final requests. The task measures a single next-token answer after that correction. It does not test autonomous error detection.

[D12 · One presentation per training example](cross/README.md) compares single-format and mixed-format supervision using the same number of training rows. On two unseen presentations, mixing formats reduced average accuracy by 3.96 percentage points in the primary comparison.

## License

[MIT + NO CLAUDE, MITNC-1.0](LICENSE) applies to the original files in this repository. It excludes Anthropic and the other parties defined in Section 2. This is a source-available project. The license text follows [the-shop/mitnc](https://github.com/the-shop/mitnc). Dependencies and separately obtained model weights keep their own terms. No weights are distributed here. The BANKING77 data retain their own license.
