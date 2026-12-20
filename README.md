# Trace Mask Lab

**How many answers survive a rewrite?** Run the same cases through different prompts, then score them together. [中文说明](README.zh-CN.md) · [Experiment notes](EXPERIMENTS.md) · [MITNC-1.0](LICENSE)

One of our 8B adapters got **284 of 320** inventory cases right in a familiar format. Only **100 of the same 320** were right in all three formats. Try the actual predictions with one Python file. No GPU, network, credentials or pip packages required.

```sh
python paired_check.py results/format-example.json
```

| Familiar | Rewrite A | Rewrite B | All three correct | At least one correct | Predictions changed |
|---:|---:|---:|---:|---:|---:|
|284|160|153|100|300|207|

The first three columns use the same 320 underlying cases. Requiring success on every variant is a stricter test. Compare that number only across identical variant sets. A model can be consistent and wrong.

## Try your own model

Use Python 3.10 or later. Save a UTF-8 JSON array of predictions from a single model and run `python paired_check.py my-eval.json`. Pipe the array to `python paired_check.py -` or import `summarize` from [paired_check.py](paired_check.py).

```json
[
  {"case":"a","variant":"plain","gold":"return","pred":"return"},
  {"case":"a","variant":"chat","gold":"return","pred":"replace"},
  {"case":"b","variant":"plain","gold":"refund","pred":"refund"},
  {"case":"b","variant":"chat","gold":"refund","pred":"refund"}
]
```

- Use the same string case ID and gold label for every version of a question. Keep the underlying task fixed. Normalize equivalent labels before scoring if your interface changes the answer space.
- Every case must include the same two or more variants exactly once. An empty prediction is a miss. Exact string matching preserves case and whitespace. Missing cases or variants absent from the entire input cannot be detected without an external manifest.
- `inconsistent` counts cases with differing predictions, including different wrong answers. In `pairwise`, `left_only` counts cases where only the left member of that pair was correct. The tool validates records. The caller is responsible for checking that two prompts really mean the same thing.
- Run `python -B -m unittest -q test_paired_check test_lab` for the test suite. See [the example data](results/format-example.json) for 960 synthetic-task predictions stripped down to four fields.

## Training experiments

A stock ledger contains an error, a second value calculated from that error, and a later independent count. Should supervised training skip the first value, skip both, or discard the entire example? We compared five loss masks, then replayed a fixed set of cases under three presentations. [Reproduce the experiments](EXPERIMENTS.md) with your own local Qwen3-8B installation.

The sample above is the noisy-history split for seed 91. The second adapter scored 293 in the familiar format and 97 across all three. Both receive the correct physical count before the final requests. The task measures a single next-token answer after that correction. It does not test autonomous error detection.

[D12 · One presentation per training example](cross/README.md) compares single-format and mixed-format supervision using the same number of training rows. On two unseen presentations, mixing formats reduced average accuracy by 3.96 percentage points in the primary comparison.

## License

[MIT + NO CLAUDE, MITNC-1.0](LICENSE) applies to the original files in this repository. It excludes Anthropic and the other parties defined in Section 2. This is a source-available project. The license text follows [the-shop/mitnc](https://github.com/the-shop/mitnc). Dependencies and separately obtained model weights keep their own terms. No weights are distributed here.
