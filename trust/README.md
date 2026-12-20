# 43 more correct answers, 301 new mistakes

[中文](README.zh-CN.md) · [Home](../README.md)

Before rolling out a higher-scoring prompt for customer support, check which requests it gets wrong that the old prompt handled correctly.

We asked Qwen3-8B to classify 640 banking messages using five instructions each. We reversed the 16 options, assigned fresh letters from A to P and scored by category. Correct answers went from 2,315 to 2,358 out of 3,200.

|Same message and instruction|Predictions|
|---|---:|
|Right both times|2,014|
|Wrong to right|344|
|Right to wrong|301|
|Wrong both times|541|

Those 301 regressions affected **111 distinct messages**. To see where a change breaks an important workflow, run the following from the repository root and look up the original requests by ID.

```sh
python paired_check.py results/order-example.json
python review_cases.py results/order-example.json > review.json
```

Look at `only_correct.before` in `review.json`. For example, `001-v2` and `001-v4` refer to the same message under two instructions. When using your own logs, convert answer letters back to categories first. Otherwise a change of letter can look like a change of decision.

## When the totals look close

In our first test we held messages, options and their order fixed and varied only the English classification instruction. Under the default wording, both models were right on 393 messages and wrong on 143. Only 4B got 53 right and only 8B got 51 right.

|Model|Default /640|All five right /640|All five wrong /640|Same wrong class five times /640|Changed answer /640|Correct /3,200|
|---|---:|---:|---:|---:|---:|---:|
|Qwen3-4B|446|387|150|122|131|2,188|
|Qwen3-8B|444|417|132|103|120|2,315|

Columns overlap. Of the 103 consistent 8B misses, 12 were labeled “declined transfer” and repeatedly assigned “declined card payment.” Pull the original labels as well as the predictions for review. The 8B lead was 3.97 percentage points in overall accuracy, paired 95% interval [1.41, 6.50], and 4.69 points in all-five accuracy [1.72, 7.66].

**What if the two scores were exactly equal?** In a [predefined comparison](PROTOCOL.md), we applied the same case weights to both models. Surplus hits totaled 184 on messages favoring 4B and 311 on messages favoring 8B. Weighting the latter messages at 184/311 and all others at one gave both 71.75% accuracy, with an effective sample size of about 622. All-five success was 65.17% and 65.75% respectively. Consistent errors were also close at 17.52% and 17.34%. These artificial weights depend on known outcomes. They cannot guide a deployment choice.

## If you can review one in five

We simulated selecting 128 messages per model by disagreement on the first three instructions or by low top-choice probability on the default instruction. We counted errors among the selected messages. Fractional totals are expectations under random tie breaking. Instruction 0 is the default. We did not use predictions on instructions 3 and 4 for selection.

|Model|Instructions|All errors|Random review|Three-way disagreement|Low confidence on one pass|
|---|---|---:|---:|---:|---:|
|4B|0|194|38.8|61.6|72|
|8B|0|196|39.2|81.8|81|
|4B|3+4|422|84.4|143.3|163|
|8B|3+4|358|71.6|124.1|133|

If your interface exposes scores, low confidence is a cheap comparison to try first. On 8B's default instruction, using three predictions found about 0.8 more errors. Intervals for the differences covered zero in all four rows. We did not measure how many errors a reviewer would fix.

## What happens to repeated errors when the options move?

The [follow-up](CROSS.md) used the same cases. Group 0 replayed the original. Group 1 swapped letters, 2 reversed rows and 3 reversed rows and reassigned letters. Each row compares 3,200 predictions with the original run by category. The last column is restricted to messages with five identical errors in the first run, 122 for 4B and 103 for 8B.

|Model|Group|Changed class|Wrong to right|Right to wrong|Total right|Previously consistent misses now right on all five|
|---|---|---:|---:|---:|---:|---:|
|4B|0|5|2|3|2,187|0|
|4B|1|480|134|207|2,115|2|
|4B|2|966|320|381|2,127|19|
|4B|3|936|359|324|2,223|26|
|8B|0|4|2|0|2,317|0|
|8B|1|512|172|214|2,273|3|
|8B|2|843|299|331|2,283|21|
|8B|3|818|344|301|2,358|27|

Of the 417 messages 8B got right under all five instructions, 69 lost that status in group 3. Across all 15 changed prompts per item, 32 of its 103 consistent misses always repeated the original mistake, 51 were right at least once, and 20 changed their answer but never got it right. The corresponding 4B counts were 29, 51 and 42. Spotting a correct answer after the fact does not tell us how to pick it in advance.

Even replays differed slightly. Both runs batched by length, so batch membership could change. We did not isolate the cause. Groups 1 and 2 also put the letters in descending order, which complicates any claim about letter, position or content preferences.

## Reproduce

Start at the repository root. Rescoring uses Python 3.10+ and its standard library. Sample files are in `../results/`. The 2,000 paired bootstrap samples keep both models and all five instructions together per message. Intervals exclude uncertainty from choosing models, instructions and tasks.

```sh
cd trust
python -B analyze.py replay/original.jsonl
python -B bootstrap.py replay/original.jsonl
python -B cross_audit.py replay/original.jsonl replay/crossed.jsonl
python -B examples_for_review.py replay/original.jsonl replay/crossed.jsonl examples-out
python -B -m unittest -q test_audit
```

To rerun inference, stay in `trust/` and supply your local [4B](https://huggingface.co/Qwen/Qwen3-4B) and [8B](https://huggingface.co/Qwen/Qwen3-8B) paths and fresh output directory names. We used the non-thinking chat template with `Answer:` and a newline as the assistant prefix. We used FP32 scoring and softmax over the single-token choices A–P, taking the highest-scoring letter. These relative probabilities are uncalibrated.

RTX PRO 6000 · Python 3.12.3 · torch 2.8.0+cu128 · transformers 4.57.6 · BF16 · SDPA · batch 32. Both tokenizer.json SHA-256 hashes match `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`.

```sh
set -eu
curl -fL https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/test.csv -o test.csv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
unset SMOKE
M8=/path/to/Qwen3-8B
M4=/path/to/Qwen3-4B
python -B driver.py "$M8" run-original "$M4"
python -B crossed.py "$M8" run-crossed "$M4"
python -B recode.py run-original/predictions.jsonl run-crossed/predictions.jsonl replay-new
python -B analyze.py replay-new/original.jsonl
python -B cross_audit.py replay-new/original.jsonl replay-new/crossed.jsonl
```

## Data

Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/). [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CSV source](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/test.csv).

We selected all 40 examples from each of 16 test categories and added instructions and options. See [design.py](design.py). Pretraining overlap is unknown. This subset does not measure full 77-class accuracy, customer paraphrases, free generation or live outcomes.

No message text or weights are bundled. Replay files replace source IDs in ascending order, assign A to each reference class and assign other choices letters in order of first occurrence per message. The crossed file then reapplies the group transformation. This preserves correctness, answer equality and confidence. Recoded letters cannot be used to infer original letter preferences. BANKING77 retains CC BY 4.0. The project [license](../LICENSE) applies to original contributions.
