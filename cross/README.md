# D12 · Training with one presentation per example

[中文](README.zh-CN.md) · [Home](../README.md)

We kept the single format for this ledger task. With 480 examples and one presentation per example, splitting the data across three templates cost 3.96 percentage points on two unseen formats.

Does varying the input presentation across different examples help on two unseen formats, without presenting any example more often?

| Prefix | Training data |
|---|---|
| single | 480 rows in the familiar presentation |
| multi | 160 rows in each of three presentations, still 480 rows total |

Each arm has a clean version and a noise version. The latter has 48 rows with two incorrect intermediate balances followed by an accurate physical count. All four positions receive supervision in every arm. Each source item has exactly one presentation, repeated over two epochs. Input lengths per epoch total 60,960 tokens for single and 60,800 for multi. The number of targets is fixed at 1,920 per epoch. The baseline and all 12 training runs start from the original Qwen3-8B. Settings follow [D10](../EXPERIMENTS.md) with three seeds (91, 173, 257).

The new test has 80 triples of audited stock and two shipment requests, two different starting histories per triple, a clean and corrupted version per history, and three presentations per version. We exclude all previous five-number cases and testing triples. Inputs vary in wording, length and layout. All answers are single digits.

**Decision rule set before training.** Compare multi against single using noisy supervision and corrupted histories. Require a mean gain of at least five percentage points on each fresh presentation, positive combined gains for every seed, a positive lower bound for the combined paired interval, and no more than two points of average loss on the familiar presentation. The interval uses 2,000 stratified bootstrap resamples of triples, averaging histories and seeds within each triple. Other comparisons are descriptive.

## Reproduce

Use the environment in [EXPERIMENTS.md](../EXPERIMENTS.md) and run from the repository root. No adapters are retained for D12.

```sh
set -eu
mkdir cross-kit cross-trial
cp dataset.py score.py cross/design.py cross/job.py cross/analyze.py cross-kit/
cp job.py cross-kit/d10.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
unset SMOKE
python -B cross-kit/job.py /path/to/Qwen3-8B cross-trial
python -B cross-kit/analyze.py cross-trial > cross-rescore.json
```

The reanalysis outputs the contents of the `statistics` field in [the report](../results/d12-summary.json). Score differences in the JSON use a scale of −1 to +1.

## What happened

The intervention missed the adoption rule. For the primary comparison, the average across the two new presentations fell **3.96 percentage points**. All three seeds were lower (−2.19, −5.63 and −4.06 points). The paired descriptive 95% interval was [−6.46, −1.77] points. Familiar-format accuracy fell 3.13 points. Requiring all three correct produced **the same total** in both arms.

Counts below use corrupted test histories. Each entry is out of 480 scenario–seed combinations, from the same 160 underlying cases evaluated with each of three seeds. Each fresh presentation is scored separately.

| Training | Familiar | Fresh 1 | Fresh 2 | All three |
|---|---:|---:|---:|---:|
| Single, clean |457|303|256|225|
| Single, 10% corrupted |454|306|259|224|
| Multi, clean |435|270|251|223|
| Multi, 10% corrupted |439|276|251|224|

With corrupted supervision and clean test histories, the average accuracy on the two fresh presentations fell from 605/960 to 534/960. Varying supervision noise while keeping the presentation policy fixed moved this average by less than one point across the tested splits. An accurate audit is always provided. This tells us little about the cost of wrong final labels or uncorrected histories.

This test spreads formats across distinct training cases, keeping one presentation per case. It leaves open whether explicitly teaching two presentations of the **same** case would help. [Liu et al.](https://arxiv.org/pdf/2606.11643) expand individual items into different answer formats. Our experiment uses different input wording with one fixed output format. Direct replication remains open.
