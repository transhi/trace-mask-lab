# 库存算错了一步，该删掉整条训练数据吗？

[English](EXPERIMENTS.md) · [回到首页](README.zh-CN.md)

这组实验帮我们做了两个决定。训练时，暂时不多花一轮人工去标记每个连带错账。验收时，给同一笔账多换两种写法。前一个决定来自五种训练方法的比较，后一个来自我们对同一批账的逐笔复查。

## D10 · 哪些数字参与训练

看第 `train-0037` 号流水。起初有 7 件，发出 6 件，实际剩 1 件，账上错记为 2。补货 5 件，沿着这本错账算出 7。独立盘点得出 6，接着发出 3 件。又有人要 9 件，库存不够，整笔拒绝。日志里四个训练目标是 **2、7、6、3**。第二个数的加法没错，库存却记错了。

我们合成了 480 笔这样的单品流水，正好 48 笔有上述连带错误。每笔四个单 token 目标。五组读到的上下文相同，遮住某个数字会去掉它在该位置的直接训练损失，文字仍留在上下文里。测试时已给准确盘点数，模型只预测最终余额。取整个词表里分数最高的 token，非数字一律算错。

|组别|每批 40 笔保留多少个监督目标|处理方式|
|---|---:|---|
|full|160|四个位置全部保留|
|drop|144|含错流水的四个位置全部取消监督|
|first|156|只遮住第一个错误|
|trace|152|把第一处和连带的第二处都遮住|
|matched|152|遮住第一处，再按批次和出库结果类别，独立抽取等量的第二处余额遮住|

Qwen3-8B 的 Q 和 V 投影加 LoRA，秩 8、alpha 16、dropout 0。每轮 12 批，训练 2 轮。AdamW 学习率 0.0001，梯度裁剪 1，权重衰减 0。种子为 91 和 173，同种子内对齐初始可训练权重和批次顺序。基线没有装适配器。

两套测试题各 160 道，每题都有正常和错账两种历史。以盘点数和最后两次出库请求组成的三元组划分，训练集和两套测试集互不重叠。每套题里，两次出库各自通过或拒绝共四种情况，数量均衡。改写测试集用了两种新写法。

|每列满分 160，按种子 91 / 173 列示|熟悉写法，错账|改写，错账|改写，正常|
|---|---:|---:|---:|
| base | 62 | 33 | 42 |
| full | 141 / 148 | 79 / 79 | 76 / 76 |
| drop | 140 / 148 | 77 / 75 | 75 / 76 |
| first | 142 / 143 | 79 / 78 | 78 / 79 |
| trace | 141 / 146 | 79 / 77 | 78 / 76 |
| matched | 143 / 146 | 79 / 78 | 77 / 77 |

主检验在改写的错账题上分别比较 trace 与 first、matched。预定条件是两种子均提升，对两个对照各平均提升至少 5 个百分点，两个配对区间下界都为正，正常历史上损失最多 2 个百分点。trace 对两组都平均低 0.31 个百分点，两个区间都包含零。区间先对两个种子求平均再对题抽样，无法估计重训波动。[完整结果](results/d10-summary.json)

## D11 · 同一笔账换种写法

D10 换了表达也换了题。看到结果后，我们重新加载基模和两份 trace 适配器，把留出的 320 道题全部用三种写法各问一遍。保留数字和事件顺序，改变措辞、长度和指令布局。

|历史|模型|stock|ledger|note|三种都对|
|---|---|---:|---:|---:|---:|
| 错账 | 基模 | 120 | 50 | 74 | 1 |
| 错账 | Trace 91 | 284 | 160 | 153 | 100 |
| 错账 | Trace 173 | 293 | 157 | 149 | 97 |
| 正常 | 基模 | 105 | 88 | 80 | 51 |
| 正常 | Trace 91 | 298 | 163 | 153 | 108 |
| 正常 | Trace 173 | 295 | 164 | 148 | 109 |

各列满分 320。“三种都对”是看完配对结果后加的观察指标。以种子 91 的错账题为例，有 137 道只有 stock 答对、ledger 答错，也有 13 道恰好相反。干净历史下两种改写照样掉分。我们无法据此定位是哪个词导致变化，也不把结果外推到别的业务。

**批次也可能影响复测。** 原批次重放 D10 的 1,920 个预测编号全部复现。将相同提示按格式重新分组后，15 个编号发生变化。换回原预测，错账三种全对数由 100 和 97 变成 99 和 97。原因还没查明。[配对明细](results/d11-comparison.json)

## 在自己的机器上复核

普通 CPU 上的检查只用 Python 标准库。

```sh
python -B dataset.py
python -B -m unittest -q test_lab test_paired_check
python -B paired_check.py results/format-example.json
```

GPU 实验使用一张 RTX PRO 6000，Python 3.12.3、torch 2.8.0+cu128、transformers 4.57.6、peft 0.18.0、accelerate 1.16.0 和 tokenizers 0.22.2。自备 [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)。本次 tokenizer.json 的 SHA-256 为 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`。软硬件变化可能影响重新训练的结果。

从仓库根目录在 POSIX shell 运行，使用新的输出目录。训练脚本评估 11 种配置，只存两份 trace 适配器。重放脚本换名导入原训练器，复用分词和推理实现。仓库不含原始业务记录或模型权重。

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

核对 `d10-rescore.json` 与本次运行 `trial/summary.json` 的 `score` 字段。D11 先看 `original_token_differences` 再比较写法。使用内部数据时请将生成目录留在本地。

## 相关工作

[Sclar 等](https://arxiv.org/abs/2310.11324)研究提示格式的影响，[Liu 等](https://arxiv.org/abs/2606.11643)研究多种回答形式的训练。我们在自己合成的任务中改变输入写法，输出固定为一个数字，属于独立实验。
