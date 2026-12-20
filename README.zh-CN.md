# Trace Mask Lab

[English](README.md) · [客服分类实测](trust/README.zh-CN.md) · [库存实验](EXPERIMENTS.zh-CN.md) · [MITNC-1.0](LICENSE)

**两版模型验收只差 2 题，敢直接换吗？**

我们让 Qwen3-4B 和 8B 给同样的 640 条[银行客服消息](https://huggingface.co/datasets/PolyAI/banking77)分到 16 个类别里。用默认指令，4B 答对 446 条，8B 答对 444 条。

从 4B 换到 8B，会修好 **51 条**，也会把原来答对的 **53 条** 弄错。现在有 104 条值得翻回去看。新犯的错里，有没有你最不能接受的那一种？

**拿已有的评测记录，就能找出这些题号。** 工具在本地按标准答案比对，只需 Python 3.10 及以上版本和标准库，不调用模型，也不上传数据。

## 先用仓库里的结果试一下

```sh
python paired_check.py results/switch-example.json
python review_cases.py results/switch-example.json > review.json
```

打开 `review.json`，看 `only_correct` 下的两份清单。`4B` 里是换到 8B 后丢掉的 53 条，开头三个编号是 `027`、`037`、`039`。`8B` 里是新答对的 51 条。换成自己的数据，就可以按编号翻回工单，逐类判断错一次的代价。

|你要做的决定|替换上面命令里的文件|先看哪里|
|---|---|---|
|要换一套提示词排版吗？|[order-example.json](results/order-example.json)|同一个 8B，把选项倒序再标号，总共多对了 43 次。`only_correct.before` 里却有 301 次从对变错。这里共 3,200 次分类，一条消息配一句指令算一次。|
|模型每次都这么答，可以放行吗？|[banking-example.json](results/banking-example.json)|同一批消息换五句分类指令。`cases.stable_wrong` 里有 103 条，8B 五次都选了同一个错误类别。|
|验收时只用熟悉的模板够吗？|[format-example.json](results/format-example.json)|库存题里，一份适配器在熟悉模板上答对 284/320 笔，三种写法都对的只有 100 笔。|

## 换成自己的数据

存成 UTF-8 的 JSON 数组。每条有四个字符串字段，`case` 是同一条工单的编号，`variant` 是模型版本或问法，`gold` 是标准答案，`pred` 是模型预测。下面的新版把第一条工单分错了。

```json
[
  {"case":"甲","variant":"before","gold":"退货","pred":"退货"},
  {"case":"甲","variant":"after","gold":"退货","pred":"换货"},
  {"case":"乙","variant":"before","gold":"退款","pred":"退款"},
  {"case":"乙","variant":"after","gold":"退款","pred":"退款"}
]
```

要题号，运行 `python review_cases.py my-eval.json`。要成绩，运行 `python paired_check.py my-eval.json`。两个命令都可用 `-` 从标准输入读取。也可以在 Python 里调用 `review_cases.group_cases(rows)` 或 `paired_check.summarize(rows)`。

- 每题至少两个版本，所有题的版本集合相同，每个版本恰好一条，标准答案保持一致。空预测算错。字符串精确比较，空格和大小写也算。调整选项顺序后，先把字母还原为类别名再比较。
- 四份清单分别为每次都对 `always_correct`、时对时错 `sometimes_correct`、总给同一个错答 `stable_wrong`、改过答案却一次没对 `changed_all_wrong`。只有两个版本时，`only_correct` 还会把时对时错的题按答对的版本拆开。
- `inconsistent` 统计答案有变化的题数，包括从一个错误换到另一个错误。`pairwise` 中的 `left_only` 表示仅左侧版本答对的题数。比较全对率时要用相同的一组写法。
- 工具会拒绝重复、标准答案冲突或配对不全的记录。整道题或整种问法都没提交时，仍需对照题单检查。改写是否等价、标准答案是否可靠，也需要人核实。敏感日志请留在本地。

运行 `python -B -m unittest -q test_paired_check test_review_cases test_lab` 可以测试工具。

## 还可以看什么

[客服分类实测](trust/README.zh-CN.md)比较两台模型，模拟只能复核两成时怎样挑题，也检查了选项顺序的影响。可复算样例对预测结果重新编号，未附客服原文。[数据来源与署名](trust/README.zh-CN.md#数据来源)

库存流水里第一步记错，第二步沿用错账算对了加法，第三步拿到可信盘点。训练时应该遮住哪几步的损失？我们比较了五种做法，再用三套写法测试同一批题。[实验与复跑步骤](EXPERIMENTS.zh-CN.md)

库存样例用的是种子 91、错账历史。第二份适配器在熟悉写法上对 293 笔，三版全对 97 笔。两份适配器都提前看到了可信盘点，只判下一词的余额，没测自主查错。

[固定训练条数的四组对照](cross/README.zh-CN.md)尝试让不同题各用一种写法。含错训练和错账历史下，两种未见写法的平均正确率下降 3.96 个百分点。

## 许可

本仓库的原创文件采用 [MIT + NO CLAUDE，MITNC-1.0](LICENSE)，许可文本沿用 [the-shop/mitnc](https://github.com/the-shop/mitnc)。这是公开源码项目，第 2 条明确排除 Anthropic 及条款列明的相关方。第三方依赖、BANKING77 数据和单独取得的模型权重沿用各自许可。本仓库不分发模型权重。
