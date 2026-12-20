# 净多答对 43 次，却有 301 次从对变错

[English](README.md) · [回到首页](../README.zh-CN.md)

验收客服分类模型时，看到总分涨了，先查原来能处理的工单里，哪些现在分错了。

我们给同样的 640 条银行客服消息各配了五句分类指令。模型始终是 Qwen3-8B。只把 16 个候选类别倒过来，重新从 A 编到 P，按实际类别计分。3,200 次分类里，答对数从 2,315 升到 2,358。

|同一条消息、同一句指令|次数|
|---|---:|
|前后都对|2,014|
|从错变对|344|
|从对变错|301|
|前后都错|541|

这 301 次涉及 **111 条不同消息**。决定换不换模板时，可以用下面两条命令找到这批记录，再核对有没有重要业务被分错。从仓库根目录运行。

```sh
python paired_check.py results/order-example.json
python review_cases.py results/order-example.json > review.json
```

看 `review.json` 的 `only_correct.before`。比如 `001-v2` 和 `001-v4` 是同一条消息搭配两种指令。用自己的数据时务必先还原选项字母对应的类别。直接比字母会把重新编号当成改口。

## 总分接近时，哪台更稳

第一轮保持原文、选项和排列固定，只换英文分类指令。默认句下，4B 和 8B 同时对 393 条，同时错 143 条。4B 单独答对 53 条，8B 单独答对 51 条。

|模型|默认答对 /640|五次都对 /640|五次都错 /640|同一错项五次 /640|改过答案 /640|总答对 /3,200|
|---|---:|---:|---:|---:|---:|---:|
|Qwen3-4B|446|387|150|122|131|2,188|
|Qwen3-8B|444|417|132|103|120|2,315|

各列有重叠。8B 的 103 条固定错答中，12 条参考标签是“转账被拒”，五次都被分为“银行卡付款被拒”。这类记录值得连同原始标签一起复查。总正确率 8B 高 3.97 个百分点，按消息配对重抽的 95% 区间为 [1.41, 6.50]。五次都对的比例高 4.69 个百分点，区间为 [1.72, 7.66]。

**如果把总正确率配平呢？** 按[事前规则](PROTOCOL.zh-CN.md)，给两台模型的同一条题赋相同权重。4B 多答对的次数合计 184，8B 多答对的次数合计 311。仅将 8B 占优的题降到 184/311 权重。两边总正确率都变成 71.75%，有效样本量约 622。五次都对的比例分别为 65.17% 和 65.75%，固定错答分别为 17.52% 和 17.34%。两者很接近。这是用答案构造的假想分布，不能拿来决定线上选哪台。

## 只够复查五分之一，先看哪些题

模拟每台模型挑 128 条消息。按前三句指令的预测分歧，或默认句最高候选概率偏低给消息排序。再看选中的消息里有多少错答。并列时取等概率抽取的期望，所以有小数。默认句编号为 0，最后两句 3 和 4 的预测没有用于挑题。

|模型|指令|总错误次数|随机抽中|三问分歧优先查到|单问低置信优先查到|
|---|---|---:|---:|---:|---:|
|4B|0|194|38.8|61.6|72|
|8B|0|196|39.2|81.8|81|
|4B|3+4|422|84.4|143.3|163|
|8B|3+4|358|71.6|124.1|133|

如果能读候选分数，可以先把单问低置信作为便宜的对照。8B 默认句下三问多查到约 0.8 次错误。四行里两种方法的差值区间都跨过零。实际人工能纠正多少，尚未测量。

## 五次都错，再换选项排法呢

[第二轮](CROSS.zh-CN.md)用同一批题。组 0 原样重放，1 仅换字母，2 仅倒行序，3 倒序再编号。每行 3,200 次分类，与第一轮按实际类别比较。最后一列只看第一轮五次都选同一错项的消息，4B 有 122 条，8B 有 103 条。

|模型|组|类别变化|错转对|对转错|总答对|原固定错答转为五次都对|
|---|---|---:|---:|---:|---:|---:|
|4B|0|5|2|3|2,187|0|
|4B|1|480|134|207|2,115|2|
|4B|2|966|320|381|2,127|19|
|4B|3|936|359|324|2,223|26|
|8B|0|4|2|0|2,317|0|
|8B|1|512|172|214|2,273|3|
|8B|2|843|299|331|2,283|21|
|8B|3|818|344|301|2,358|27|

8B 原来五次都对的 417 条消息，倒序再编号后有 69 条不再全对。原来固定错答的 103 条里，三组新排列共 15 次尝试后，32 条仍一直选原错项，51 条至少对过一次，另 20 条换过错项但从未答对。4B 对应数字为 29、51 和 42。事后知道哪次答对，无法替用户事前选中那次答案。

原样重放也有少量变化。两轮按长度分批，批次组成可变，变化原因未定位。只换字母或只倒行序都会让字母倒排，无法单独确定模型对字母顺序、位置和具体选项的偏好。

## 复核与复跑

从仓库根目录开始。复核预测只需 Python 3.10 及以上版本的标准库。对照样例在 `../results/`。配对重抽以消息为单位，共 2,000 次，每次把两台模型对同一消息的五个结果一起抽取。区间不涵盖模型、指令选择或任务变化。

```sh
cd trust
python -B analyze.py replay/original.jsonl
python -B bootstrap.py replay/original.jsonl
python -B cross_audit.py replay/original.jsonl replay/crossed.jsonl
python -B examples_for_review.py replay/original.jsonl replay/crossed.jsonl examples-out
python -B -m unittest -q test_audit
```

重新推理时保持在 `trust/`，自备 [4B](https://huggingface.co/Qwen/Qwen3-4B) 和 [8B](https://huggingface.co/Qwen/Qwen3-8B) 权重并填入路径。采用新输出目录名。关闭思考模式，在助手开头附加 `Answer:` 和换行。只在 A 到 P 的单 token 候选上做 FP32 打分和 softmax，取最高分。分数只表示 16 个选项间的相对偏好，未做校准。

RTX PRO 6000 · Python 3.12.3 · torch 2.8.0+cu128 · transformers 4.57.6 · BF16 · SDPA · 每批 32 条。两份 tokenizer.json 的 SHA-256 均为 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`。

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

## 数据来源

Iñigo Casanueva, Tadas Temčinas, Daniela Gerz, Matthew Henderson and Ivan Vulić (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/). [PolyAI BANKING77](https://huggingface.co/datasets/PolyAI/banking77) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CSV source](https://github.com/PolyAI-LDN/task-specific-datasets/blob/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/test.csv).

从原测试集取 16 类，每类全部 40 条，加入指令和选项。详见 [design.py](design.py)。这是公开基准的子集，预训练重叠未知。实验没有覆盖全 77 类、客户自行改写、自由生成或线上业务效果。

仓库不分发原文或权重。复算文件按原始行号升序重编号，每题把标准类别映射成 A，其他预测按首次出现依次编号。交叉实验再按组转换字母。这个变换保留正误、答案是否相同和候选分数。无法拿重编号后的字母分析模型原始字母偏好。BANKING77 沿用 CC BY 4.0，项目[许可](../LICENSE)仅约束本项目原创部分。
