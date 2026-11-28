# cMedQA2 v1.0 Base 评测

## 任务

使用 cMedQA2 官方 test 候选回答和 `label` 标签，评测 Qwen2.5-7B-Instruct
无 RAG 条件下的候选回答选择能力。

```text
医学问题
+ 100 个官方候选回答
-> Qwen2.5-7B-Instruct
-> 输出所有正确候选编号
-> 与官方 label=1 编号比较
```

该任务不生成自由文本答案，不使用 LLM-as-Judge，也不构造新的质量标签。

## 指标

### Exact Match Accuracy

模型选择的候选编号集合与全部 `label=1` 编号完全一致时记为正确：

```text
Accuracy = exact_match_samples / total_samples
```

该指标较严格，多选或少选均为错误。

### Micro Precision / Recall / F1

```text
TP = 选中且 label=1 的候选数

Precision = TP / 全部选中候选数
Recall = TP / 全部 label=1 候选数
F1 = 2PR / (P + R)
```

## 不计算的指标

```text
Citation F1
Hallucination Rate
```

cMedQA2 没有引用支持和幻觉标签，因此报告保持为空。

## 正式运行

```bash
export PYTHONPATH="$PWD"
python scripts/evaluate_cmedqa_selection.py \
  --profile server \
  --candidate-max-chars 160 \
  --max-input-tokens 24000 \
  --max-new-tokens 32
```

正式输出：

```text
reports/metrics/v1.0.0_cmedqa_selection.json
artifacts/evaluation/v1.0.0_cmedqa_selection_server.jsonl
```

