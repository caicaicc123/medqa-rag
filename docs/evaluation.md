# 版本评估口径

## v1.0 直接问答

- 模型：本地 `Qwen/Qwen2.5-0.5B-Instruct`
- 固定测试集：从 cMedQA2 official test 中按 seed=42 抽取 500 个问题。
- 参考答案：该问题所有 `label=1` 候选回答。
- 生成参数：greedy decode，最多 96 个新 token。
- Accuracy：使用同一本地 Qwen 模型作为 Judge；主要结论正确且没有关键医学错误
  记为 1，否则为 0。
- Hallucination：主指标按事实声明计算 `unsupported_claims / total_claims`；
  同时报告至少包含一个无依据声明的回答级幻觉率。
- Citation：v1.0 不返回引用，Precision、Recall 和 F1 均定义为 0。
- 生成结果中有 15 条只输出重复标点，按无效回答处理，Accuracy 记为 0。
- 初次 Judge 共有 139 条输出无法解析。通过简化二分类 Prompt 后仍有 51 条
  无法可靠判断，采用保守口径将 Accuracy 记为 0。

该结果用于建立本机低资源配置下的初始基线。同一个 0.5B 模型同时担任生成器和
Judge，存在自评偏差，因此不能替代服务器 7B 正式评估。

## v1.1 检索

- Embedding：`BAAI/bge-small-zh-v1.5`，512 维归一化向量。
- 索引：FAISS `IndexFlatIP`，226,266 条回答全语料。
- 测试集：cMedQA2 official test 全部 4,000 个问题。
- Citation：Top-5 检索到的 `answer_id` 与所有正样本答案 ID 比较。
- Precision：Top-5 中正样本 answer ID 所占比例。
- Recall：被检索到的正样本 answer ID 占全部正样本 ID 的比例。
- F1：Precision 和 Recall 的调和平均。
- 逐查询先计算 P/R/F1，再取宏平均。

v1.1 不生成答案，因此 Accuracy、Hallucination 和 Refusal Accuracy 为 N/A。

## 复现

```powershell
$env:PYTHONPATH = "D:\Medical_QA"

D:\Anconda\envs\medical_qa\python.exe .\scripts\build_eval_cases.py
D:\Anconda\envs\medical_qa\python.exe .\scripts\evaluate_v1_baseline.py
D:\Anconda\envs\medical_qa\python.exe .\scripts\evaluate_retrieval_citations.py
D:\Anconda\envs\medical_qa\python.exe .\scripts\build_metrics_comparison.py
```

汇总文件：

```text
reports/metrics/v1.0.0_local0.5b.json
reports/metrics/v1.1.0.json
reports/metrics/version_comparison_v1.md
reports/metrics/version_comparison_v1.json
```

正式评估命令必须指定服务器模型配置：

```powershell
D:\Anconda\envs\medical_qa\python.exe .\scripts\evaluate_v1_baseline.py `
  --profile server `
  --batch-size 4 `
  --max-new-tokens 96 `
  --judge-max-new-tokens 40
```

正式结果写入 `reports/metrics/v1.0.0.json`。该文件尚未生成，没有用 0.5B
结果冒充。

