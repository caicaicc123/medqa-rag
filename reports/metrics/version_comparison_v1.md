# v1.0 vs v1.1 指标对比

v1.1 只有检索能力，没有生成回答。Accuracy、Hallucination 和 Refusal 在 v1.1 中标记为 N/A；Citation P/R/F1 使用 Top-5 检索 answer ID 计算。

| 版本 | 配置 | Accuracy | Citation P | Citation R | Citation F1 | Hallucination | Refusal Acc. | Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1.0.0 (local preliminary) | qwen_direct_no_rag | 79.40% | 0.00% | 0.00% | 0.00% | 0.00% | N/A | 0.6675 s |
| v1.1.0 | bge_small_faiss_retrieval_only | N/A | 4.88% | 14.11% | 6.70% | N/A | N/A | 0.0305 s |

## 口径说明

- v1.0 使用本地 Qwen2.5-0.5B-Instruct，在固定 500 条 cMedQA2 test 问题上直接回答。
- v1.0 使用同一个本地 Qwen 模型作为 Judge；15 条生成结果只包含无效标点，51 条 Judge 判断无法可靠解析，均按保守口径记为错误；该结果属于本地小模型初测，需在服务器 7B 上复测。
- 正式的 v1.0 成绩为空，等待服务器 Qwen2.5-7B-Instruct 在相同 500 条问题上重新生成和 Judge。
- v1.1 使用 BGE-small-zh-v1.5 + FAISS，在 226,266 条回答全语料上评估 4,000 条官方 test 问题。
- 两组指标不是完全相同任务：v1.0 衡量直接回答质量，v1.1 衡量证据检索质量。最终 RAG 对比要使用相同 500 条问题并同时生成答案和引用。
