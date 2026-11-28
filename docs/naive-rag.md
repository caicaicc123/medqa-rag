# Naive RAG v1.2.0

## 流程

```text
用户最后一条问题
-> BGE-small-zh-v1.5 编码
-> FAISS Top-5 检索
-> SQLite 读取回答原文和 answer_id
-> 将编号证据注入 Prompt
-> Qwen2.5-7B-Instruct 生成带 [n] 引用的回答
```

## API

`POST /api/chat/stream` 增加可选字段：

```json
{
  "use_rag": true,
  "messages": [
    {"role": "user", "content": "普通感冒需要使用抗生素吗？"}
  ]
}
```

流式事件：

```text
sources -> 检索证据和 metadata
start   -> 模型开始生成
delta   -> 回答文本片段
done    -> 完成信息、最终证据和模型实际使用的引用 ID
error   -> 请求或推理错误
```

## 前端

页面顶部提供 RAG 开关。启用后：

- 显示检索到的引用来源数量。
- 展开查看问题、answer_id、相似度和回答片段。
- 回答中的 `[n]` 与检索证据顺序对应。

## 自动指标

从 cMedQA2 官方 test 中筛选至少包含一个有效正样本回答的问题，使用
`seed=42` 确定性随机抽取并固定 500 条问题，再使用官方候选标签计算：

- Retrieval Recall@1/5/10。
- 模型引用 ID 的 Precision、Recall、F1。
- 回答非空率。
- 无有效引用的回答比例。
- 检索和生成耗时。

不计算：

- 自由文本 Accuracy：数据没有自由生成回答标签。
- Hallucination Rate：数据没有幻觉标签。
- Refusal Accuracy：数据没有应拒答标签。
