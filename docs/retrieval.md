# 医疗问答检索

## 流程

```text
cMedQA2 zip
-> 完整问题/回答解析
-> 训练集正样本提取与去重
-> 文档构建
-> 中文分块
-> BGE Embedding
-> FAISS IndexFlatIP
-> Top-K 检索
```

## 模型

- Embedding：`BAAI/bge-small-zh-v1.5`
- 维度：512
- 相似度：归一化向量内积，等价于 cosine similarity
- 查询前缀：`为这个句子生成表示以用于检索相关文章：`

## 脚本

```powershell
# 1. 下载 Embedding 模型
D:\Anconda\envs\medical_qa\python.exe .\scripts\download_embedding_model.py

# 2. 处理全部 cMedQA2 数据
$env:PYTHONPATH = "D:\Medical_QA"
D:\Anconda\envs\medical_qa\python.exe .\scripts\prepare_cmedqa.py

# 3. 构建全量索引与无泄漏评测索引
D:\Anconda\envs\medical_qa\python.exe .\scripts\build_index.py --device cuda --batch-size 128

# 4. 构建全量回答评测语料索引
D:\Anconda\envs\medical_qa\python.exe .\scripts\build_answer_eval_index.py --device cuda --batch-size 128

# 5. 校验索引和切分完整性
D:\Anconda\envs\medical_qa\python.exe .\scripts\validate_v1_1.py

# 6. 在 cMedQA2 官方 test 划分上评估
D:\Anconda\envs\medical_qa\python.exe .\scripts\evaluate_retrieval.py --split test --device cpu
```

## 产物

```text
data/processed/cMedQA2/
├── questions.jsonl
├── answers.jsonl
├── train_positive_pairs.jsonl
├── documents.jsonl
├── chunks.jsonl
├── dev_candidate_labels.jsonl
└── test_candidate_labels.jsonl

artifacts/cmedqa2/
├── cmedqa2.faiss
├── cmedqa2.embeddings.npy
├── cmedqa2.sqlite
├── cmedqa2.eval_answers.faiss
├── cmedqa2.eval_answers.sqlite
├── cmedqa2.eval_answers.embeddings.npy
└── embedding_progress.json
```

生产索引包含 186,504 个训练问答分块。评测索引包含全部 226,266 条回答，
使用 cMedQA2 dev/test 正样本标签计算全语料 Recall@K 和 MRR。

## 检索 API

```text
POST /api/retrieve
```

请求：

```json
{
  "query": "普通感冒需要使用抗生素吗？",
  "top_k": 5
}
```

返回文档 ID、chunk ID、相似度、问题、回答片段和来源。

