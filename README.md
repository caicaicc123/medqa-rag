# MediQwen 医疗对话系统

这是一个可离线部署的中文医疗问答与多轮对话系统。同一套 FastAPI 后端和网页前端支持：

- `local`：Qwen2.5-0.5B-Instruct，适合本机演示。
- `server`：Qwen2.5-7B-Instruct，针对 RTX 4090 24 GB 配置。
- 在网页右上角切换模型；同一时间只在内存中保留一个模型，切换时自动卸载旧模型。
- 对话通过 NDJSON 流式返回，模型按需加载，不依赖 Ollama 或任何在线推理 API。
- 服务器离线时直接从 `config/models.yaml` 指定的本地目录加载权重。
- 当前版本：`v1.2.0`，包含 cMedQA2 全量检索、Naive RAG 引用问答和版本评估工具。

> 医疗安全：项目内置了风险分级、避免确诊和处方、急症就医提示，但它仍不能替代医生诊断，也不能直接用于临床决策。

## 目录

```text
D:\Medical_QA
├─ app\
│  ├─ main.py                 FastAPI 接口与静态页面
│  ├─ model_manager.py        模型加载、LoRA 接入与卸载
│  ├─ inference.py            对话模板、流式生成
│  ├─ prompt.py               医疗系统提示词
│  ├─ rag\                    医疗文档处理、Embedding 和 FAISS 检索
│  └─ static\                 无需联网的前端页面
├─ config\models.yaml         本地/服务器模型配置
├─ scripts\
│  ├─ prepare_cmedqa.py       cMedQA2全量清洗、分块和划分
│  ├─ build_index.py          全量Embedding和FAISS索引
│  ├─ build_answer_eval_index.py 全量回答语料评测索引
│  ├─ evaluate_retrieval.py   Recall@K和MRR评估
│  ├─ validate_v1_1.py        索引和切分完整性校验
│  └─ download_embedding_model.py
├─ data\                      原始数据和可重建处理产物，不进入Git
├─ artifacts\                 FAISS索引和元数据，不进入Git
└─ models\                    Qwen模型目录，不进入Git
```

## 环境与启动

```powershell
conda activate medical_qa
cd D:\Medical_QA
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

浏览器打开 `http://127.0.0.1:8000`。首次对话会按需加载所选 Qwen 模型。

## cMedQA2 数据处理

原始数据位于 `data/cMedQA2/`，不进入 Git。完整处理流程：

```powershell
$env:PYTHONPATH = "D:\Medical_QA"
python .\scripts\download_embedding_model.py
python .\scripts\prepare_cmedqa.py
python .\scripts\build_index.py --device cuda --batch-size 128
python .\scripts\build_answer_eval_index.py --device cuda --batch-size 128
python .\scripts\validate_v1_1.py
python .\scripts\evaluate_retrieval.py --split test --device cpu
```

数据规模：

- 120,000 个问题。
- 226,266 个回答。
- 训练集 188,490 个唯一正样本 QA 对。
- 去重后 186,504 个有效 QA 文档和检索分块。
- 使用 cMedQA2 官方 dev/test 候选标签，在 226,266 条回答全语料上评估。

数据处理和许可证说明见 `docs/cmedqa2-data-card.md`。

## 版本记录

### v1.0.0（2026-11-23）

本版本为 MediQwen 医疗对话系统第一版，提供本机与服务器双模型配置的完整对话基础能力。

#### 本版本内容

- 使用 FastAPI 提供模型信息、模型切换和流式对话接口。
- 支持 `Qwen2.5-0.5B-Instruct` 本机配置和 `Qwen2.5-7B-Instruct` 服务器配置。
- 支持在网页中切换模型；同一时间只加载一个模型，切换时释放旧模型。
- 支持按需加载本地模型，并通过 `local_files_only` 配置进行离线推理。
- 支持基于对话历史的流式多轮问答，前端向服务端提交完整消息历史。
- 支持将对话记录和生成参数保存在浏览器 `localStorage` 中。
- 支持新建、切换和删除会话，并展示最近对话列表。
- 支持显示模型可用状态、已加载模型和运行环境信息。
- 提供医疗领域系统提示词，包含风险分级、急症就医提醒、避免确诊和非处方化表达等安全原则。
- 提供响应式 Web 对话界面，包含消息流、流式生成状态、停止生成、模型选择、对话设置和安全提示。
- 支持通过环境变量配置本机模型目录、输出目录和模型服务参数。
- 提供 Qwen 模型本机与服务器配置，不依赖在线推理 API。

#### 本版本接口

```text
GET  /api/health
GET  /api/models
POST /api/models/switch
POST /api/chat/stream
```

#### 本版本技术组成

```text
Web 前端：HTML + CSS + JavaScript
API 服务：FastAPI + Pydantic
模型推理：Transformers
模型加载：Accelerate
配置管理：YAML + python-dotenv
可选 LoRA：PEFT
基础模型：Qwen2.5-Instruct
```

### v1.1.0（2026-11-27）

本版本完成 cMedQA2 全量数据准备和医疗问答检索基础设施。

#### 本版本内容

- 解析 cMedQA2 全部问题、回答和训练/验证/测试候选数据。
- 提取全部 188,490 个训练集唯一正样本问答对。
- 完成文本规范化、无效样本过滤和完全重复 QA 去重。
- 生成 186,504 个有效 QA 文档和 186,504 个检索分块。
- 按 500 字符、80 字符 overlap 进行中文分块。
- 使用 `BAAI/bge-small-zh-v1.5` 生成 512 维归一化向量。
- 使用 `FAISS IndexFlatIP` 构建全量生产索引。
- 构建 226,266 条回答的评测语料索引。
- 生成 SQLite chunk metadata，保存文档、问题、回答和来源。
- 新增 `POST /api/retrieve` 医疗问答检索接口。
- 新增 Recall@1/5/10、MRR@10 和检索延迟评估脚本。
- 新增数据卡、检索说明和数据管线测试。

#### 本版本数据规模

```text
问题：120,000
回答：226,266
训练候选：5,000,000
训练唯一正样本QA对：188,490
去重后有效QA文档：186,504
检索分块：186,504
回答评测语料：226,266
dev评估问题：4,000
test评估问题：4,000
```

#### 本版本检索基线

| 数据集 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| dev | 12.75% | 20.70% | 24.78% | 16.22% |
| test | 12.40% | 20.88% | 25.10% | 16.00% |

指标范围是 226,266 条回答的全语料检索，评估详情保存在不入库的
`artifacts/cmedqa2/`，汇总指标位于 `reports/`。

### v1.2.0（2026-11-28）

本版本在 cMedQA2 全量检索基础上完成 Naive RAG 问答闭环，并支持在网页中查看可解释的引用来源。

#### 本版本内容

- 使用 `BAAI/bge-small-zh-v1.5` 编码用户问题，通过 FAISS 检索 Top-5 医疗回答。
- 从 SQLite 元数据读取回答原文、问题和 `answer_id`，作为可追溯证据。
- 将编号证据注入 Qwen Prompt，要求模型以 `[1]`、`[2]` 格式标注关键结论来源。
- `POST /api/chat/stream` 新增 `use_rag` 开关，并返回 `sources`、`citations` 和 `used_citation_ids`。
- 前端新增 RAG 开关和可展开的引用来源卡片，展示问题、回答、`answer_id` 与相似度。
- 新增固定 500 条 cMedQA2 test 问题的 Naive RAG 端到端评估脚本。

#### 本版本技术流程

```text
用户问题
-> BGE-small-zh-v1.5 查询编码
-> FAISS Top-5 检索
-> SQLite 读取证据与 answer_id
-> 编号证据注入 Prompt
-> Qwen2.5-7B-Instruct 生成带引用回答
-> 网页展示回答与引用来源
```

#### 本版本实测指标

评估环境为服务器单卡 BF16，使用 `Qwen/Qwen2.5-7B-Instruct`、Top-5 检索、贪心解码和最多 192 个新 token。评测集从 cMedQA2 官方 test 中筛选至少包含一个有效正样本回答的问题，再以 `seed=42` 确定性随机抽取 500 条；固定名单保存在 `reports/metrics/eval_set_v1.json`。

| 指标 | 结果 |
|---|---:|
| Retrieval Recall@1 | 12.60% |
| Retrieval Recall@5 | 21.60% |
| Retrieval Recall@10 | 25.60% |
| Citation Precision | 7.07% |
| Citation Recall | 12.04% |
| Citation F1 | 7.77% |
| 回答非空率 | 100.00% |
| 无有效引用回答率 | 4.20% |
| 平均检索延迟 | 0.0545 s |
| 平均生成延迟 | 3.5127 s |

Citation Precision、Recall 和 F1 是将模型回答中的 `[n]` 映射为检索证据的 `answer_id` 后，与 cMedQA2 官方候选回答标签计算的问题级宏平均。完整结果保存在 `reports/metrics/v1.2.0_naive_rag.json`。

自由文本 Accuracy 未计算，因为 cMedQA2 没有自由生成回答标签；Hallucination Rate 未计算，因为数据没有幻觉标签。两者均不以不完全对应的指标替代。
