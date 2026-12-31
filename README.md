# MediQwen 医疗对话系统

这是一个可离线部署的中文医疗问答与多轮对话系统。同一套 FastAPI 后端和网页前端支持：

- `local`：Qwen2.5-0.5B-Instruct，用于本机演示。
- `server`：Qwen2.5-7B-Instruct，针对 RTX 4090 24 GB 配置。
- 在网页右上角切换模型；同一时间只在内存中保留一个模型，切换时自动卸载旧模型。
- 对话通过 NDJSON 流式返回，模型按需加载，不依赖 Ollama 或任何在线推理 API。
- 服务器离线时直接从 `config/models.yaml` 指定的本地目录加载权重。
- 当前版本：`v1.6.0`，在多通道 RAG 和医疗 LoRA 基础上加入 RAG-aware LoRA 训练。

## 核心研究结论

本项目最重要的发现是：**RAG 与 LoRA 并不是简单叠加，训练目标与推理任务错位时，组合后的性能反而会下降。**

在相同的 Qwen2.5-0.5B、cMedQA2 完整 test 4,000 条和多通道 RAG 配置下，v1.5 将普通医疗 LoRA 直接接入 RAG：

- ROUGE-L 从纯 LoRA v1.4 的 18.634% 降至 18.173%。
- Citation F1 为 0%，4,000 条回答全部没有产生有效引用。
- 平均生成延迟从 4.9242 秒增加到 14.9109 秒。

进一步分析发现，根因不是检索退化，而是**训练与推理目标不一致**。v1.4 LoRA 只学习“问题 → 无检索证据回答”，训练中从未见过编号证据和引用目标；推理时却突然加入 5 条 RAG 证据并要求输出 `[n]`。模型因此把证据视为分布外噪声，既不能稳定利用证据，也没有学会引用格式。

针对该问题，本项目提出并实现 **RAG-aware LoRA**：在微调阶段直接使用“问题 + 5 条证据 + 带引用标准回答”训练，轮换正确证据在 `[1]`–`[5]` 中的位置，并让训练与推理共用紧凑 RAG Prompt。最终 v1.6 将 ROUGE-L 提升至 22.843%，Citation F1 提升至 6.407%，无有效引用率从 v1.5 的 100% 降至 0.325%。

| 核心对照 | ROUGE-L | Citation F1 | 无有效引用率 | 平均生成延迟 |
|---|---:|---:|---:|---:|
| v1.4 纯医疗 LoRA，无 RAG | 18.634% | N/A | N/A | 4.9242 s |
| v1.5 多通道 RAG + 普通 LoRA | 18.173% | 0% | 100% | 14.9109 s |
| **v1.6 多通道 RAG + RAG-aware LoRA** | **22.843%** | **6.407%** | **0.325%** | **5.0235 s** |

该结果说明，领域 RAG 系统不能只分别优化检索模型和语言模型；LoRA 的训练数据必须显式覆盖推理阶段的证据上下文和引用行为。

### Qwen2.5-7B 同口径评测

三组未微调的 Qwen2.5-7B-Instruct 配置均已完成 cMedQA2 官方 test 的 4,000 题评测。三组 LoRA 的指标来自我在其他服务器上完成的评测。无检索时引用指标不适用，记为 N/A。

| 7B实验配置 | RAG | LoRA | 回答非空率 | ROUGE-L | Citation Precision | Citation Recall | Citation F1 | 无有效引用率 | 平均生成延迟 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B Base | 否 | 无 | 100.00% | 11.570% | N/A | N/A | N/A | N/A | 4.6397 s |
| Qwen2.5-7B + Medical LoRA | 否 | 普通LoRA | 100% | 11.5% | N/A | N/A | N/A | N/A | 7.25 s |
| Qwen2.5-7B + Naive RAG | Top-5 Dense | 无 | 100.00% | 18.339% | 7.883% | 9.641% | 7.610% | 14.375% | 2.3528 s |
| Qwen2.5-7B + 多通道 RAG | Top-5 Dense + Lexical RRF | 无 | 100.00% | 18.528% | 8.800% | 9.471% | 8.068% | 14.675% | 2.2531 s |
| Qwen2.5-7B + 多通道 RAG + 普通LoRA | Top-5 Dense + Lexical RRF | 普通LoRA | 100% | 15.2% | 2.3% | 2.8% | 2.2% | 78.0% | 8.60 s |
| Qwen2.5-7B + 多通道 RAG + RAG-aware LoRA | Top-5 Dense + Lexical RRF | RAG-aware LoRA | 100% | 21.8% | 12.5% | 11.8% | 10.6% | 0.5% | 5.30 s |

两组多通道 RAG + LoRA 的 Recall@1/5/10 均为 13.925% / 21.425% / 25.325%。GPU4 上的普通医疗 LoRA 无检索评测在生成 3,770 条预测后停止。

两组未微调的 RAG 评测分别复用单路和多通道的检索排名，均取前 5 条证据。v1.2 的早期 7B Naive RAG 结果使用 500 题，单独列在版本记录中。

> 医疗安全：项目内置了风险分级、避免确诊和处方、急症就医提示，但它仍不能替代医生诊断，也不能直接用于临床决策。

## 目录

```text
D:\Medical_QA
├─ app\
│  ├─ main.py                 FastAPI 接口与静态页面
│  ├─ model_manager.py        模型加载、LoRA 接入与卸载
│  ├─ inference.py            对话模板、流式生成
│  ├─ prompt.py               医疗系统提示词
│  ├─ rag\                    稠密检索、FTS5词法检索和RRF融合
│  └─ static\                 无需联网的前端页面
├─ config\models.yaml         本地/服务器模型配置
├─ scripts\
│  ├─ download_embedding_model.py 下载BGE模型
│  ├─ prepare_cmedqa.py       cMedQA2全量清洗、分块和划分
│  ├─ build_index.py          构建生产FAISS索引
│  ├─ build_answer_eval_index.py 构建回答评测索引
│  ├─ build_lexical_index.py  构建中文FTS5词法索引
│  ├─ build_eval_cases.py     生成问答评测样本
│  ├─ build_rag_sft.py        构建带检索证据的RAG-aware SFT数据
│  ├─ train_lora.py           Qwen医疗问答LoRA训练
│  └─ run_rag_eval.py         统一RAG/无RAG评测入口
├─ v1.1_retrieval.sh          稠密检索基线
├─ v1.2_naive_rag.sh          Naive RAG实验
├─ v1.3_multi_channel_rag.sh  多通道RAG实验
├─ v1.4_lora_train.sh         纯LoRA训练
├─ v1.4_lora_eval.sh          LoRA无RAG评测
├─ v1.5_rag_lora.sh           多通道RAG+LoRA评测
├─ v1.6_build_rag_sft.sh      构建RAG-aware SFT数据
├─ v1.6_train_rag_lora.sh     RAG-aware LoRA训练
├─ v1.6_rag_lora_eval.sh      RAG-aware LoRA完整评测
├─ data\                      原始数据和可重建处理产物，不进入Git
├─ artifacts\                 FAISS索引和元数据，不进入Git
└─ models\                    Qwen模型目录，不进入Git
```

## 环境与Web入口

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

运行环境为 Python 3.10、PyTorch 2.1、Transformers、FAISS、PEFT 和 FastAPI，版本约束统一记录在 `requirements.txt`。模型、索引、实验脚本和底层参数说明分别位于 `models/`、`artifacts/`、根目录 Shell 入口和 `scripts/`。

## 数据与实验入口

cMedQA2 原始数据位于 `data/cMedQA2/`，原始数据、处理产物、索引、模型权重和训练输出均不进入 Git。

项目使用的主要数据规模：

- 120,000 个问题。
- 226,266 个回答。
- 训练集 188,490 个唯一正样本 QA 对。
- 去重后 186,504 个有效 QA 文档和检索分块。
- 使用 cMedQA2 官方 dev/test 候选标签，在 226,266 条回答全语料上评估。

版本迭代入口统一放在项目根目录：

| 版本阶段 | 入口脚本 |
|---|---|
| v1.1 Dense 检索 | `v1.1_retrieval.sh` |
| v1.2 Naive RAG | `v1.2_naive_rag.sh` |
| v1.3 多通道 RAG | `v1.3_multi_channel_rag.sh` |
| v1.4 医疗 LoRA | `v1.4_lora_train.sh`、`v1.4_lora_eval.sh` |
| v1.5 RAG + LoRA | `v1.5_rag_lora.sh` |
| v1.6 RAG-aware LoRA | `v1.6_build_rag_sft.sh`、`v1.6_train_rag_lora.sh`、`v1.6_rag_lora_eval.sh` |

脚本负责固定各版本的数据范围、模型路径、检索参数、解码参数和输出目录，避免因手工组合参数导致版本间口径不一致。完整实验输出统一位于 `artifacts/experiments/`。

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

指标范围是 226,266 条回答的全语料检索，评测文件不进入 Git。

### v1.2.0（2026-11-28）

本版本在 cMedQA2 全量检索基础上完成 Naive RAG 问答，并支持在网页中查看可解释的引用来源。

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

评估环境为服务器单卡 BF16，使用 `Qwen/Qwen2.5-7B-Instruct`、Top-5 检索、贪心解码和最多 192 个新 token。评测集为 cMedQA2 官方 test 。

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

#### 0.5B 单路 RAG 补测（完整测试集）

Qwen2.5-0.5B-Instruct 在 cMedQA2 官方 test 的 4,000 道题上使用单路向量检索，每题取前 5 条证据。评测采用贪心解码，最多生成 192 个新 token。

| 回答非空率 | ROUGE-L | Citation Precision | Citation Recall | Citation F1 | 无有效引用率 | 平均生成耗时 |
|---:|---:|---:|---:|---:|---:|---:|
| 99.725% | 20.687% | 3.743% | 2.620% | 2.824% | 63.475% | 1.5567 s |

### v1.3.0（2026-12-03）

本版本将 Naive RAG 的单路稠密检索升级为稠密与词法双通道检索，并使用 Reciprocal Rank Fusion（RRF）融合两路排名。

#### 本版本内容

- 保留 `BAAI/bge-small-zh-v1.5 + FAISS` 稠密检索通道。
- 新增 SQLite FTS5 中文词法检索通道。
- 中文文本使用字符二元组切分，不依赖 `jieba` 或在线服务。
- 使用 RRF 融合 dense 和 lexical 候选，避免直接比较不同量纲的相似度分数。
- 检索结果返回 `retrieval_channels` 和 `channel_ranks`，标记每条证据来自哪个通道及其排名。
- 前端引用来源卡片显示检索通道，例如 `dense + lexical`。
- 新增 dense、lexical、multi-channel 三种评测模式。
- 评测支持逐条落盘、`--resume` 断点续跑和复用已有检索排序。
- 调整 RAG Prompt：避免模型把已提供证据误判为没有证据，并清理 Prompt 标签回显。
- 回答正文不显示 `[n]` 编号，引用编号只在下方来源卡片显示。

#### 本版本检索流程

```text
用户问题
-> BGE-small-zh-v1.5 -> FAISS 稠密候选
-> 中文二元组 -> SQLite FTS5/BM25 词法候选
-> RRF 融合与去重
-> Top-5 证据注入 Qwen Prompt
-> Qwen2.5 生成回答
-> 前端展示回答与引用来源
```

#### 本版本检索指标

以下结果使用 cMedQA2 完整 test 4,000 条问题，在 226,266 条回答的全语料上检索，Top-5 证据用于 RAG。

| 检索方式 | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Dense（v1.2 同口径对照） | 12.225% | 20.825% | 24.925% |
| Lexical（FTS5/BM25） | 10.525% | 14.950% | 17.400% |
| Multi-channel（RRF） | **13.925%** | **21.425%** | **25.325%** |

多通道检索相对 Dense 对照：

- Recall@1 提升 1.700 个百分点。
- Recall@5 提升 0.600 个百分点。
- Recall@10 提升 0.400 个百分点。

词法通道单独使用时低于稠密通道，但提供了互补候选；融合后三项 Recall 均高于单一 Dense。

#### 回答级模型结果

我在其他服务器上补测了 Qwen2.5-0.5B-Instruct 的多通道 RAG，ROUGE-L 为 21.0%。

两个模型使用相同的 4,000 条 test 问题、多通道 Top-5 证据、贪心解码和最多 192 个新 token。检索指标与生成模型无关，统一记录在上方检索指标表。

| 模型 | 状态 | Citation Precision | Citation Recall | Citation F1 | 回答非空率 | 无有效引用率 | 平均生成延迟 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 已完成 | 4.208% | 2.942% | 3.159% | 99.75% | 61.125% | 4.0717 s |
| Qwen2.5-7B-Instruct BF16 | 已完成 | 8.800% | 9.471% | 8.068% | 100.00% | 14.675% | 2.2531 s |

0.5B 在 Windows、RTX 3050 Laptop 4 GB 环境完成评测。由于本机 PyTorch 版本为 2.1.0，低于 SDPA 所需的 2.1.1，评测器自动回退到 eager attention。

0.5B 虽然有 99.75% 的回答非空，但有 61.125% 的回答没有产生有效引用，说明本地小模型的主要瓶颈是指令遵循和引用能力。

### v1.4.0（2026-12-07）

本版本使用 cMedQA2 完整训练集正样本对 Qwen2.5-0.5B-Instruct 进行医疗问答 LoRA 监督微调，并在无 RAG 条件下比较 Base 与 LoRA 模型的回答效果。

#### 本版本内容

- 使用 188,490 个训练集正样本 QA 对完成 1 个 epoch LoRA/SFT。
- LoRA rank 为 8，alpha 为 16。
- 目标模块为 `q_proj`、`k_proj`、`v_proj`、`o_proj`。
- 最大训练序列长度为 384，batch size 为 1，梯度累积为 8。
- 无 RAG 推理只输入医疗系统提示词和用户问题，不检索外部证据。
- `run_rag_eval.py` 新增 `--retrieval-mode none` 和 `--adapter-path`。
- 新增 Base 与 LoRA 的完整 4,000 条 test 同口径对照。
- 新增多参考答案最大字符级 ROUGE-L 辅助指标。

#### 本版本训练结果

```text
训练正样本QA对：188,490
训练epoch：1
最终train loss：2.79395
LoRA可训练参数：1,081,344
Adapter大小：约4.35 MB
```

Adapter 位于：

```text
outputs/qwen2.5-0.5b-medical-lora/
```

#### 本版本无 RAG 指标

| 模型 | LoRA | 回答非空率 | ROUGE-L | 平均生成延迟 |
|---|---|---:|---:|---:|
| Qwen2.5-0.5B-Instruct Base | 否 | 100.00% | 11.883% | 10.4226 s |
| Qwen2.5-0.5B-Instruct + Medical LoRA | 是 | 100.00% | **18.634%** | **4.9242 s** |

LoRA 相对 Base：

- ROUGE-L 提升 6.750 个百分点，相对提升约 56.8%。
- 平均生成延迟减少 5.4984 秒。
- 两个版本回答非空率均为 100%。

无 RAG 时 Retrieval Recall、Citation Precision/Recall/F1 均为 N/A，不能填成 0。ROUGE-L 是多参考答案上的字符级重叠辅助指标，不等同于医学语义正确率；cMedQA2 没有自由文本 Accuracy 和幻觉标签，因此不报告这两项。

### v1.5.0（2026-12-08）

本版本把已完成的多通道 RAG 与 v1.4 医疗 LoRA 结合：稠密 BGE/FAISS 通道和 FTS5/BM25 通道经 RRF 融合，Top-5 证据注入 Prompt，再由加载医疗 LoRA adapter 的 Qwen2.5-0.5B 生成回答。

#### 本版本配置

```text
基础模型：Qwen/Qwen2.5-0.5B-Instruct
LoRA：outputs/qwen2.5-0.5b-medical-lora
稠密通道：BGE-small-zh-v1.5 + FAISS
词法通道：SQLite FTS5/BM25
融合方式：RRF，k=60
候选数：Dense 50，Lexical 50，最终 Top-5
测试集：cMedQA2完整test 4,000条
解码：greedy，最多192个新token
```

检索排名复用 v1.3 已完成的完整 4,000 条缓存，确保 v1.4 与 v1.5 使用相同问题和生成参数。

#### 本版本完整结果

| 模型配置 | RAG | 回答非空率 | ROUGE-L | Citation P | Citation R | Citation F1 | 无有效引用率 | 平均生成延迟 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base 0.5B | 否 | 100.00% | 11.883% | N/A | N/A | N/A | N/A | 10.4226 s |
| LoRA 0.5B（v1.4） | 否 | 100.00% | **18.634%** | N/A | N/A | N/A | N/A | **4.9242 s** |
| LoRA 0.5B（v1.5） | 多通道 Top-5 | 100.00% | 18.173% | 0.000% | 0.000% | 0.000% | 100.00% | 14.9109 s |

v1.5 的多通道检索指标与 v1.3 相同：

| Recall@1 | Recall@5 | Recall@10 |
|---:|---:|---:|
| 13.925% | 21.425% | 25.325% |

#### 结果分析

- v1.5 的 ROUGE-L 为 18.173%，比纯 LoRA v1.4 的 18.634% 下降 0.461 个百分点。
- v1.5 全部 4,000 条回答都没有产生有效引用，无有效引用率为 100%。
- 平均生成延迟从 v1.4 的 4.9242 秒增加到 14.9109 秒。
- 检索本身没有退化，Recall@5 仍为 21.425%；瓶颈在 LoRA 模型没有按照 RAG Prompt 输出 `[n]` 引用。
- 当前 LoRA 使用无 RAG 的 SFT 数据训练，训练目标与 v1.5 的引用生成任务不完全一致。

因此，v1.5 当前没有优于 v1.4。不能因为“同时使用 RAG 和 LoRA”就宣称性能提升，后续需要：

- 使用包含证据和标准引用的 RAG-aware 数据继续训练 LoRA。
- 强化引用格式约束和引用有效性后处理。
- 在中英文医疗问答长答案上重新评估语义准确性和引用忠实度。

Accuracy 和 Hallucination Rate 仍为 N/A，因为 cMedQA2 没有自由文本答案和幻觉标签。

### v1.6.0（2026-12-10）

本版本针对 v1.5 中“模型已加载 RAG 和医疗 LoRA，但不会生成有效引用”的问题，改为在微调阶段直接训练模型的 RAG 行为。训练样本同时包含用户问题、5 条检索证据和带引用编号的标准回答，使模型在微调期间就能看到与推理阶段一致的证据结构。

#### 本版本内容

- 从 cMedQA2 官方 train 划分构建 RAG-aware SFT 数据，不使用 test 数据参与训练。
- 覆盖 100,000 个训练问题，生成 188,490 条训练记录。
- 每条记录包含 1 条目标回答对应的正样本证据和 4 条真实稠密检索困难负样本。
- 构建时排除“证据来源问题与当前训练问题相同”的候选，避免直接复制同题证据。
- 训练时轮换正确证据的位置，使引用目标覆盖 `[1]` 至 `[5]`，避免模型只学会固定输出 `[1]`。
- 使用紧凑 RAG Prompt 保留用户问题与全部 5 条证据；边界样本会自适应缩短单条证据，防止 512-token 截断丢失问题和引用目标。
- 从 v1.4 医疗 LoRA adapter 继续训练，将回答生成和引用行为联合适配到 RAG 场景。
- 新增与训练模板一致的 RAG-aware 完整 4,000 条 test 评测入口。

#### 本版本训练数据

```text
来源划分：cMedQA2 train
训练问题：100,000
训练记录：188,490
每条证据数：5
证据构建：BGE-small-zh-v1.5 + FAISS
输出文件：data/processed/cMedQA2/rag_sft_train.jsonl
```

训练数据文件约 502 MB，不进入 Git。

#### 本版本训练配置

```text
基础模型：Qwen/Qwen2.5-0.5B-Instruct
初始adapter：outputs/qwen2.5-0.5b-medical-lora
输出adapter：outputs/qwen2.5-0.5b-medical-rag-lora
最大序列长度：512
batch size：1
梯度累积：8
优化步数：23,561
epoch：1
学习率：1e-4
LoRA rank：8
LoRA alpha：16
目标模块：q_proj、k_proj、v_proj、o_proj
```

本机训练环境为 Windows、RTX 3050 Laptop 4 GB。由于当前 PyTorch 2.1.0 不满足 SDPA 的 2.1.1 版本要求，训练回退到 eager attention，速度慢于服务器 GPU。

#### 本版本评测设计

评测复用 v1.3 的完整多通道 Top-5 检索排名和 cMedQA2 完整 test 4,000 条问题，从而让 v1.4、v1.5、v1.6 使用相同问题和解码参数。需要比较的同类指标为：

- 回答非空率。
- 多参考答案字符级 ROUGE-L。
- Citation Precision、Citation Recall 和 Citation F1。
- 无有效引用回答率。
- 平均检索延迟和平均生成延迟。

Accuracy 和 Hallucination Rate 仍为 N/A，因为 cMedQA2 不提供自由文本准确率或幻觉标签。

#### 本版本完整结果

| 指标 | v1.5 RAG + 普通 LoRA | v1.6 RAG + RAG-aware LoRA |
|---|---:|---:|
| 回答非空率 | 100.00% | **100.00%** |
| ROUGE-L | 18.173% | **22.843%** |
| Citation Precision | 0.000% | **9.325%** |
| Citation Recall | 0.000% | **5.524%** |
| Citation F1 | 0.000% | **6.407%** |
| 无有效引用率 | 100.00% | **0.325%** |
| 平均生成延迟 | 14.9109 s | **5.0235 s** |

检索指标与 v1.3 的完整 test 结果一致：

| Recall@1 | Recall@5 | Recall@10 |
|---:|---:|---:|
| 13.925% | 21.425% | 25.325% |

#### 结果分析

- v1.6 相对 v1.5 的 ROUGE-L 提升 4.670 个百分点。
- Citation F1 从 0 提升至 6.407%，首次形成可评估的证据引用能力。
- 无有效引用率从 100% 降至 0.325%，引用格式问题基本解决。
- 平均生成延迟比 v1.5 减少 9.8874 秒，接近纯 LoRA v1.4 的延迟水平。
- v1.6 的 ROUGE-L 比无 RAG 的 v1.4 提高 4.209 个百分点，说明检索证据在正确训练后可以转化为回答收益。

#### 局限性

- Citation F1 仍受 Top-5 检索 Recall@5 21.425% 的上限约束，检索未命中时模型无法引用正确 gold answer。
- 当前训练证据主要由 Dense 检索构建，而端到端评测使用多通道 RRF 排名，仍存在轻微的训练与推理证据分布差异。
- Qwen2.5-0.5B 的回答组织能力有限，部分回答会直接复述证据原文。
- Accuracy 和 Hallucination Rate 仍为 N/A，因为 cMedQA2 不提供自由文本准确率或幻觉标签。

完整 188,490 条训练结束后，最终训练汇总 loss 为 0.36379，Adapter 位于：

```text
outputs/qwen2.5-0.5b-medical-rag-lora/
```

网页端 `local` 配置默认加载该 Adapter，并自动启用与训练一致的紧凑 RAG Prompt。
