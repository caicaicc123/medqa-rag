# MediQwen 医疗对话系统

这是一个可离线部署的中文医疗问答与多轮对话系统。同一套 FastAPI 后端和网页前端支持：

- `local`：Qwen2.5-0.5B-Instruct，用于本机演示。
- `server`：Qwen2.5-7B-Instruct，针对 RTX 4090 24 GB 配置。
- 在网页右上角切换模型；同一时间只在内存中保留一个模型，切换时自动卸载旧模型。
- 对话通过 NDJSON 流式返回，模型按需加载，不依赖 Ollama 或任何在线推理 API。
- 服务器离线时直接从 `config/models.yaml` 指定的本地目录加载权重。
- 当前版本：`v1.5.0`，包含多通道 RAG、Qwen2.5-0.5B 医疗 LoRA 以及 v1.4/v1.5 完整对照评测。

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
│  ├─ train_lora.py           Qwen医疗问答LoRA训练
│  └─ run_rag_eval.py         统一RAG/无RAG评测入口
├─ v1.1_retrieval.sh          稠密检索基线
├─ v1.2_naive_rag.sh          Naive RAG实验
├─ v1.3_multi_channel_rag.sh  多通道RAG实验
├─ v1.4_lora_train.sh         纯LoRA训练
├─ v1.4_lora_eval.sh          LoRA无RAG评测
├─ v1.5_rag_lora.sh           多通道RAG+LoRA评测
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

浏览器打开 `http://127.0.0.1:8000`。

## cMedQA2 数据处理

原始数据位于 `data/cMedQA2/`，不进入 Git。处理流程：

```powershell
$env:PYTHONPATH = "D:\Medical_QA"
python .\scripts\download_embedding_model.py
python .\scripts\prepare_cmedqa.py
python .\scripts\build_index.py --device cuda --batch-size 128
python .\scripts\build_answer_eval_index.py --device cuda --batch-size 128
```

数据规模：

- 120,000 个问题。
- 226,266 个回答。
- 训练集 188,490 个唯一正样本 QA 对。
- 去重后 186,504 个有效 QA 文档和检索分块。
- 使用 cMedQA2 官方 dev/test 候选标签，在 226,266 条回答全语料上评估。


## RAG 索引与评测脚本

后续 RAG 版本共用这里的评测集、评测命令。

### 版本实验入口

可直接按阶段运行：

```bash
bash v1.1_retrieval.sh
bash v1.2_naive_rag.sh
bash v1.3_multi_channel_rag.sh
```

- `v1.1_retrieval.sh`：仅评测 Dense 检索。
- `v1.2_naive_rag.sh`：复用 v1.1 排名进行 7B Naive RAG。
- `v1.3_multi_channel_rag.sh`：生成多通道排名并进行 7B 多通道 RAG。

每个实验的输出统一放在：

```text
artifacts/experiments/<版本名>/
```

三个入口都默认使用 `--resume`，重复运行时从断点继续。模型路径、GPU 设备和输出长度可通过环境变量覆盖：

```bash
CASES=... \
BGE_MODEL_PATH=... \
QWEN_MODEL_PATH=... \
QWEN_MODEL_ID=... \
DEVICE=cuda \
MAX_NEW_TOKENS=192 \
bash v1.3_multi_channel_rag.sh
```

### 双通道索引

生产检索使用以下三个文件：

```text
artifacts/cmedqa2/cmedqa2.faiss
artifacts/cmedqa2/cmedqa2.sqlite
artifacts/cmedqa2/cmedqa2.lexical.sqlite
```

生产前端使用 186,504 个问答分块构建词法索引：

```powershell
python .\scripts\build_lexical_index.py `
  --source-db .\artifacts\cmedqa2\cmedqa2.sqlite `
  --source-table chunks `
  --id-column row_id `
  --text-columns question,answer `
  --output .\artifacts\cmedqa2\cmedqa2.lexical.sqlite
```

回答评测还需为 226,266 条回答构建独立的词法索引：

```powershell
python .\scripts\build_lexical_index.py `
  --source-db .\artifacts\cmedqa2\cmedqa2.eval_answers.sqlite `
  --source-table answers `
  --id-column row_id `
  --text-columns answer `
  --output .\artifacts\cmedqa2\cmedqa2.eval_answers.lexical.sqlite
```

### 评测集

完整评测使用 cMedQA2 test 4,000 条问题：

```powershell
python .\scripts\build_eval_cases.py --count 4000
```

默认输出：

```text
artifacts/evaluation/cmedqa2_test_4000.jsonl
```

### 检索评测

`scripts/run_rag_eval.py` 是公共底层评测入口，支持以下检索模式：

| 参数 | 含义 |
|---|---|
| `--retrieval-mode dense` | 仅 BGE + FAISS |
| `--retrieval-mode lexical` | 仅 FTS5/BM25 |
| `--retrieval-mode multi_channel` | Dense + Lexical + RRF |
| `--retrieval-only` | 只计算检索指标，不加载 Qwen |

多通道检索评测：

```powershell
python .\scripts\run_rag_eval.py `
  --cases .\artifacts\evaluation\cmedqa2_test_4000.jsonl `
  --retrieval-mode multi_channel `
  --retrieval-only `
  --bge-model-path D:\Medical_Models\bge-small-zh-v1.5 `
  --bge-device cuda `
  --dense-candidates 50 `
  --lexical-candidates 50 `
  --rrf-k 60 `
  --dense-weight 1.0 `
  --lexical-weight 1.0 `
  --version v1.3.0-full-multi-channel `
  --output .\artifacts\evaluation\v1.3.0_full_multi_channel_retrieval.jsonl `
  --metrics .\artifacts\evaluation\v1.3.0_full_multi_channel_retrieval_metrics.json
```

将 `--retrieval-mode` 改为 `dense` 或 `lexical` 即可完成消融；`lexical` 模式不需要 BGE 参数。

### 端到端 RAG 评测

服务器使用 7B 模型时，先完成检索排序，再通过 `--reuse-retrieval` 复用排序，避免重复编码：

```bash
cd /workspace/Medical_QA_medical
python scripts/run_rag_eval.py \
  --cases artifacts/evaluation/cmedqa2_test_4000.jsonl \
  --retrieval-mode multi_channel \
  --reuse-retrieval artifacts/evaluation/v1.3.0_full_multi_channel_retrieval.jsonl \
  --qwen-model-path models/Qwen2.5-7B-Instruct \
  --device cuda \
  --max-new-tokens 192 \
  --version v1.3.0-full-multi-channel-rag \
  --output artifacts/evaluation/v1.3.0_full_multi_channel_rag.jsonl \
  --metrics artifacts/evaluation/v1.3.0_full_multi_channel_rag_metrics.json
```

### 断点续跑

端到端评测每完成一条就写入 JSONL。中断后使用相同输出路径并添加 `--resume`：

```bash
python scripts/run_rag_eval.py \
  ... \
  --resume
```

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

当前不提供 v1.3 的回答级 Citation Precision/Recall/F1，服务器空闲后继续补充。

#### 回答级模型结果

两个模型使用相同的 4,000 条 test 问题、多通道 Top-5 证据、贪心解码和最多 192 个新 token。检索指标与生成模型无关，统一记录在上方检索指标表。

| 模型 | 状态 | Citation Precision | Citation Recall | Citation F1 | 回答非空率 | 无有效引用率 | 平均生成延迟 |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 已完成 | 4.208% | 2.942% | 3.159% | 99.75% | 61.125% | 4.0717 s |
| Qwen2.5-7B-Instruct BF16 | 待完整评测 | — | — | — | — | — | — |

0.5B 在 Windows、RTX 3050 Laptop 4 GB 环境完成评测。由于本机 PyTorch 版本为 2.1.0，低于 SDPA 所需的 2.1.1，评测器自动回退到 eager attention。

0.5B 虽然有 99.75% 的回答非空，但有 61.125% 的回答没有产生有效引用，说明本地小模型的主要瓶颈是指令遵循和引用能力。

7B 端到端结果在服务器 GPU 空闲后补齐。

#### 本版本运行方式

本版本需指定：

```text
--retrieval-mode multi_channel
--dense-candidates 50
--lexical-candidates 50
--rrf-k 60
--dense-weight 1.0
--lexical-weight 1.0
```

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

#### 本版本运行方式

完整训练：

```bash
PYTHON_BIN=python bash v1.4_lora_train.sh
```

训练中断后：

```bash
RESUME_FROM_CHECKPOINT=outputs/qwen2.5-0.5b-medical-lora/checkpoint-XXXX \
PYTHON_BIN=python \
bash v1.4_lora_train.sh
```

完整 4,000 条 LoRA 无 RAG 评测：

```bash
PYTHON_BIN=python bash v1.4_lora_eval.sh
```

输出目录：

```text
artifacts/experiments/v1.4_lora_no_rag/
artifacts/experiments/v1.4_base_no_rag/
```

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

#### 本版本运行方式

```bash
PYTHON_BIN=python bash v1.5_rag_lora.sh
```

输出目录：

```text
artifacts/experiments/v1.5_rag_lora/
```
