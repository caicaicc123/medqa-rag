# MediQwen 医疗对话系统

这是一个可离线部署的 Qwen 医疗对话初始版本。同一套 FastAPI 后端和网页前端支持：

- `local：Qwen2.5-0.5B-Instruct，适合本机演示。
- `server`：	，针对 RTX 4090 24 GB 配置。
- 在网页右上角切换模型；同一时间只在内存中保留一个模型，切换时自动卸载旧模型。
- 对话通过 NDJSON 流式返回，模型按需加载，不依赖 Ollama 或任何在线推理 API。
- 服务器离线时直接从 `config/models.yaml` 指定的本地目录加载权重。

> 医疗安全：项目内置了风险分级、避免确诊和处方、急症就医提示，但它仍不能替代医生诊断，也不能直接用于临床决策。

## 目录

```text
D:\Medical_QA
├─ app\
│  ├─ main.py                 FastAPI 接口与静态页面
│  ├─ model_manager.py        模型加载、LoRA 接入与卸载
│  ├─ inference.py            对话模板、流式生成
│  ├─ prompt.py               医疗系统提示词
│  └─ static\                 无需联网的前端页面
├─ config\models.yaml         本地/服务器模型配置
├─ scripts\
│  ├─ download_model.py       下载基座模型
│  ├─ run.ps1                 本地启动
│  └─ run_server.ps1          服务器对外监听
├─ data\                      项目数据目录
└─ models\                    模型目录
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
