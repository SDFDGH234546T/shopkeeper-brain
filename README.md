# 掌柜智库（Shopkeeper-Brain）

> 面向企业产品手册与多模态文档的 **生产级 RAG 智能知识库系统**：基于 **LangGraph** 构建入库与三路并发混合检索闭环，落地 **Small-to-Big 父子索引**、**Rerank 滑窗分路断崖截断**、**三层拒答机制**、**结构化溯源**、**双异步 MCP Server（读写隔离）** 与 **Qwen3-8B BF16 LoRA OOD 蒸馏微调**，并通过 **Ragas（R0 → R12）** 完成全链路可复现评测。

<p align="left">
  <a href="https://github.com/SDFDGH234546T/shopkeeper-brain/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/SDFDGH234546T/shopkeeper-brain/actions/workflows/ci.yml/badge.svg" /></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.135%2B-009688?logo=fastapi&logoColor=white" />
  <img alt="LangGraph" src="https://img.shields.io/badge/LangGraph-StateGraph-1C3C3C" />
  <img alt="Milvus" src="https://img.shields.io/badge/Milvus-Hybrid_Search-00A1EA" />
  <img alt="MCP" src="https://img.shields.io/badge/MCP-Dual_Async_Servers-6366F1" />
  <img alt="License MIT" src="https://img.shields.io/badge/License-MIT-green.svg" />
</p>

---


## 效果演示

### 1. 智能问答演示（37s）

> 多轮上下文改写与主体确认 → 三路并发检索（Milvus + HyDE + WebSearch MCP）→ 滑窗精排与父块回捞 → SSE 流式输出、手册图片渲染与确定性 `sources` 溯源。

https://github.com/user-attachments/assets/2ab17ef5-b8cf-4165-bfcb-7fabc3060249

### 2. 知识库导入演示（30s）

> PDF / Markdown 上传 → MinerU v4 版面解析 → VL 图说生成与 MinIO 托管 → Small-to-Big 父子切块 → BGE-M3 双向量写入 Milvus / MongoDB，实时轮询节点进度。

https://github.com/user-attachments/assets/4637c21c-4070-4c06-9dda-ad55306403c5

---

## 核心量化成果

### 1. R0 → R7 检索与生成全链路迭代（HAK 180 安全手册基准）

| 指标 | R0 Baseline | R3 滑窗+Web4 | R5 分路+对齐 | R6 `core_question` | **R7 Small-to-Big** | 累计变化 |
|---|---:|---:|---:|---:|---:|---:|
| **Faithfulness（忠实度）** | 0.9025 | 0.8383 | 0.9926 | 0.9270† | **1.0000** | **+0.0975** |
| **Answer Relevancy（回答相关性）** | 0.5891 | 0.6135 | 0.8187 | **0.8314** | 0.7887 | **+0.1996** |
| **Context Precision（上下文精确率）** | 0.2286 | 0.6000 | 0.7977 | 0.8722 | **0.9222** | **+0.6936** |
| **Context Recall（上下文召回率）** | 0.4667 | 0.4667 | **0.9333** | **0.9333** | **0.9333** | **+0.4666** |
| **Answer Correctness（答案正确率）** | 0.3986 | 0.3631 | 0.5008 | 0.5691 | **0.7374** | **+0.3388** |
| **Rerank 单题耗时** | ~33s | **~0.4–0.5s** | ~0.5s | ~0.5s | **~0.4s** | **提速 ~80×** |

> †R6 起默认生成与裁判 LLM 切换为智谱 `glm-4-flash-250414`；完整逐轮诊断见 [docs/RAG_OPTIMIZATION_SUMMARY.md](docs/RAG_OPTIMIZATION_SUMMARY.md)。

<p align="center">
  <img src="docs/assets/eval_progress.svg" alt="Ragas Metric Evolution R0 to R7" width="100%" />
</p>

### 2. R11 / R12 跨品类 25 题 OOD 终极消融（纯本地确定性 `WEB_SEARCH_ENABLED=false`）

覆盖 3 份**零训练泄露**的产品手册（HAK 180 烫金机 5Q / RS-12 万用表 10Q / 79 页 DJI Mavic 4 Pro 10Q）：

| 模型 | 角色 | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
|---|---|---:|---:|---:|---:|---:|
| `glm-4-flash-250414` | 云端日常免费基线 | 0.9501 | **0.7977** | **1.0000** | 0.9867 | 0.8630 |
| `glm-5.3-flash` (320B MoE) | 云端强模型（原 Prompt） | 0.9600 | 0.7791 | **1.0000** | 0.9867 | 0.7898 |
| `Qwen/Qwen3-8B` (未微调) | 开源 8B 基座零样本 | **0.9960** | 0.7517 | **1.0000** | 0.9867 | 0.8382 |
| **`Qwen/Qwen3-8B-LoRA`** | **纯 BF16 LoRA (Step 120)** | **0.9763** | **0.7640** (+0.0124) | **1.0000** | **0.9867** | **0.8631** (全场最高) |

> 在 79 页长文档 DJI Mavic 4 Pro 上，`Qwen3-8B-LoRA` 将 `Answer Correctness` 推高至 **0.9490**（`Faithfulness=1.0000`），以 8B 私有化模型追平并略超云端基线。完整数据与训练细节见 [docs/EVAL_OPTIMIZATION_LOG.md](docs/EVAL_OPTIMIZATION_LOG.md)。

<p align="center">
  <img src="docs/assets/ablation_comparison.svg" alt="25Q OOD Ablation Comparison" width="100%" />
</p>

---

## 系统架构

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Shopkeeper-Brain System Architecture" width="100%" />
</p>

---

## 核心工程亮点

1. **Small-to-Big 父子索引（检索与生成解耦）**
   - 导入阶段保护整表不被切碎，扣除图片 URL 计算纯文本长度，生成完整语义**父块**存入 MongoDB（`kb_parent_chunks`）与细粒度条款**子块**存入 Milvus（携带 `parent_chunk_id`）。
   - 精排后按 `parent_chunk_id` 去重归并并取 **Max-Pooling** 得分，再按配额回捞父块完整原文喂给 LLM，避免单粒度切片“太大稀释召回、太小截断上下文”的两难。

2. **Rerank 原文滑窗 + 分路独立断崖（消除“网页团灭本地库”）**
   - 通过全链路阶段级日志（记录**保留集 + 淘汰集**）定位到“LLM 改写压缩长网页导致 Cross-Encoder 虚高 `0.99+` 分、单题耗时 33s”的根因。
   - 改为复刻分词器的 **token 滑窗批量打分 + max-pooling**，单题耗时降至 **~0.4s**；并对 `milvus` 与 `web` 执行**分路独立断崖截断 + 本地优先配额**，从结构上杜绝异构文档混池误杀。

3. **Query 去主体（`core_question`）与检索/展示解耦**
   - 入口改写同轮输出剥离产品型号后的 `core_question`（并辅以确定性二次剥离兜底），消除手册正文“本设备”代词与问句型号名的失配，同时避免给 Doc 侧硬加前缀引发同库无关切片集体抬分。
   - 入库向量化前剥离长 MinIO URL 与 OCR 乱码（仅保留图注），落库原文不动，兼顾检索提纯与前端图片渲染。

4. **三层拒答与确定性溯源**
   - 结合**主体匹配阈值拦截**、**精排置信度熔断拒答**（`RERANK_REFUSAL_THRESHOLD`）与**生成侧证据不足拒答**，降低幻觉输出。
   - 在输出节点通过 `extract_sources()` 从最终 `reranked_docs` 确定性提取结构化 `sources`（来源类型、文档/章节标题、Rerank 分数、网页 URL），同步透传至 REST、SSE、历史记录与 MCP 工具响应，零 LLM 开销、零幻觉引用。

5. **双异步 MCP Server（读写隔离 + 零重复占显存）**
   - 拆分为只读查询入口 `:8002`（`ask_knowledge_base` / `get_chat_history` / `clear_chat_history` / `check_query_service_health`）与管理员导入入口 `:8003`（`submit_document_import` / `get_import_task_status`），支持 `streamable-http` / `sse` / `stdio` 与可选 API Key 鉴权。
   - 通过 `httpx` 异步代理后端 FastAPI 服务，避免重复加载 BGE-M3 / Reranker 占满 8GB 消费级显存。

6. **Qwen3-8B 纯 BF16 LoRA 蒸馏微调与 OOD 评测闭环**
   - 独立采集 10 份跨品类公开中文说明书（与 3 份测试文档 100% 物理隔离），构建 967 条（871 train / 96 val）含同文档 Hard Negative 与 10% 拒答样本的高纯度蒸馏数据集（[scripts/build_sft_dataset.py](scripts/build_sft_dataset.py)）。
   - 提供 Colab A100 一键训练 notebook（[scripts/colab_train_lora.ipynb](scripts/colab_train_lora.ipynb)）与 vLLM + Cloudflare Tunnel 部署 notebook（[scripts/colab_serve_vllm.ipynb](scripts/colab_serve_vllm.ipynb)），支持通过 `LLM_ANSWER_MODEL` / `LLM_ANSWER_BASE_URL` 零代码热切换。

---

## 典型 Bad Case 穿透排查精选

> 不靠盲目换大模型，而是通过**阶段级切片日志（保留集 + 淘汰集）**把隐藏瓶颈逐个打穿：

| 现象（端到端表面） | 阶段日志揪出的真实根因 | 针对性方案 | 量化结果 |
|---|---|---|---|
| **R2**：Query 侧优化后，总指标反跌（`Precision 0.38 → 0.22`） | 阶段 2a 本地目标块其实**已全排 #1**；但在阶段 4b，10 篇超长网页被 LLM 改写压缩后获 `0.993–0.9999` 虚高分，**本地切片存活数全是 0 条**，且串行压缩单题耗时 **~33s** | 移除 LLM 改写，改为 **512-token 原文滑窗 + max-pooling**，`WEB_SEARCH_COUNT` 从 `10` 收紧至 `4` | Rerank 耗时 **33s → 0.4s（~80×）**，`Precision` 跃升至 `0.6000` |
| **R4**：Q4/Q5 的本地正确块在 RRF 稳居 #1/#2，却在精排仅得 **`0.0680` / `0.0409`** | 手册正文全用 **“本设备”** 指代、不出现型号 `HAK180`，Cross-Encoder 严重偏向字面含型号的网页，并在混合池断崖把本地一刀切死 | 拆分 `milvus` / `web` **独立断崖截断 + 本地优先配额**；R6 进一步在入口同轮产出 **`core_question`（去主体）** 消除代词失配 | Q4 **`0.0680 → 0.9976`**，Q5 **`0.0409 → 0.9982`**，`Recall` 达 `0.9333` |
| **R7**：上线父子索引后，Q4 `Recall` 依然锁死在 `0.6667` | 下钻原文发现温湿度条款早已 100% 召回，真正元凶是 `qa.csv` 的 `ground_truth` 混入了一条无关跨章节**脏标注** | 修正评测集脏标注，同时保留 Small-to-Big 架构优势 | `Faithfulness` **5/5 满分 `1.0000`**，`Correctness` 暴涨 **+0.1683** |

---

## MCP 接入与返回示例

项目对外暴露**读写隔离**的双异步 MCP Server（通过 `httpx` 异步代理后端 FastAPI，不重复占 GPU 显存）：

### 客户端配置（Cursor / Claude Desktop / 任意 MCP Host）

```json
{
  "mcpServers": {
    "shopkeeper-kb-query": {
      "url": "http://127.0.0.1:8002/mcp",
      "headers": {
        "Authorization": "Bearer <YOUR_MCP_QUERY_API_KEY>"
      }
    },
    "shopkeeper-kb-import": {
      "url": "http://127.0.0.1:8003/mcp",
      "headers": {
        "Authorization": "Bearer <YOUR_MCP_IMPORT_API_KEY>"
      }
    }
  }
}
```

### `ask_knowledge_base` 返回结构示例

```json
{
  "ok": true,
  "session_id": "demo_session_001",
  "answer": "设备使用环境温度需保持在 10°C~35°C，相对湿度 20%~80%（无冷凝）。",
  "done_list": ["确认问题产品", "切片搜索", "切片搜索(假设性文档)", "倒排融合", "重排序", "生成答案"],
  "image_urls": [],
  "sources": [
    {
      "index": 1,
      "type": "local",
      "file_title": "hak180产品安全手册",
      "title": "设备",
      "item_name": "兄弟HAK 180烫金机",
      "score": 0.9976,
      "url": ""
    }
  ],
  "message": "demo_session_001已经完成问题解析"
}
```

---

## 服务矩阵与快速开始

### 前置依赖
- **Python >= 3.12** 与 [`uv`](https://docs.astral.sh/uv/)（当前 `uv.lock` 面向 Windows x64 + CUDA 12.8）
- 外部基础设施：**Milvus**（向量库）、**MongoDB**（会话历史与父块存储）、**MinIO**（图片对象存储）
- 模型权重：`BAAI/bge-m3` 与 `BAAI/bge-reranker-large`（本地部署，8GB 显存开启 `FP16=1` 常驻约 2.2–2.5 GB）
- 云端 API：兼容 OpenAI 协议的 LLM/VL 接口（如阿里云百炼、智谱）、MinerU v4 Token（PDF 解析）

### 1. 拉起基础设施、安装依赖与配置环境变量

```powershell
# 可选：使用 Docker Compose 一键启动 Milvus + etcd + MinIO + MongoDB
docker compose up -d

# 同步 Python 依赖
uv sync

# 复制环境变量模板并填入真实密钥与服务地址
Copy-Item .env.example .env
```

### 2. 启动四项服务

Windows 下可直接运行一键启停脚本 [start.ps1](start.ps1)：

```powershell
# 启动全部 4 个服务并打开前端页面
.\start.ps1 -OpenBrowser

# 一键停止全部服务
.\start.ps1 -Stop
```

| 服务 | 模块 | 默认端口 | 主要入口 / 工具 |
|---|---|---:|---|
| 知识库导入服务 | `api.file_import_service` | `:8000` | `/import.html`、`POST /upload`、`GET /status/{task_id}` |
| 智能问答查询服务 | `api.query_service` | `:8001` | `/chat.html`、`POST /query`、`GET /stream/{session_id}`、`GET/DELETE /history/{session_id}`、`GET /health` |
| 只读查询 MCP | `api.mcp_query_server` | `:8002` | `/mcp`（`ask_knowledge_base`、`get_chat_history`、`clear_chat_history`、`check_query_service_health`） |
| 管理员导入 MCP | `api.mcp_import_server` | `:8003` | `/mcp`（`submit_document_import`、`get_import_task_status`） |

> **单进程提示**：任务进度字典（`utils/task_utils.py`）与 SSE 队列（`utils/sse_utils.py`）目前驻留单进程内存，导入与查询服务请以单 worker 运行。

### 3. 运行离线单测与 Ragas 评估

```powershell
# 离线纯函数单元测试（无需 GPU、数据库或 API Key）
.\.venv\Scripts\python.exe -m pytest -v

# 全量 Ragas 评估（输出自动带时间戳，避免覆盖）
.\.venv\Scripts\python.exe eval/eval.py --input eval/qa_rs12.csv

# 抽样快速验证
.\.venv\Scripts\python.exe eval/eval.py --input eval/qa.csv --limit 2
```

---

## 目录结构

```text
shopkeeper-brain/
├── api/                          # FastAPI 服务与双异步 MCP Server (:8000–:8003)
│   ├── file_import_service.py
│   ├── query_service.py
│   ├── mcp_query_server.py
│   └── mcp_import_server.py
├── common/                       # 环境变量配置、阶段切片日志与 Prompt 模板
│   ├── config/
│   ├── logging/logger.py
│   └── prompt/
├── processor/                    # LangGraph 核心状态机
│   ├── import_processor/         # 文档解析 → 图说 → 父子切块 → 向量化入库
│   └── query_processor/          # 主体确认 → 三路并发召回 → RRF → 滑窗精排 → 生成溯源
├── utils/                        # 客户端封装、本地模型线程安全单例、Langfuse 可观测
│   ├── clients/                  # Milvus / MinIO / MongoDB（历史 & 父块）
│   ├── lm/                       # BGE-M3 / BGE-Reranker / LLM 路由封装
│   └── observability/langfuse_utils.py
├── page/                         # 轻量前端页面（import.html / chat.html）
├── eval/                         # Ragas 评估脚本与 3 份干净黄金 QA 数据集（25 题）
├── scripts/                      # SFT 数据构建脚本 + Colab LoRA 训练 / vLLM 推理 Notebook
├── docs/                         # 优化复盘、完整实验台账与可视化图表
│   ├── RAG_OPTIMIZATION_SUMMARY.md
│   ├── EVAL_OPTIMIZATION_LOG.md
│   └── assets/
├── tests/                        # 离线纯函数单元测试（CI 自动执行）
├── .github/workflows/ci.yml      # GitHub Actions CI（语法检查 + ruff + pytest）
├── docker-compose.yml            # Milvus + etcd + MinIO + MongoDB 一键编排
├── .env.example                  # 脱敏环境变量模板
├── start.ps1                     # Windows 一键启停脚本
└── pyproject.toml
```

---

## 文档导航

- [RAG 检索评估与优化复盘总结（R0 → R7 方法论）](docs/RAG_OPTIMIZATION_SUMMARY.md)
- [RAG 评估与微调实验完整台账（R0 → R12 逐轮明细）](docs/EVAL_OPTIMIZATION_LOG.md)
- [SFT 数据构建脚本说明](scripts/build_sft_dataset.py)

---

## 已知边界与后续方向

- **跨平台依赖锁**：`pyproject.toml` 当前锁定 `win32 / AMD64` CUDA 12.8 环境；Linux/macOS 部署需放宽 `required-environments` 并按需切换 `torch` 源。
- **状态外部化**：当前任务进度与 SSE 队列为单进程内存态，多副本水平扩展前需迁移至 Redis。
- **数据层扩展**：预留了知识图谱实体集合接口（`ENTITY_NAME_COLLECTION`），后续可扩展 GraphRAG 与多租户鉴权隔离。

---

## License

本项目采用 [MIT License](LICENSE) 开源。
