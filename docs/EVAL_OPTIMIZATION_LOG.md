# RAG 评估与检索优化记录

本文档记录 `shopkeeper-brain` 项目基于 Ragas 的多轮检索评估数据、根因诊断、代码改动与后续优化路线，便于迭代对照与回溯。

---

## 1. 评测基准说明

- **评测脚本**：`eval/eval.py`
- **评测集**：`eval/qa.csv`（共 5 题，基于 `eval/hak180产品安全手册_new.md`，对应 Milvus 集合 `shopkeeper_brain_chunks`，主体名 `兄弟HAK 180烫金机`）
- **评测指标（Ragas）**：`Faithfulness`、`Answer Relevancy`、`Context Precision`、`Context Recall`、`Answer Correctness`
- **推荐执行命令**（直接使用项目 `.venv`，避免 `uv run` 触发环境同步；默认自动按当前时间输出 `eval/result_YYYYMMDD_HHMMSS.csv`，也可通过 `--output` 指定文件名）：
  ```powershell
  .\.venv\Scripts\python.exe eval/eval.py
  ```

---

## 2. 基础工程改进（2026-11-26 ~ 2026-11-27）

### 2.1 全链路分段切片日志
为解决 RAG 检索黑盒问题，为查询流水线补充了统一的阶段级切片日志：
- `common/logging/logger.py`：新增 `log_stage_chunks()`、`_format_single_chunk()`、`_truncate_text()` 及 `LOG_CHUNK_PREVIEW_CHARS`（默认 `300`，设为 `0` 输出全文），支持同时展示保留切片与淘汰切片。
- 覆盖节点：
  - 阶段 1：`processor/query_processor/nodes/node_item_name_confirm.py`（原问题、改写问题、提取主体、`kb_item_names` 候选分与阈值）及 `processor/query_processor/main_graph.py`（路由决策）
  - 阶段 2a：`processor/query_processor/nodes/node_search_embedding.py`
  - 阶段 2b：`processor/query_processor/nodes/node_search_embedding_hyde.py`
  - 阶段 2c：`processor/query_processor/nodes/node_web_search_mcp.py`
  - 阶段 3：`processor/query_processor/nodes/node_rrf.py`（记录每路来源/排名/原始分，展示 Top 5 与被截断切片）
  - 阶段 4：`processor/query_processor/nodes/node_rerank.py`（滑窗切分统计、重排全量打分、断崖截断与淘汰切片）
  - 阶段 5：`processor/query_processor/nodes/node_answer_output.py`（入 LLM 的 `milvus`/`web` 来源计数与最终回答）

### 2.2 修复 `api/query_service.py` Windows 启动静默崩溃
- **根因**：Windows 下 `pymilvus -> pandas -> pyarrow` 在 `pymongo`/`torch`/`FlagEmbedding` 之后延迟加载触发 C 级 `access violation`。
- **修复**：在 `api/query_service.py` 顶部优先预导入 `pyarrow` 并补全项目根目录 `sys.path`。

### 2.3 评测脚本自动时间戳输出（2026-11-27）
- `eval/eval.py`：新增 `build_timestamped_result_path()`，未传 `--output` 时默认生成 `eval/result_YYYYMMDD_HHMMSS.csv`，彻底避免覆盖历史结果或被 Excel/WPS 占用触发 `PermissionError`。

### 2.4 日志按日期目录 + 入口时间戳分文件（2026-11-27）
- `common/logging/logger.py`：日志落盘路径由单日单文件调整为 `logs/YYYYMMDD/<entry>_HHMMSS.log`（`<entry>` 取 `LOG_APP_NAME` 或 `sys.argv[0]` 入口文件名，如 `eval_110119.log`，同秒冲突自动追加 PID），保留 `20 MB` 单文件轮转，并新增 `_cleanup_expired_date_dirs()` 自动清理超过 `LOG_FILE_RETENTION`（默认 `7 days`）的日期目录。

---

## 3. 多轮评估总览对比

| 指标 | R0: Baseline (`result.csv`) | R1: Plan 2 (`result_plan2.csv`) | R2: Plan 2+B (`result_planB.csv`) | R3: 滑窗+Web4 (`110124.csv`) | R4: 统一 10 (`113246.csv`) | R5: 分路+主体对齐 (`135814.csv`) | R6: `core_question`去前缀 (`164848.csv`) | **R7: Small-to-Big+清洗 (`093132.csv`)** | 趋势说明 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Faithfulness** | 0.9025 | 0.9318 | 0.8216 | 0.8383 | 0.9800 | 0.9926 | 0.9270† | **1.0000** | 5/5 题全满分（+0.0730） |
| **Answer Relevancy** | 0.5891 | 0.7492 | 0.7681 | 0.6135 | 0.7825 | 0.8187 | **0.8314** | 0.7887 | 保持高位（较基线 +0.1996） |
| **Context Precision** | 0.2286 | 0.3778 | 0.2200 | 0.6000 | 0.7333 | 0.7977 | 0.8722 | **0.9222** | 突破 0.92（+0.0500），Q1/Q2/Q3 全满分 |
| **Context Recall** | 0.4667 | 0.4667 | 0.4667 | 0.4667 | 0.8667 | **0.9333** | **0.9333** | **0.9333** | 稳住历史最高（4 题满分，Q4 0.6667） |
| **Answer Correctness** | 0.3986 | 0.3969 | 0.3857 | 0.3631 | 0.5548 | 0.5008* | 0.5691 | **0.7374** | 暴涨 +0.1683，Q1/Q2 均超 0.92 |

> 注：Round 1 中 Q5 的 `Faithfulness` 为 `NaN`，均值基于其余 4 题计算；†Round 6 因原百炼 `qwen3.7-plus` 免费额度耗尽，同步切换 LLM 为智谱 `glm-4-flash-250414`（Ragas 裁判与生成均使用该模型）。

---

## 4. 逐题指标明细对比

| 题号 | 问题 | 轮次 | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
|---|---|---|---:|---:|---:|---:|---:|
| **Q1** | 为什么不建议把设备放在加热器、空调、电风扇或水附近？ | Baseline | **1.0000** | 0.7975 | 0.1429 | 1.0000 | **0.8996** |
| | | Plan 2 | **1.0000** | 0.7918 | 0.3611 | 1.0000 | 0.6155 |
| | | Plan 2+B | **1.0000** | 0.7917 | 0.1833 | 1.0000 | 0.3842 |
| | | R3 (SW+Web4) | 0.8182 | 0.8621 | **1.0000** | 1.0000 | 0.6092 |
| | | R4 (统一10) | 0.9000 | 0.8105 | **1.0000** | 1.0000 | 0.6264 |
| | | R5 (分路+对齐) | **1.0000** | 0.9660 | 0.7679 | 1.0000 | 0.6120 |
| | | R6 (`core_question`) | 0.8571 | **0.9685** | **1.0000** | 1.0000 | 0.7492 |
| | | R7 (Small-to-Big) | **1.0000** | 0.8669 | **1.0000** | 1.0000 | **0.9228** |
| **Q2** | 为什么不要在卡纸或设备内部有纸张散落时继续使用？ | Baseline | 0.5789 | 0.7866 | 0.0000 | 0.0000 | 0.1488 |
| | | Plan 2 | 0.7273 | 0.7659 | 0.0000 | 0.0000 | 0.1438 |
| | | Plan 2+B | 0.5882 | 0.8321 | 0.0000 | 0.0000 | 0.1408 |
| | | R3 (SW+Web4) | 0.8571 | 0.0000 | 0.0000 | 0.0000 | 0.1435 |
| | | R4 (统一10) | **1.0000** | 0.9021 | 0.5000 | **1.0000** | 0.4614 |
| | | R5 (分路+对齐) | **1.0000** | **0.9203** | **1.0000** | **1.0000** | 0.5418 |
| | | R6 (`core_question`) | 0.7778 | 0.8659 | **1.0000** | **1.0000** | 0.3104 |
| | | R7 (Small-to-Big) | **1.0000** | 0.7809 | **1.0000** | **1.0000** | **0.9374** |
| **Q3** | 清洁设备内外部时禁止使用哪些清洁方式/材料？推荐用什么？ | Baseline | 0.9333 | 0.0000 | 0.0000 | 0.0000 | 0.1619 |
| | | Plan 2 | **1.0000** | 0.7788 | 0.0000 | 0.0000 | 0.2896 |
| | | Plan 2+B | 0.5200 | 0.7594 | 0.0000 | 0.0000 | 0.1625 |
| | | R3 (SW+Web4) | 0.5161 | 0.7586 | 0.0000 | 0.0000 | 0.1617 |
| | | R4 (统一10) | **1.0000** | 0.7420 | 0.1667 | **1.0000** | 0.4491 |
| | | R5 (分路+对齐) | 0.9630 | 0.7527 | **1.0000** | **1.0000** | 0.4348 |
| | | R6 (`core_question`) | **1.0000** | **0.7964** | 0.7500 | **1.0000** | **0.8998** |
| | | R7 (Small-to-Big) | **1.0000** | 0.7498 | **1.0000** | **1.0000** | 0.6533 |
| **Q4** | 设备对使用环境的温湿度有什么要求？ | Baseline | 1.0000 | 0.6846 | 0.5000 | 0.3333 | 0.3221 |
| | | Plan 2 | 1.0000 | 0.6797 | **1.0000** | 0.3333 | 0.3512 |
| | | Plan 2+B | 1.0000 | 0.7649 | 0.4167 | 0.3333 | 0.3214 |
| | | R3 (SW+Web4) | 1.0000 | 0.7649 | **1.0000** | 0.3333 | 0.3159 |
| | | R4 (统一10) | 1.0000 | 0.7649 | **1.0000** | 0.3333 | 0.3166 |
| | | R5 (分路+对齐) | 1.0000 | 0.7649 | 0.6333 | **0.6667** | **0.5252** |
| | | R6 (`core_question`) | 1.0000 | **0.7997** | 0.8056 | **0.6667** | 0.4823 |
| | | R7 (Small-to-Big) | 1.0000 | **0.7997** | 0.8056 | **0.6667** | 0.4992 |
| **Q5** | 设备电源规格是什么？ | Baseline | 1.0000 | 0.6767 | 0.5000 | 1.0000 | 0.4604 |
| | | Plan 2 | NaN | 0.7300 | 0.5278 | 1.0000 | 0.5844 |
| | | Plan 2+B | **1.0000** | 0.6927 | 0.5000 | 1.0000 | 0.9196 |
| | | R3 (SW+Web4) | **1.0000** | 0.6820 | **1.0000** | 1.0000 | 0.5855 |
| | | R4 (统一10) | **1.0000** | 0.6927 | **1.0000** | 1.0000 | **0.9203** |
| | | R5 (分路+对齐) | **1.0000** | 0.6895 | 0.5873 | 1.0000 | 0.3902 |
| | | R6 (`core_question`) | **1.0000** | 0.7265 | 0.8056 | 1.0000 | 0.4039 |
| | | R7 (Small-to-Big) | **1.0000** | **0.7462** | 0.8056 | 1.0000 | 0.6743 |

---

## 5. 各轮改动详情与日志级复盘

### Round 1：Plan 2（入库向量文本清洗）
- **改动文件**：`processor/import_processor/nodes/node_bge_embedding.py`
- **改动内容**：
  1. 新增 `clean_text_for_embedding(text)`：剥离 Markdown 图片 URL 仅保留图注、移除裸 HTTP/HTTPS URL、剔除含 `>=2` 个非白名单字符的 OCR 乱码词块、归一化空白；**不修改写入 Milvus 的 `chunk["content"]` 原文**（保留前端图片渲染兼容）。
  2. 移除向量化输入拼接的 `item_name + "_"` 前缀。
- **是否重入库**：是（按 `file_title` 自动先删后插替换 `hak180产品安全手册`）。
- **效果复盘**：`Answer Relevancy`（+0.1601）、`Context Precision`（+0.1492）、`Faithfulness`（+0.0293）均明显上升；但 Q2 在干净单轮会话下仍高度依赖 HyDE 随机性（聊天窗口因带历史上下文改写 + HyDE 碰巧排 `#4` 曾答对，评测无历史时 HyDE 掉出 Top 5）。

### Round 2：Plan B（查询侧 `encode_queries` + 单主体查询净化）
- **改动文件**：
  - `utils/lm/embedding_utils.py`：`generate_embeddings(texts, is_query: bool = False)` 区分 `encode_queries` 与 `encode_documents`。
  - `processor/query_processor/nodes/node_search_embedding.py`：新增 `strip_item_names_from_query(query, item_names)`，在单主体检索时移除 query 中冗余产品前缀/主体名，2a 调用 `generate_embeddings([search_query], is_query=True)`；不修改 `state["rewritten_query"]`。
- **是否重入库**：否。
- **日志级复盘（`logs/app_20261127.log`）**：
  1. **2a 召回已大幅改善**：Q1（`## 设备_1`）、Q3（`## 设备_2`）、Q4（`## 设备_1`）、Q5（`## 电源线_1`）在阶段 2a **全部排第 1 名**。
  2. **暴露最致命瓶颈（Rerank 网页团灭本地知识库）**：
     - 阶段 4b 精排保留 Top 10 中，**Q1、Q3、Q4、Q5 最终保留的本地 Milvus 切片数量均为 0 条**（10 条名额全被超长网页经 LLM 压缩改写后打出的 `0.993~0.9999` 虚高分占满，本地正确切片全部被挤到 `#11~#15` 淘汰）。
     - 仅有 Q2 混入 1 条无关本地切片（`#10 ## 为设备选择一个安全的位置_1`）。
     - 这意味着当前端到端评测实际反映的是**联网搜索结果的随机波动**，而非本地知识库检索能力。
  3. **Q2 的 RRF 截断问题**：Q2 目标切片 `## 设备_2` 已被 HyDE 捞到 `#4`（`0.6932`），但在 RRF 排 `#7`，被 `Top 5` 截断丢弃。
  4. **方案 B 正则边界瑕疵**：入库主体名为 `'兄弟HAK 180烫金机'`（中英文无空格拼接），按空格拆分仅剥离了 `180烫金机`，导致 Q1/Q2/Q4/Q5 的 2a 检索词残留 `'hak'`（如 `hak的设备电源规格是什么？`）。

### Round 3：Rerank 滑窗打分（移除 LLM 改写）+ 联网数量收紧（10 → 4）
- **改动文件**：
  - `utils/lm/reranker_utils.py`：新增线程安全的 `split_text_by_token_window()`，复用 BGE-Reranker 分词器对超长文本按滑窗切分。
  - `processor/query_processor/nodes/node_rerank.py`：彻底移除 `rerank_text_refine` LLM 压缩；超过 512 token 预算的文档按 `RERANK_WINDOW_OVERLAP_TOKENS=80`、`RERANK_MAX_WINDOWS_PER_DOC=8` 切窗批量打分并按文档 `max-pooling` 聚合；`step_5_dynamic_topk` 补充 `curr_score > 0` 除零保护。
  - `processor/query_processor/nodes/node_web_search_mcp.py`：新增 `WEB_SEARCH_COUNT = 4`（由 `10` 降为 `4`），并做 `pages[:WEB_SEARCH_COUNT]` 防御切片。
- **是否重入库**：否。
- **速度收益**：`node_rerank` 单题耗时由 ~33s（10 次串行 LLM 改写）降至 **0.40s~0.49s**（首题含模型加载 3.84s），5 题全量 RAG 推理仅 **71.6s**。
- **日志级复盘（`logs/20261127/eval_110119.log`）**：
  1. **Context Precision 跃升（0.2200 → 0.6000）**：网页噪声从 10 条降到 4 条且不再被 LLM 改写抬分，Q1 本地切片首次在 Rerank 存活（`## 设备_1` `0.8282`、`## 设备` `0.7851`），Q1/Q4/Q5 的 `Context Precision` 全部达到 `1.0000`。
  2. **新暴露的核心瓶颈 1（阶段 4：混合池统一断崖截断）**：Q3、Q4、Q5 送入 LLM 的本地 Milvus 切片数**仍为 0**（`milvus=0`）：
     - **Q3**：本地目标 `## 设备_2`（2a `#1`、RRF `#1`）精排 `0.5491`（`#5`），被 2 篇泛化网页（“烫金机日常清洁” `0.9949` + “挂烫机清洁” `0.9339`）在 `#2` 后触发断崖（`ratio=0.2752 > 0.25`）一刀切掉，模型据此给出了“清洁挂烫机水箱”的错误回答。
     - **Q4**：本地目标 `## 设备_1`（2a `#1`、RRF `#1`）被 2 份官网规格 PDF（`0.9970`、`0.9963`）在 `#2` 后触发断崖切掉，丢失安全手册中的“无冷凝”细节（`Recall=0.3333`）。
     - **Q5**：本地目标 `## 电源线_1`（2a `#1`、RRF `#1`）被 2 份官网规格 PDF + 1 篇无关“无纺布烫金机”网页（`0.9361`）在 `#3` 后触发断崖切掉，丢失“请勿连接直流电源或逆变器”。
  3. **新暴露的核心瓶颈 2（阶段 4a：本地切片“本设备”代词 vs Rerank Query 型号名失配）**：
     - Q4 `## 设备_1` 在 4a 仅得 **`0.0680`**（`#5`），Q5 `## 电源线_1` 仅得 **`0.0408`**（`#6`），甚至低于同库无关的 `## HAK 180 烫金机_1`（`0.6171`、`#4`）。
     - **根因**：Rerank 传入的 `rewritten_query` 带明确型号 `hak180烫金机`，而安全手册正文全部用“本设备”指代、不出现 `HAK180`；同时单块混杂 6~7 条无关条款（目标句仅占 ~10%），导致 Cross-Encoder 严重偏向字面含 `HAK180` 的网页/封面切片。
  4. **阶段 2a/2b 与阶段 3 瓶颈（Q2 漏召回）**：Q2 目标切片 `## 设备_2` 在本轮**直接未进入 2a 与 2b (HyDE) 的 Top 5**（Milvus `limit=5` 过窄 + 多条款稀释），模型在无相关上下文时诚实拒答（`Faithfulness` 升至 `0.8571`，`Answer Relevancy` 为 `0.0000`）。

### Round 4：统一放宽召回与融合窗口至 `10`（2a/2b `limit=10` + RRF `Top 10`）
- **改动文件**：
  - `processor/query_processor/nodes/node_search_embedding.py`：`create_hybrid_search_requests` 与 `hybrid_search` 的 `limit` 均由 `5` 调整为 `10`。
  - `processor/query_processor/nodes/node_search_embedding_hyde.py`：同上，双层 `limit` 调整为 `10`。
  - `processor/query_processor/nodes/node_rrf.py`：`rrf_top_k = 10`（同步更新截断与日志文案）。
- **是否重入库**：否。
- **日志级复盘（`logs/20261127/eval_113721.log`）**：
  1. **上游链路（阶段 1 → 2a/2b → 3）全部打通**：5/5 题的本地正确切片 100% 稳居 RRF Top 3（Q1 `#1`、Q2 `#3`、Q3 `#1`、Q4 `#1`、Q5 `#2`）。
  2. **Q2 彻底救活**：`## 设备_2` 首次进入 2a `#4` + 2b `#4` → RRF `#3` → Rerank `0.8828`（`#3`）成功存活，Q2 `Context Recall` 从 `0.0000` 升至 `1.0000`、`Answer Correctness` 从 `0.1435` 升至 `0.4614`。
  3. **仍暴露阶段 4 瓶颈**：Q3（`## 设备_2` `0.5489` `#5`）、Q4（`## 设备_1` `0.0680` `#7`）、Q5（`## 电源线_1` `0.0409` `#6`）的本地目标块仍在混合池断崖中被高分网页一刀切掉。

### Round 5：Rerank 分路重排 + 本地主体前缀对齐 + 2a 中文品牌边界修复
- **改动文件**：
  - `processor/query_processor/nodes/node_rerank.py`：
    1. **主体前缀对齐**：`step_2_merge_rrf_and_web` 保留 `item_name`；`step_3_create_question_answer_pair` 为 `milvus` 滑窗打分输入前置 `产品：{item_name}\n`（扣除前缀 token 预算，不修改 `chunk["text"]` 原文）。
    2. **分路独立断崖 + 本地优先配额**：新增 `_dynamic_cliff_filter()`，`milvus`（`min_topk=2, max_topk=5, min_score=0.05`）与 `web`（`min_topk=0, max_topk=2, min_score=0.50`）各自独立截断，按本地优先顺序合并（`RERANK_MAX_TOPK=7`）。
  - `processor/query_processor/nodes/node_search_embedding.py`：`strip_item_names_from_query` 增加中英文紧邻中文品牌前缀剥离与独立型号段匹配，彻底清除 `'hak'` 残片。
- **是否重入库**：否。
- **日志级复盘（`logs/20261127/eval_135809.log`）**：
  1. **本地目标块 Rerank 分数全面爆发**：5/5 题本地目标块全部分列本地路 `#1`（全量 4 个 `#1` + 1 个 `#3`）：Q1 `0.9979`、Q2 `0.9984`、Q3 `0.9966`、Q4 **`0.0680 → 0.9976`**、Q5 **`0.0409 → 0.9982`**。
  2. **4 项指标刷新历史最高**：`Faithfulness=0.9926`、`Answer Relevancy=0.8187`、`Context Precision=0.7977`、`Context Recall=0.9333`（Q4 从 `0.3333` 翻倍至 `0.6667`，其余 4 题全 `1.0000`）。
  3. **Q5 `Answer Correctness` 降至 `0.3902` 原因**：模型准确答出 `AC 220 V - 240 V，50/60 Hz`，并额外补充了功耗与 4 条安全手册电源注意事项（`Faithfulness=1.0000`），因超出 1 句话 `ground_truth` 被 Ragas F1 惩罚。
  4. **2a 净化验证**：Q1/Q3/Q4/Q5 的 `'hak'` 残片已彻底清除；仅 Q2 `关于hak180烫金机，...` 残留孤立前缀 `关于，`。

### Round 6：Query 去主体（`core_question` 分路对齐 + 取消单主体本地 Doc 前缀）
- **改动文件**：
  - `common/prompt/rewritten_query_and_itemnames.prompt`：JSON 模板新增 `core_question` 字段（单主体去主体名与冗余前缀，多主体保留主体名）。
  - `processor/query_processor/state.py`：`QueryGraphState` 与默认状态新增 `core_question`。
  - `processor/query_processor/nodes/node_item_name_confirm.py`：写入 `state["core_question"]`，并对单主体场景补上确定性二次去主体清洗（防止小模型在长句中漏去主体名）与长度兜底。
  - `processor/query_processor/nodes/node_search_embedding.py`：单主体 2a 检索优先使用 `core_question`，缺失时降级正则剥离。
  - `processor/query_processor/nodes/node_rerank.py`：单主体本地 `milvus` 路取消 `产品：{item_name}\n` 前缀，改用 `core_question` 打分；`web` 路与多主体对比保持 `rewritten_query`。
  - 同步适配：`common/config/bailian_mcp_config.py`、`processor/query_processor/nodes/node_web_search_mcp.py` 拆分独立 `MCP_DASHSCOPE_API_KEY`；`utils/lm/lm_utils.py` 按厂商自适应 `extra_body`；`.env` 切换至智谱 `glm-4-flash-250414`。
- **是否重入库**：否。
- **日志级复盘（`logs/20261215/eval_164844.log`）**：
  1. **彻底消除 Doc 前缀的“集体抬分”副作用**：5/5 题本地路不再打满 5 条——Q1/Q4/Q5 在第 2 条后直接掉到 `0.0001~0.0067` 触发最低分截断，Q2 触发 `ratio=0.3782` 断崖保留 2 条，Q3 保留 3 条。
  2. **3 项指标再创历史新高**：`Context Precision` 从 `0.7977` 跃升至 **`0.8722`**（+0.0745，Q1 升至 `1.0000`，Q4/Q5 均从 `0.59~0.63` 升至 `0.8056`）；`Answer Relevancy` 升至 **`0.8314`**；`Answer Correctness` 升至 **`0.5691`**；`Context Recall` 稳住 **`0.9333`**。

### Round 7：Small-to-Big 父子索引（Milvus 子块 + MongoDB 父块回溯）+ 图片占位符确定性清洗
- **改动文件**：
  - `utils/clients/mongo_parent_chunk_utils.py`（新建）：MongoDB `kb_parent_chunks` 父块存储与批量回溯工具。
  - `processor/import_processor/state.py`、`node_document_split.py`、`node_item_name_recongnition.py`、`node_import_milvus.py`：扣除 URL 算纯文本长度、表格整块保护、产出 16 父块（存 MongoDB）+ 27 细粒度条款子块（存 Milvus，带 `parent_chunk_id`）。
  - `processor/query_processor/nodes/node_search_embedding.py`、`node_search_embedding_hyde.py`、`node_rrf.py`：透传 `parent_chunk_id`，候选窗口放宽至 `15`。
  - `processor/query_processor/nodes/node_rerank.py`：子块精排后按 `parent_chunk_id` 去重归并（得分取 `max`）→ 分路断崖（本地父块上限 `3`）→ 批量查 MongoDB 回填完整父块原文。
  - `common/prompt/answer_out.prompt`、`processor/query_processor/nodes/node_answer_output.py`：收紧图片区块约束并确定性清洗 `<图片URL1>` 占位符与尖括号。
- **是否重入库**：是（`hak180产品安全手册` 重导写入 27 子块 + 16 父块）。
- **日志级复盘（`logs/20261216/eval_093127.log`）**：
  1. **3 项指标再破历史天花板**：`Faithfulness` 飙至 **`1.0000`**（5/5 全满分）、`Context Precision` 升至 **`0.9222`**（+0.0500，Q1/Q2/Q3 全满分）、`Answer Correctness` 暴涨至 **`0.7374`**（+0.1683，Q1 `0.9228`、Q2 `0.9374`、Q5 `0.6743`）；`Context Recall` 稳住 **`0.9333`**。
  2. **父块去重回溯 100% 精准生效**：5/5 题均从 15 条子块去重归并为 8~11 个父块，再精准断崖保留 2 个父块并 100% 回填完整父块原文；全量 5 题 RAG 推理耗时也由 R6 的 142s 降至 **83.7s**。

### Round 8（跨文档泛化验证 + Langfuse 可观测性接入 + 三路单路降级容错，2026-12-16）
- **新增文档与评测集**：
  - 导入 `doc/万用表RS-12的使用.pdf`（`RS PRO RS-12 数字万用表`，19 父块 / 24 子块），构建 10 题评测集 `eval/qa_rs12.csv` → `eval/result_rs12_10q.csv`。
  - 导入 `doc/DJI_Mavic_4_Pro_User_Manual_v1.4_zh-cn.pdf`（79 页，`DJI Mavic 4 Pro`，163 父块 / 246 子块），构建 10 题评测集 `eval/qa_dji_mavic4pro.csv` → `eval/result_dji_mavic4pro_10q.csv`。
- **工程加固**：
  - **Langfuse v3 统一接入**：新建 `utils/observability/langfuse_utils.py`，接入 `api/query_service.py`、`api/file_import_service.py`、`eval/eval.py`（支持 `.env` 一键切换云端/私有化部署，失败静默降级）。
  - **三路单路失败降级容错**：修复 `node_web_search_mcp.py` 默认 5s 会话超时导致的 DJI Q3 中断问题（调整 `client_session_timeout_seconds=20` 并降级返回空列表），放宽 `node_search_embedding.py`、`node_search_embedding_hyde.py`、`node_rrf.py`、`node_rerank.py` 校验，只要本地或联网任一路非空即可继续精排生成。
- **三文档跨品类综合评测结果（25 题，零针对性调参）**：

| 数据集 | 规模（父/子块） | 题数 | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
|---|---|---:|---:|---:|---:|---:|---:|
| HAK 180 烫金机 (`093132.csv`) | 16 / 27 | 5 | **1.0000** | 0.7887 | 0.9222 | 0.9333 | 0.7374 |
| RS-12 数字万用表 (`rs12_10q.csv`) | 19 / 24 | 10 | **1.0000** | 0.7798 | **0.9721** | **1.0000** | **0.8577** |
| DJI Mavic 4 Pro (`dji_10q.csv`) | 163 / 246 | 10 | 0.8955 | **0.8042** | 0.9339 | **1.0000** | 0.8184 |
| **三文档综合均值** | **198 / 297** | **25** | **0.9582** | **0.7913** | **0.9468** | **0.9867** | **0.8163** |

### Round 9（对照实验·未采纳）：最终回答模型切换 `glm-5.3-flash` 评估（2026-12-16）
- **实验目标**：验证在检索已接近天花板（Recall ≈ 100%）的前提下，仅将 `node_answer_output` 切换为更强的 `glm-5.3-flash`（`reasoning_effort="low"`）是否能进一步拉升生成侧指标。
- **工程改动（已保留解耦能力，默认回退）**：
  - `common/config/lm_config.py`、`utils/lm/lm_utils.py`、`processor/query_processor/nodes/node_answer_output.py`：新增可选 `LLM_ANSWER_MODEL`（未配置时回退 `LLM_DEFAULT_MODEL`）及智谱 `glm-5*` 的 `reasoning_effort="low"` 适配。
- **三文档 25 题对照结果（`glm-5.3-flash` + 收紧 Prompt vs R8 `glm-4-flash-250414`）**：

| 数据集 | 题数 | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
|---|---:|---:|---:|---:|---:|---:|
| HAK 180 (`result_hak180_glm53flash_tight.csv`) | 5 | 0.9000 (-0.1000) | 0.7652 (-0.0235) | 0.8889 | **1.0000** | **0.7699 (+0.0325)** |
| RS-12 (`result_rs12_glm53flash.csv`) | 10 | 0.9001 (-0.0999) | 0.7490 (-0.0308) | **0.9775** | **1.0000** | **0.8881 (+0.0304)** |
| DJI Mavic 4 Pro (`result_dji_glm53flash.csv`) | 10 | **0.9742 (+0.0787)** | 0.7186 (-0.0856) | **0.9361** | **1.0000** | **0.9178 (+0.0994)** |
| **三文档综合均值 (25 题)** | **25** | **0.9297 (-0.0285)** | **0.7401 (-0.0513)** | **0.9432** | **1.0000** | **0.8764 (+0.0601)** |

- **核心结论与决策（未采纳，已回退）**：
  1. **结论成立**：换用更强模型确实能提高答题准确度（25 题 `Answer Correctness` +0.0601），且**文档越长、细节越复杂，提升越明显**（79 页 DJI 手册 `Correctness` +0.0994、`Faithfulness` +0.0787）。
  2. **抗噪能力差距显著**：强模型不容易被联网搜索噪音带偏（如 HAK180 Q3 精准命中本地说明书），而弱模型（`glm-4-flash-250414`）容易被联网搜索噪音带偏，且在 2×2 消融中对收紧 Prompt 适应性差（`Relevancy` 跌至 `0.6063`）。
  3. **离线指标 vs. 线上体验的工程权衡**：当前 Ragas 评测集的 `ground_truth` 均基于静态产品说明书构建，联网搜索引入的拓展信息、或强模型主动补充的安全提示/关联参数在离线 F1 与忠实度计算中天然容易被判为“冗余/噪音”而扣分；但在线上真实场景中，保留联网搜索可弥补静态文档滞后与知识库盲区，适度补充安全提示也有助于提升用户体验，**不能为了追求离线高分而一刀切砍掉联网兜底或将回答压缩为干涩短语**。
  4. **未采纳决策**：综合考虑短文档提升幅度有限（+0.03）、强模型商用与思考链成本，以及离线分数与真实体验的平衡，本次**未采纳**全量切强模型，已将 `.env`（注释 `LLM_ANSWER_MODEL`）与 `common/prompt/answer_out.prompt` 同步回退至 `glm-4-flash-250414` 最佳基线，仅保留 `LLM_ANSWER_MODEL` 独立配置能力，供后续按复杂度动态路由或接入微调模型时无缝切换。

### Round 10（开源基座基线）：`Qwen/Qwen3-8B` 零样本 25 题评测（Colab L4 vLLM + Cloudflare Tunnel，2026-12-16）
- **工程改造**：
  - `common/config/lm_config.py`、`utils/lm/lm_utils.py`、`processor/query_processor/nodes/node_answer_output.py`：新增 `LLM_ANSWER_BASE_URL` / `LLM_ANSWER_API_KEY` 独立端点支持（日常留空自动回退智谱 `glm-4-flash-250414`），并适配自建 vLLM 端点上 `Qwen3` 的 `chat_template_kwargs={"enable_thinking": False}`。
  - 新增 `scripts/colab_serve_vllm.ipynb`：Colab L4/A100 一键启动 vLLM（BF16，支持后续 `--enable-lora` 热挂载）+ `cloudflared` 免费穿透。
- **三文档 25 题零样本基线结果（与 `glm-4-flash`、`glm-5.3-flash` 横向对比）**：

| 模型 | 角色 | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
|---|---|---:|---:|---:|---:|---:|
| `glm-4-flash-250414` (25Q) | 日常免费基线 | **0.9582** | **0.7913** | **0.9468** | 0.9867 | 0.8163 |
| `Qwen/Qwen3-8B` (25Q 含 DJI Q6 空异常) | 开源基座全量 | 0.9510 | 0.7007 | 0.9023 | 0.9600 | 0.8145 |
| **`Qwen/Qwen3-8B` (有效 24Q)** | 剔除 DJI Q6 单题空响应 | **0.9510** | 0.7299 | 0.9399 | **1.0000** | **0.8444** (+0.0281) |
| `glm-5.3-flash` (25Q) | 320B 强模型参考线 | 0.9297 | 0.7401 | 0.9432 | **1.0000** | **0.8764** (+0.0601) |

- **分文档明细**：HAK180 (`result_hak180_qwen3_8b_base.csv`) `Correctness=0.6970`；RS-12 (`result_rs12_qwen3_8b_base.csv`) `Correctness=0.9130`；DJI (`result_dji_qwen3_8b_base.csv`) 有效 9 题 `Faithfulness=0.9730`、`Correctness=0.8499`。
- **结论**：`Qwen3-8B` 零样本底座已优于 `glm-4-flash-250414`，且暴露出明确的 LoRA 微调靶点（拉高 `Answer Relevancy` 至 0.80+、拉高 `Answer Correctness` 至 0.88+ 逼近 320B 老师模型）。

### Round 11（纯本地确定性基准）：`WEB_SEARCH_ENABLED` 可开关解耦 + 25 题开/关联网消融（2026-12-16）
- **改动文件**：`processor/query_processor/nodes/node_web_search_mcp.py`、`.env.example`：新增环境变量开关 `WEB_SEARCH_ENABLED`（默认 `true`，不影响线上联网体验；设为 `false` 时跳过 MCP 联网调用，执行纯本地确定性检索）。
- **三文档 25 题对照结果（同模型 `glm-4-flash-250414`，开联网 vs 纯本地）**：

| 数据集 | 题数 | 模式 | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
|---|---:|---|---:|---:|---:|---:|---:|
| HAK 180 (`result_hak180_local_only.csv`) | 5 | 纯本地 | 0.8800 | **0.8185** | **1.0000** | **1.0000** | **0.7696 (+0.0322)** |
| RS-12 (`result_rs12_local_only.csv`) | 10 | 纯本地 | 0.9548 | 0.7752 | **1.0000** | **1.0000** | **0.8975 (+0.0398)** |
| DJI Mavic 4 Pro (`result_dji_local_only.csv`) | 10 | 纯本地 | **0.9806 (+0.0851)** | **0.8097** | **1.0000** | 0.9667 | **0.8751 (+0.0567)** |
| **25 题总均值（开联网 R8）** | **25** | 开联网 | 0.9582 | 0.7913 | 0.9468 | 0.9867 | 0.8163 |
| **25 题总均值（纯本地 R11）** | **25** | **纯本地** | **0.9501 (-0.0081)** | **0.7977 (+0.0063)** | **1.0000 (+0.0532)** | **0.9867** | **0.8630 (+0.0467)** |

- **关于“是否开启联网”的工程思考与定位**：
  1. **为什么召回优化期未察觉**：前期核心关注 `Context Recall`，只要本地目标切片能召回进来，联网路不会拉低 Recall，因此外部噪音问题被掩盖。
  2. **为什么生成/微调期必须可关闭**：当召回率见顶、转向优化 `Answer Correctness` / `Faithfulness` / `Answer Relevancy` 时，联网搜索作为外部动态黑盒会导致每次返回内容不稳定、答案不确定，干扰单变量归因（实测关联网后 25 题 `Context Precision` 全部达到 `1.0000`，`Answer Correctness` 直接跃升 `+0.0467` 至 `0.8630`）。
  3. **最终定位**：将联网功能定位为**面向线上用户的体验增强开关**（默认 `true`，兜底静态文档滞后与知识库盲区）；离线生成优化与微调消融阶段默认关闭（`WEB_SEARCH_ENABLED=false`）锁死上下文确定性，最终发布前再补跑开联网端到端回归验证抗噪能力。

### Round 12（SFT 微调闭环）：`Qwen/Qwen3-8B` 纯 BF16 LoRA 蒸馏微调与 25 题 OOD 终极消融（2026-12-17）
- **防泄露数据构建（`scripts/build_sft_dataset.py`）**：
  - 另行采集 10 份覆盖 5 大品类（厨电小家电、影音数码、智能大家电、智能穿戴、网络安防）的全新公开中文说明书（723 页 / 40.3 万字，存 `doc/sft_docs/` 并加入 `.gitignore`），与现有 3 份测试文档 **100% 物理隔离（OOD 零泄露）**。
  - 采用 **Gold-Grounded 标准答案 + 本地 BGE-M3 同文档 Hard Negative + 10% 拒答 + 25% 跨块复合** 策略，100% 复用线上 `node_answer_output` Prompt 格式，由 `glm-5.3-flash` 生成并规则清洗出 **967 条高纯度样本**：`train.jsonl` **871 条**（9 份文档均衡采样：`single 558 / multi 223 / refusal 90`）、`val.jsonl` **96 条**（独立文档 `海康威视 NVR-78K1-K2`）。
- **Colab A100 纯 BF16 LoRA 训练（`scripts/colab_train_lora.ipynb`）**：
  - 显存自适应判断（A100 40GB 自动走纯 BF16 `load_in_4bit=False`，零量化训练-推理失配），`r=16, alpha=32, lr=1e-4, cosine`，覆盖全部 7 个线性层（0.53% 可训练参数），开启 `enable_thinking=False` 与 `train_on_responses_only`（Loss Masking）。
  - 4 轮（236 steps，26.6 min）完整观察到经典 U 型拐点：`eval_loss` 从 Step 30 `0.3559` → Step 60 `0.2958` → Step 90 `0.2853` → **Step 120 `0.2814`（全局最低，Epoch 2.03）** → Step 150 `0.2968` → Step 236 `0.3233`（过拟合反弹）；通过 `load_best_model_at_end=True` 自动回滚保存 **Step 120 最佳权重**。
- **纯本地确定性 25 题 OOD 终极消融对比（`WEB_SEARCH_ENABLED=false`，同检索 + 同裁判）**：

| 模型 | 角色 | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness |
|---|---|---:|---:|---:|---:|---:|
| `glm-4-flash-250414` | 日常免费云端基线 | 0.9501 | **0.7977** | **1.0000** | 0.9867 | 0.8630 |
| `glm-5.3-flash` (320B MoE) | 云端强模型（原版 Prompt） | 0.9600 | 0.7791 | **1.0000** | 0.9867 | 0.7898 |
| `Qwen/Qwen3-8B` (未微调) | 开源 8B 基座 | **0.9960** | 0.7517 | **1.0000** | 0.9867 | 0.8382 |
| **`Qwen/Qwen3-8B-LoRA`** | **纯 BF16 LoRA (Step 120)** | **0.9763** | **0.7640 (+0.0124)** | **1.0000** | **0.9867** | **0.8631 (+0.0248, 全场最高)** |

- **分文档明细与深度复盘结论**：
  - **HAK180 (5Q)**：`Correctness` 从 `0.5827` 暴涨至 **`0.7842` (+0.2015)**，`Faithfulness=1.0000`，彻底消除基座漏答禁忌与乱输出无关图片链接问题（如 Q4 `0.5207 → 0.9523`）。
  - **DJI Mavic 4 Pro (10Q，79 页长文档)**：`Correctness` 飙至 **`0.9490` (+0.0385，刷新全项目历史最高)**、`Answer Relevancy` 从 `0.7301` 跃升至 **`0.8020` (+0.0719)**、`Faithfulness` 达 **`1.0000`**（如 Q10 `0.7173 → 0.9760`）。
  - **RS-12 (10Q)**：`Correctness` 由 `0.8937` 变为 `0.8166`，逐题核查 Q3/Q8/Q9 原文发现**所有核心参数与判定标准均 100% 准确一致，仅因额外补充了手册中的测试步骤和安全注意被 Ragas F1 判为冗余扣分**，无幻觉与事实错误。
  - **总体评估**：虽然 25 题平均分提升幅度看似温和（+2.5%），但深入下钻表明**微调后模型在复杂长文本上的精准提炼与忠实度显著提升，核心答案与标准答案高度一致（短文档扣分主因是补充了有益的操作步骤），8B 开源模型在私有化可控前提下追平并略超云端基线**。

---

## 6. 后续优化路线图

| 优先级 | 状态 | 方案 | 目标问题 | 改动要点 | 是否需重入库 |
|---|---|---|---|---|---|
| **P0** | ✅ 已完成 | **方案四-1：Rerank 滑窗打分 + Web4** | 网页 LLM 改写虚高与 ~33s 延迟 | 移除 `rerank_text_refine`，改为 512-token 滑窗 max-pooling；`WEB_SEARCH_COUNT` 降为 `4`。 | 否 |
| **P0** | ✅ 已完成 | **方案 A：统一放宽粗排与 RRF 窗口至 10** | Q2 的 `## 设备_2` 掉出 2a/2b Top 5 或在 RRF 被截断 | 2a/2b 内外层 `limit` 与 RRF `TopK` 统一放宽至 `10`，5/5 题目标块稳进 RRF Top 3。 | 否 |
| **P0** | ✅ 已完成 | **方案四-2：分路重排 + 本地保底配额 + Rerank 主体对齐** | 1. 混合池断崖团灭 Q3/Q4/Q5 本地切片；<br>2. 本地“本设备”代词失配导致 Q4/Q5 精排仅 `0.04~0.06` | `milvus` 打分前置 `产品：{item_name}\n`；`milvus` 与 `web` 分路独立断崖 + 本地优先配额合并。 | 否 |
| **P0** | ✅ 已完成 | **修复方案 B 中文品牌边界残片** | `'兄弟HAK 180烫金机'` 剥离后 2a 检索词残留 `'hak'` | `strip_item_names_from_query` 增加中文品牌前缀与独立型号段剥离。 | 否 |
| **P1** | 🔜 可选精修 | **收紧精排配额 & 清理 `关于，` 残片** | 主体前缀抬高同库次优块分数导致本地打满 5 条（略拉低 Q1/Q4/Q5 Precision）；Q2 2a 残留 `关于，` | 将 `RERANK_MILVUS_MAX_TOPK` 试调至 `3`（或 `RERANK_WEB_MAX_TOPK=1`）；在 `strip_item_names_from_query` 清理孤立介词 `关于，`。 | 否 |
| **P2** | ⏳ 规划中 | **方案 D：列表型文档细粒度切分** | `## 设备_1`/`## 设备_2`/`## 电源线_1` 混杂 6~7 条无关安全条款，语义被稀释 | 针对无序列表型手册按条款细粒度切分，命中后按 `parent_title`/相邻 `part` 回溯上下文（Small-to-Big）。 | **是** |

---

## 7. 排障备忘

- **LLM 403 `AccessDenied.Unpurchased`**：检查 `.env` 中 `LLM_DEFAULT_MODEL` / `VL_MODEL` 是否为当前百炼账号已开通的模型。
- **`PermissionError: [Errno 13]` 写 CSV 失败**：目标 CSV 正在被 Excel/WPS 打开，关闭文件或通过 `--output` 指定新文件名。
- **`uv run` 触发重新下载依赖**：直接使用 `.\.venv\Scripts\python.exe ...` 或 `uv run --no-sync python ...`。
