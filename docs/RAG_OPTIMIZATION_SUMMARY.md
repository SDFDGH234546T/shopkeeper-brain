# shopkeeper-brain RAG 检索评估与优化复盘总结

> 本文面向个人技术复盘与面试/作品集沉淀，按 **Round 0 → Round 7** 真实迭代时间线，还原 `shopkeeper-brain` 项目从 Baseline 到五项核心指标全面跃升的完整排障过程，聚焦每一轮 **“发现了什么问题 → 做了什么修改 → 为什么要这么改 → 带来什么变化”**，并在文末提炼可复用的 RAG 排障方法论。
>
> 原始逐题数据台账与工程排障备忘见 [EVAL_OPTIMIZATION_LOG.md](EVAL_OPTIMIZATION_LOG.md)。

---

## 1. 核心成果总览

基于 Ragas 离线评估（`eval/eval.py` + `eval/qa.csv`，覆盖 5 类典型安全手册问答，主体 `兄弟HAK 180烫金机`），经过 7 轮精准迭代，核心检索与生成质量实现跨越式提升：

| 指标 | R0 Baseline | R1 入库清洗 | R2 查询侧对齐 | R3 滑窗+Web4 | R4 统一 10 | R5 分路+主体对齐 | R6 `core_question`去前缀 | **R7 Small-to-Big+清洗** | 累计提升 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Faithfulness（忠实度）** | 0.9025 | 0.9318 | 0.8216 | 0.8383 | 0.9800 | 0.9926 | 0.9270† | **1.0000** | **+0.0975** |
| **Answer Relevancy（回答相关性）** | 0.5891 | 0.7492 | 0.7681 | 0.6135 | 0.7825 | 0.8187 | **0.8314** | 0.7887 | **+0.1996** |
| **Context Precision（上下文精确率）** | 0.2286 | 0.3778 | 0.2200 | 0.6000 | 0.7333 | 0.7977 | 0.8722 | **0.9222** | **+0.6936** |
| **Context Recall（上下文召回率）** | 0.4667 | 0.4667 | 0.4667 | 0.4667 | 0.8667 | **0.9333** | **0.9333** | **0.9333** | **+0.4666** |
| **Answer Correctness（答案正确率）** | 0.3986 | 0.3969 | 0.3857 | 0.3631 | 0.5548 | 0.5008* | 0.5691 | **0.7374** | **+0.3388** |
| **Rerank 单题耗时** | ~33s | ~33s | ~33s | **0.40~0.49s** | **0.46~0.59s** | **~0.5s** | **~0.5s** | **~0.4s** | **提速 ~80x** |

> *R5 `Answer Correctness` 均值小幅回落因 Q5 补充了额外注意事项被 Ragas F1 扣分；†R6 起 LLM 切换为智谱 `glm-4-flash-250414`；R7 中 Q4 Recall 仍显示 `0.6667` 经排查为评测集脏标注所致（已修正）。

---

## 2. Round 0 → Round 7 迭代排障全记录

### Round 0：Baseline 摸底 —— 发现“检索黑盒”与低召回困境

- **发现什么问题**：
  - 基线 `Context Precision` 仅 `0.2286`、`Context Recall` 仅 `0.4667`，Q2（卡纸散落）、Q3（清洁方式）的 Precision 与 Recall 均为 `0.0000`。
  - 更致命的是**全链路缺乏阶段级可观测性**：只看最终得分无法判断错误发生在主体识别、普通向量召回（2a）、HyDE（2b）、联网搜索（2c）、RRF 融合（3）还是 Rerank 精排（4）。
- **做了什么修改**：
  - 先行补齐全链路阶段切片日志（`common/logging/logger.py` 新增 `log_stage_chunks()`），在阶段 1 → 5 统一打印每路命中切片、来源排名、打分及**被截断/淘汰的切片**。
- **为什么要这么改**：
  - RAG 是串行漏斗，下游的错误往往是上游被埋掉的果。不把每个节点的“保留集 + 淘汰集”打出来，所有调参都是盲人摸象。

---

### Round 1：入库向量文本清洗（Plan 2）—— 消除 MinIO URL 与 OCR 乱码污染

- **发现什么问题**：
  - 查看入库切片原文发现，Markdown 切片中混杂了大量长图片 URL（`http://<MINIO_HOST>:9000/.../<64位hash>.jpg`）和 PDF 解析残留的 OCR 乱码字符，且入库向量化时强行拼接了 `item_name + "_"` 前缀。
  - 这些噪声稀释了 BGE-M3 的稠密语义与稀疏词权，导致正确切片相似度被拉低。
- **做了什么修改**：
  - 修改 `processor/import_processor/nodes/node_bge_embedding.py`：新增 `clean_text_for_embedding()`，在向量化前剥离图片 URL（仅保留图注）、移除裸链接与 OCR 乱码词块、去掉 `item_name + "_"` 前缀；**不修改写入 Milvus 的 `content` 原文**，随后重新入库 `hak180产品安全手册`。
- **为什么要这么改**：
  - **解耦“检索文本”与“展示文本”**：前端和答案生成节点需要从 `content` 原文正则提取图片 URL 渲染给用户，因此必须“向量化输入清洗、落库原文不动”，在不破坏下游兼容性的前提下提纯向量空间。
- **指标变化**：
  - `Answer Relevancy`（`0.5891 → 0.7492`）、`Context Precision`（`0.2286 → 0.3778`）、`Faithfulness`（`0.9025 → 0.9318`）全面上升；但 `Context Recall` 仍停留在 `0.4667`，Q2/Q3 依然未救活。

---

### Round 2：查询侧编码对齐 + 单主体查询净化（Plan B）—— 意外揭开“网页团灭本地库”真相

- **发现什么问题**：
  1. `utils/lm/embedding_utils.py` 中查询与文档统一调用 `encode_documents()`，未利用 BGE-M3 专为短问句设计的 `encode_queries()`。
  2. Milvus 查询已通过 `item_name in ['兄弟HAK 180烫金机']` 精确过滤主体，但 query 中仍带着冗余的 `hak180烫金机：`，导致稀疏检索偏向含型号名的封面页而非正文安全条款。
- **做了什么修改**：
  - `utils/lm/embedding_utils.py`：`generate_embeddings(texts, is_query=False)` 按 `is_query` 路由至 `encode_queries()` / `encode_documents()`。
  - `processor/query_processor/nodes/node_search_embedding.py`：新增 `strip_item_names_from_query()`，仅在单主体 2a 检索时剥离冗余产品名前缀，不改动 `state["rewritten_query"]`（保证 HyDE、联网搜索与 Rerank 仍保有完整产品名）。
- **为什么要这么改**：
  - **精准控制作用域**：Milvus 有硬过滤表达式，所以 2a 不需要型号词；但联网搜索如果没有型号词就会搜偏。只在 2a 内部局部净化，避免破坏其他分支。
- **指标变化与关键发现（转折点）**：
  - 表面指标反而下滑（`Context Precision` 跌回 `0.2200`、`Faithfulness` 跌至 `0.8216`），但**阶段日志揭开了最致命的隐藏 Bug**：
    - 阶段 2a 已经极大改善，Q1/Q3/Q4/Q5 的本地目标切片**全部排第 1 名**；
    - 然而到了阶段 4b（Rerank 保留 Top 10），**Q1/Q3/Q4/Q5 最终进入 LLM 的本地切片数量竟然全是 0 条！** 10 个名额全被联网网页以 `0.993 ~ 0.9999` 的虚高分占满，且每题在 Rerank 串行耗时 ~33 秒。

---

### Round 3：Rerank 滑窗打分（移除 LLM 改写）+ 联网限流 4 条 —— 消灭虚高分与 33s 延迟

- **发现什么问题（深挖 Round 2 根因）**：
  - `node_rerank.py` 对超过 512 token 的文档调用了 LLM 压缩（`rerank_text_refine`），Prompt 要求 LLM **围绕用户 `question` 改写网页**。
  - 这导致两个严重后果：
    1. **分数作弊虚高**：10 篇超长网页被 LLM 改写成贴合 `question` 的摘要后，Cross-Encoder 对改写稿疯狂打出 `0.993~0.9999`，而未改写的本地原始安全手册切片自然干不过；
    2. **性能灾难**：10 篇网页串行调 LLM 压缩，单题 Rerank 耗时 ~33 秒。
- **做了什么修改**：
  - `utils/lm/reranker_utils.py`：新增 `split_text_by_token_window()`，复用 BGE-Reranker 分词器按 token 滑窗切分超长原文。
  - `processor/query_processor/nodes/node_rerank.py`：彻底移除 LLM 压缩，改为 `overlap=80`、`max_windows=8` 的滑窗批量打分 + 按文档 `max-pooling` 聚合。
  - `processor/query_processor/nodes/node_web_search_mcp.py`：将联网返回数 `WEB_SEARCH_COUNT` 从 `10` 收紧至 `4`。
- **为什么要这么改**：
  - 相比“直接硬截断 512 token”（会丢掉网页中后段的答案）和“LLM 压缩”（改写失真 + 延迟高），**原文滑窗 + max-pooling** 既保留了原文真实分布、不丢长文尾部信息，又能 GPU 一次 batch 算完，把延迟直接打到亚秒级。
- **指标变化与新暴露问题**：
  - `node_rerank` 单题耗时从 **~33s 骤降至 0.40s~0.49s**；
  - `Context Precision` 从 `0.2200` 跃升至 **`0.6000`**（Q1 本地切片首次存活）；
  - 但日志暴露出剩下的两块硬骨头：
    1. **Q2 粗排漏召回**：`## 设备_2` 混杂 6~7 条无关条款，在 `limit=5` 下掉出 2a/2b Top 5；
    2. **Q3/Q4/Q5 本地仍为 0**：即使没有 LLM 改写，单主题网页仍容易打出 `0.93~0.998`，触发混合池 `ratio > 0.25` 断崖把本地切片切死。

---

### Round 4：统一放宽粗排与 RRF 窗口至 `10` —— 打通上游全链路，救活 Q2

- **发现什么问题**：
  - 2a/2b 内外层 `limit` 与阶段 3 RRF 截断全部卡在 `5`，容错窗口过窄：哪怕单路排到 `#6` 或跨路融合排到 `#7`，还没进精排就被直接丢弃（Q2 卡纸题的直接死因）。
- **做了什么修改**：
  - `node_search_embedding.py`、`node_search_embedding_hyde.py`：内外层 `limit` 均从 `5` 放宽至 `10`。
  - `node_rrf.py`：`rrf_top_k` 从 `5` 同步放宽至 `10`。
- **为什么要这么改**：
  - **粗排与融合必须联动放宽**，只放 2a/2b 不放 RRF 仍会被 RRF 切死；同时由于 Round 3 已将 Rerank 改为 GPU 批处理滑窗，本地候选从 5 增至 10 带来的耗时增量仅 `<0.1s`，性价比极高。
- **指标变化与深度诊断**：
  - **五项指标全线跃升**：`Faithfulness` `0.8383 → 0.9800`、`Context Recall` `0.4667 → 0.8667`、`Answer Correctness` `0.3631 → 0.5548`；
  - **上游全部打通**：5/5 题的本地目标切片 100% 稳居 RRF Top 3（Q2 `## 设备_2` 首次在 2a `#4` + 2b `#4` → RRF `#3` → Rerank `0.8828` 存活）；
  - **揪出最后一道大闸（阶段 4 精排）**：虽然 Q3 表面 `Recall=1.0`，但看日志发现 Q3/Q4/Q5 的本地正确块依然全被 Rerank 断崖切死，尤其发现了一个极其隐蔽的现象——**Q4 `## 设备_1` 在 Rerank 仅得 `0.0680`（`#7`）、Q5 `## 电源线_1` 仅得 `0.0409`（`#6`）**，比同库无关封面页还低 15 倍！

---

### Round 5：Rerank 分路重排 + 本地主体前缀对齐 + 2a 品牌边界修复 —— 彻底打穿精排瓶颈

- **发现什么问题（深挖 Q4 `0.0680` / Q5 `0.0409` 根因）**：
  1. **本体代词失配**：安全手册正文全用 **“本设备”** 指代、完全不出现 `HAK180`，而 Rerank query 带着明确的 `hak180烫金机`，且 `node_rerank.py` 在融合时丢掉了本地切片的 `item_name`。Cross-Encoder 判定本地正文“未提及 HAK180”，给出极低分。
  2. **混合池统一断崖误杀**：`milvus` 与 `web` 共用一条断崖线，高分网页（`0.99+`）后面一掉分就触发 `ratio > 0.25`，把本地知识库全部清零。
  3. **2a 中文品牌边界残片**：`'兄弟HAK 180烫金机'` 中英文无空格拼接，按空格拆只剥掉了 `180烫金机`，导致 Q1/Q4/Q5 检索词残留 `'hak'`。
- **做了什么修改**：
  - `node_rerank.py`：
    1. **打分前置主体上下文**：`step_2_merge_rrf_and_web` 保留 `item_name`；`step_3_create_question_answer_pair` 仅在构造本地滑窗打分输入时前置 `产品：{item_name}\n`（自动扣除 token 预算，**不污染 `chunk["text"]` 原文**）。
    2. **分路独立断崖 + 本地优先配额**：新增 `_dynamic_cliff_filter()`，`milvus`（`min_topk=2, max_topk=5, min_score=0.05`）与 `web`（`min_topk=0, max_topk=2, min_score=0.50`）各自独立截断，按“本地在前、高分网页补充在后”合并（总上限 `7`）。
  - `node_search_embedding.py`：`strip_item_names_from_query` 增加中英文紧邻中文品牌前缀剥离与独立型号段变体，彻底清掉 `'hak'` 残片。
- **为什么要这么改**：
  - **在打分侧补主体、而非重入库改原文**：零重入库成本，既不破坏向量空间（Round 1 已验证入库拼产品名会干扰检索），又精准补齐了 Cross-Encoder 所需的实体归属上下文。
  - **分路截断而非简单加权**：本地知识库和互联网网页的文本形态与分数分布本就不同（多条款手册 vs 单主题文章），分路各自断崖 + 配额保障才能从结构上杜绝“网页挤死本地库”。
- **指标变化**：
  - **5/5 本地目标块精排分数全面爆发**：全部拿下本地路 `#1`（Q1 `0.9979`、Q2 `0.9984`、Q3 `0.9966`、Q4 **`0.0680 → 0.9976`**、Q5 **`0.0409 → 0.9982`**）；
  - **4 项指标创历史最高**：`Faithfulness=0.9926`、`Answer Relevancy=0.8187`、`Context Precision=0.7977`、`Context Recall=0.9333`。

---

### Round 6：Query 去主体（`core_question` 分路对齐 + 取消本地 Doc 前缀）—— 消除“集体抬分”副作用

- **发现什么问题**：
  - Round 5 给本地切片强加 `产品：{item_name}\n` 前缀虽然解决了“本设备”代词失配，但也把同产品下所有无关切片的精排分集体抬高，导致 Q1/Q4/Q5 本地路打满 5 条配额、Precision 反被次优块稀释；同时 2a 检索依赖脆弱的品牌正则，容易留残片。
- **做了什么修改**：
  - `rewritten_query_and_itemnames.prompt` & `node_item_name_confirm.py`：入口 LLM 同轮顺手多输出去主体后的纯净意图问题 `core_question`，并辅以确定性二次剥离兜底（防止小模型在长句中漏去主体名）。
  - `node_search_embedding.py` & `node_rerank.py`：单主体时 2a 检索与本地 `milvus` 路 Rerank **取消 Doc 侧 `产品：{item_name}\n` 前缀**，改用 `core_question` 打分；`web` 路与多主体对比仍保持完整 `rewritten_query`。
- **为什么要这么改**：
  - Milvus 已通过硬过滤锁定唯一产品，在 **Query 侧做减法**（而非 Doc 侧做加法）既能消除实体代词失配，又不会给同库无关切片任何字面红利，让断崖截断真正发挥威力。
- **指标变化**：
  - 5/5 题本地路不再打满 5 条，无关块直接掉至 `0.0001~0.0067` 被精准截断；
  - `Context Precision` 从 `0.7977` 跃升至 **`0.8722`**（+0.0745），`Answer Relevancy` 升至 **`0.8314`**，`Answer Correctness` 升至 **`0.5691`**。

---

### Round 7：Small-to-Big 父子索引 + 图片占位符清洗 —— 解耦检索/生成粒度并揪出评测集脏标注

- **发现什么问题**：
  1. 600 字单粒度切分在多条款安全手册上仍存在语义稀释，但盲目全局缩小切片又会切碎连续操作步骤与参数表，伤害生成上下文完整性；
  2. R6 日志暴露 `glm-4-flash` 在无图场景照抄 `answer_out.prompt` 里的 `<图片URL1>` 占位符，拉低 `Faithfulness`（`0.9270`）。
- **做了什么修改**：
  - **Small-to-Big 父子索引**：新建 `utils/clients/mongo_parent_chunk_utils.py`，改造 `node_document_split.py`（扣除图片 URL 算纯文本字数、保护整表、生成 600~1000 字父块存 MongoDB `kb_parent_chunks` + 150~250 字细粒度条款子块存 Milvus 并绑定 `parent_chunk_id`）；`node_rerank.py` 对子块打分后先按 `parent_chunk_id` 去重归并（取 `max` 分）→ 分路断崖（本地上限 3 父块）→ 批量回填父块完整原文。
  - **图片占位符确定性清洗**：收紧 `answer_out.prompt` 并在 `node_answer_output.py` 新增 `clean_answer_image_block()`，无真实图片时确定性移除 `【图片】` 区块与占位符。
- **为什么要这么改**：
  - 把“小粒度高信噪比检索”与“大粒度完整上下文生成”彻底解耦，通过 `parent_chunk_id` 聚合去重做到零重复、token 可控，对不同形态文档泛化性更强。
- **指标变化与意外发现（Bad Case 穿透）**：
  - **3 项指标再破历史天花板**：`Faithfulness` 达成 **5/5 全满分 `1.0000`**，`Context Precision` 升至 **`0.9222`**（Q1/Q2/Q3 全满分），`Answer Correctness` 暴涨 **+0.1683** 达 **`0.7374`**，5 题全量 RAG 推理耗时由 142s 降至 **83.7s**。
  - **揪出 Q4 Recall 卡 `0.6667` 的真正元凶**：上线父子索引后 Q4 Recall 依然是 `0.6667`，穿透日志与原文后发现目标温湿度条款早已 100% 召回，真正原因是 `eval/qa.csv` 中 Q4 的 `ground_truth` 混入了一条无关的“勿让出纸盒打开防跌落”脏标注。修正标注的同时，鉴于父子索引带来的显著全局指标提升与架构泛化优势，决定正式保留该方案。

---

## 3. 反思与可复用方法论沉淀

### 3.1 排查 RAG 必须先建“阶段级可观测性”，且必须同时记录“淘汰切片”
- 端到端评测分数只能告诉你“不好”，永远不会告诉你“哪里不好”。
- 本次几乎所有关键转折点（Round 2 发现网页团灭本地、Round 4 发现 Q3 网页运气假繁荣、Round 5 定位 `0.0680`/`0.0409` 代词失配）全部来自 **阶段日志中的“保留集 + 淘汰集”对照**。没有阶段日志，很容易误以为是 Embedding 模型不够强而盲目换模型。

### 3.2 警惕端到端指标的“假繁荣”，必须穿透到来源维度核查
- Round 4 中 Q3 的 `Context Recall` 从 `0.0000` 飙到 `1.0000`，如果只看 CSV 汇总表，很容易误判“放宽到 10 已经解决了 Q3”。
- 但下钻阶段 4b 日志后发现：Q3 的本地目标块 `## 设备_2` 依然被断崖淘汰了，当次 `Recall=1.0` 只是联网搜索碰巧抓到一篇含相关条款的网页——这种“靠外网运气撑起来的分数”在线上极不稳定，必须通过统计最终入 LLM 的 `milvus/web` 来源占比来识别并根治。

### 3.3 理性解读 Ragas 指标局限（以 Q5 `Answer Correctness` 为例）
- R5 中 Q5 的 `Answer Correctness` 从 `0.9203` 降到 `0.3902`，但人工核查答案发现：
  - `ground_truth` 只有 1 句：`设备通过AC 220V-240V 50/60Hz供电`；
  - R5 回答不仅完全命中该规格，还准确补充了功耗与 4 条安全手册里的电源注意事项（`Faithfulness=1.0000`、`Context Recall=1.0000`）。
- **启示**：Ragas 的 `Answer Correctness` 基于事实陈述 F1，对超出简短 `ground_truth` 的正确补充信息会按 False Positive 扣分。评估时不能机械唯单一分数论，需结合 `Faithfulness`、`Context Recall` 与人工抽查综合判断，必要时同步完善评测集 `ground_truth` 的信息完整度。

### 3.4 警惕“用 LLM 改写检索原文”的隐形副作用
- 在 Rerank 前用 LLM 按用户问题压缩/改写长文档，看似解决了 512 token 截断问题，实则会**把无关网页“润色”成高度贴合问句的摘要**，严重破坏 Cross-Encoder 的打分公平性，同时引入几十秒的串行延迟。
- 原则上：**精排阶段只应对原文做无损切分（如滑窗 max-pooling）或补充结构化元数据（如 `产品：{item_name}`），不要让 LLM 改写候选文档内容。**

### 3.5 跨源异构文档不要混池一刀切
- 私有知识库（安全手册、长表格、多条款列表）与公网网页（单主题科普、评测软文）在信息密度、字面匹配度上存在天然分布差异。
- 多源融合精排应坚持 **“同源内比优劣、异源间控配额”**：先用分路断崖各自去噪，再按业务优先级（私有知识库为主、联网搜索高门槛补充）合并进入生成阶段。

### 3.6 指标卡瓶颈时，必须同时审视评测集本身（Golden Dataset Hygiene）
- Round 7 中 Q4 Recall 长期锁定在 `0.6667`，并非检索器漏召回，而是 `ground_truth` 混入了与问题无关的跨章节脏标注。
- 每次迭代遇到“无论怎么优化都纹丝不动的 Bad Case”，务必同步核查 `question / ground_truth / contexts` 三者对齐关系，避免对着脏标签过度调参。
