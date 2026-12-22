import os
import sys
from dotenv import load_dotenv
from common.logging.logger import node_log, logger, step_log, log_stage_chunks
from utils.clients.mongo_parent_chunk_utils import get_parent_chunks_by_ids
from utils.lm.reranker_utils import get_reranker_model, compute_token_number, split_text_by_token_window
from utils.task_utils import add_running_task, add_done_task
from processor.query_processor.state import QueryGraphState

load_dotenv()

# -----------------------------
# Rerank / TopK 全局常量（不从 state 读取）
# -----------------------------
# 最终合并总上限（本地父块优先 + 网页补充）
RERANK_MAX_TOPK: int = 5
# 本地知识库（milvus）分路配额与兜底阈值（Small-to-Big 回溯父块后控在 3 条以内防上下文膨胀）
RERANK_MILVUS_MAX_TOPK: int = 3
RERANK_MILVUS_MIN_TOPK: int = 2
RERANK_MILVUS_MIN_SCORE: float = 0.05
# 置信度熔断拒答阈值：当本地 Top-1 低于此值且无高分联网兜底时，直接短路拒答（支持环境变量覆盖标定）
RERANK_MILVUS_REFUSAL_THRESHOLD: float = float(os.getenv("RERANK_REFUSAL_THRESHOLD", "0.08"))
# 联网搜索（web）分路配额与准入门槛（仅高分补充，防止错品类网页干扰）
RERANK_WEB_MAX_TOPK: int = 2
RERANK_WEB_MIN_SCORE: float = 0.50
# 断崖阈值（相对）
RERANK_GAP_RATIO: float = 0.25
# 断崖阈值（绝对）
RERANK_GAP_ABS: float = 0.5

RERANK_MAX_INPUT_TOKENS: int = 512  # reranker模型的上下文窗口
RERANK_WINDOW_OVERLAP_TOKENS: int = 80  # 超长文本滑窗重叠 token 数
RERANK_MAX_WINDOWS_PER_DOC: int = 8  # 单篇超长文档最多切分窗口数（兼顾召回与显存）

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state:QueryGraphState):
    # 1. 获取请求参数
    rrf_chunks = state.get("rrf_chunks") or []
    web_search_docs = state.get("web_search_docs") or []
    rewritten_query = state.get("rewritten_query")
    core_question = (state.get("core_question") or "").strip()
    item_names = state.get("item_names") or []
    # 2. 容错校验：只要本地 rrf_chunks 或联网 web_search_docs 至少有一路非空即可继续精排
    if not rewritten_query:
        logger.error("rewritten_query参数为空,业务无法继续,提前终止!")
        raise ValueError("rewritten_query参数为空,业务无法继续,提前终止!")
    if (not rrf_chunks) and (not web_search_docs):
        logger.warning("[阶段4-精排拒答] rrf_chunks与web_search_docs均为空，无可用候选上下文，将触发优雅拒答")
        return rrf_chunks, web_search_docs, rewritten_query, core_question, item_names
    if not rrf_chunks:
        logger.warning("[阶段4-精排降级] rrf_chunks 为空，仅对 web_search_docs 执行精排")
    if not web_search_docs:
        logger.warning("[阶段4-精排降级] web_search_docs 为空，仅对本地 rrf_chunks 执行精排")
    return rrf_chunks, web_search_docs, rewritten_query, core_question, item_names

@step_log("step_2_merge_rrf_and_web")
def step_2_merge_rrf_and_web(rrf_chunks, web_search_docs):
    """
      两路数据融合,统一数据结构
     :param rrf_chunks:
     :param web_search_docs:
     :return:
     """
    # 1. 定一个融合集合
    merged_list = []
    # 2. 循环rrf路
    for chunk in rrf_chunks:
        merged_list.append(
            {
                "chunk_id": chunk.get("chunk_id"),
                "parent_chunk_id": chunk.get("parent_chunk_id", ""),
                "item_name": chunk.get("item_name", ""),
                "title": chunk.get("title"),
                "text": chunk.get("content"),
                "score": 0.0,
                "type": chunk.get("type") or "milvus",
                "url": ""
            }
        )
    # 3. 循环web_search_docs
    for doc in web_search_docs:
        merged_list.append(
            {
                "chunk_id": "",
                "parent_chunk_id": "",
                "item_name": "",
                "title": doc.get("title"),
                "text": doc.get("snippet"),
                "score": 0.0,
                "type": "web",
                "url": doc.get("url")
            }
        )
    logger.info(f"完成两路{len(rrf_chunks)}:{len(web_search_docs)}数据融合,融合后的数量:{len(merged_list)}")
    return merged_list


@step_log("step_3_create_question_answer_pair")
def step_3_create_question_answer_pair(
    merged_list: list[dict],
    rewritten_query: str,
    core_question: str = "",
    item_names: list[str] | None = None,
) -> tuple[list[list[str]], list[int]]:
    """
    构造 BGE-Reranker 输入对（基于 token 滑动窗口，不调用 LLM 改写原文）：
    - 单主体本地 milvus 切片：取消 Doc 侧 `产品：{item_name}` 前缀，改用去主体后的 `core_question` 打分，
      既消除正文用“本设备”指代导致的型号失配，又避免前缀把同库无关切片集体抬分；
    - 多主体对比（或 core_question 缺失）时的本地 milvus 切片：保留 `rewritten_query` + `产品：{item_name}` 前缀以区分不同产品；
    - 联网 web 切片：始终使用带完整产品名的 `rewritten_query` 打分，防止错品类网页混入；
    - 超长文档按可用 token 窗口滑窗切分为多个原文片段，打分后按 doc_idx 取 max 分。
    """
    question_answer_pair: list[list[str]] = []
    pair_doc_indices: list[int] = []

    clean_core = (core_question or "").strip()
    use_core_for_milvus = bool(item_names and len(item_names) == 1 and clean_core)

    rewritten_token_len = compute_token_number(rewritten_query)
    core_token_len = compute_token_number(clean_core) if use_core_for_milvus else rewritten_token_len

    logger.info(
        f"[阶段4-精排Query分路] 单主体去前缀={use_core_for_milvus} "
        f"| milvus_query={clean_core if use_core_for_milvus else rewritten_query} "
        f"| web_query={rewritten_query}"
    )

    for doc_idx, chunk in enumerate(merged_list):
        answer = chunk.get("text") or ""
        chunk_type = chunk.get("type")
        item_name = (chunk.get("item_name") or "").strip()

        if chunk_type == "milvus" and use_core_for_milvus:
            query_for_doc = clean_core
            query_token_len = core_token_len
            prefix = ""
        elif chunk_type == "milvus":
            query_for_doc = rewritten_query
            query_token_len = rewritten_token_len
            prefix = f"产品：{item_name}\n" if item_name else ""
        else:
            query_for_doc = rewritten_query
            query_token_len = rewritten_token_len
            prefix = ""

        base_available_tokens = max(RERANK_MAX_INPUT_TOKENS - 4 - query_token_len, 64)
        prefix_tokens = compute_token_number(prefix) if prefix else 0
        doc_available_tokens = max(base_available_tokens - prefix_tokens, 64)
        stride_tokens = max(
            doc_available_tokens - RERANK_WINDOW_OVERLAP_TOKENS,
            doc_available_tokens // 2,
            32,
        )

        windows = split_text_by_token_window(
            content=answer,
            max_tokens=doc_available_tokens,
            stride_tokens=stride_tokens,
            max_windows=RERANK_MAX_WINDOWS_PER_DOC,
        )
        if len(windows) > 1:
            logger.info(
                f"[阶段4-精排滑窗切分] 候选#{doc_idx + 1} | type={chunk_type} "
                f"| chunk_id={chunk.get('chunk_id') or '-'} | title={chunk.get('title')} "
                f"| 原文字符={len(answer)} | 切分窗口={len(windows)}(单窗<={doc_available_tokens}tok)"
            )
        for window_text in windows:
            rerank_text = f"{prefix}{window_text}" if prefix else window_text
            question_answer_pair.append([query_for_doc, rerank_text])
            pair_doc_indices.append(doc_idx)

    return question_answer_pair, pair_doc_indices


@step_log("step_4_list_score_and_rank")
def step_4_list_score_and_rank(
    merged_list: list[dict],
    question_answer_pair: list[list[str]],
    pair_doc_indices: list[int] | None = None,
    trace_id: str = "-",
):
    """
    批量打分 + 滑窗 max-pooling 聚合 + 降序排序
    """
    if not question_answer_pair:
        return

    raw_scores = get_reranker_model().compute_score(question_answer_pair, normalize=True)
    score_list = [float(raw_scores)] if isinstance(raw_scores, (int, float)) else [float(s) for s in raw_scores]
    logger.debug(f"完成了数据打分(总窗口数={len(score_list)}):{score_list}")

    if pair_doc_indices is None:
        pair_doc_indices = list(range(len(merged_list)))

    # 同一文档切分出的多个滑窗取最高分（max-pooling）
    doc_best_scores: dict[int, float] = {}
    for score, doc_idx in zip(score_list, pair_doc_indices):
        if doc_idx not in doc_best_scores or score > doc_best_scores[doc_idx]:
            doc_best_scores[doc_idx] = score

    for doc_idx, chunk in enumerate(merged_list):
        chunk["score"] = doc_best_scores.get(doc_idx, 0.0)

    logger.debug(f"未排序之前的合并列表:{merged_list}")
    merged_list.sort(key=lambda c: c.get("score", 0.0), reverse=True)
    logger.debug(f"排序之后的合并列表:{merged_list}")
    log_stage_chunks(
        stage="阶段4a-精排打分排序后(截断前)",
        chunks=merged_list,
        trace_id=trace_id,
        extra=f"候选总数={len(merged_list)} | 滑窗打分总数={len(score_list)}",
    )


def _dynamic_cliff_filter(
    docs: list[dict],
    min_topk: int,
    max_topk: int,
    min_score: float = 0.0,
) -> tuple[list[dict], list[dict], str]:
    """
    单路动态断崖截断：
    - min_topk == 0（如 web 路）：先按 min_score 过滤，再做断崖截断，可返回空；
    - min_topk > 0（如 milvus 路）：至少保留 min(min_topk, len(docs)) 条，
      超出 min_topk 的候选同时受断崖阈值和 min_score 约束。
    """
    if not docs or max_topk <= 0:
        return [], list(docs), "无候选"

    if min_topk <= 0:
        qualified = [d for d in docs if d.get("score", 0.0) >= min_score]
        low_score_dropped = [d for d in docs if d.get("score", 0.0) < min_score]
        if not qualified:
            return [], list(docs), f"全部低于门槛({min_score})"
        eff_max = min(max_topk, len(qualified))
        top_k = eff_max
        reason = f"保留{eff_max}条(门槛>={min_score})"
        for idx in range(0, eff_max - 1):
            curr_score = qualified[idx].get("score", 0.0)
            next_score = qualified[idx + 1].get("score", 0.0)
            gap_abs = curr_score - next_score
            ratio = (gap_abs / curr_score) if curr_score > 0 else 0.0
            if gap_abs > RERANK_GAP_ABS or ratio > RERANK_GAP_RATIO:
                top_k = idx + 1
                reason = f"第{top_k}条后断崖({curr_score:.4f}->{next_score:.4f}, ratio={ratio:.4f})"
                break
        kept = qualified[:top_k]
        dropped = qualified[top_k:] + low_score_dropped
        return kept, dropped, reason

    eff_max = min(max_topk, len(docs))
    eff_min = min(min_topk, eff_max)
    top_k = eff_max
    reason = f"未触发断崖(保留{eff_max}条)"

    for idx in range(eff_min - 1, eff_max - 1):
        curr_score = docs[idx].get("score", 0.0)
        next_score = docs[idx + 1].get("score", 0.0)
        gap_abs = curr_score - next_score
        ratio = (gap_abs / curr_score) if curr_score > 0 else 0.0
        if next_score < min_score:
            top_k = idx + 1
            reason = f"第{top_k}条后低于最低分({next_score:.4f}<{min_score})"
            break
        if gap_abs > RERANK_GAP_ABS or ratio > RERANK_GAP_RATIO:
            top_k = idx + 1
            reason = f"第{top_k}条后断崖({curr_score:.4f}->{next_score:.4f}, ratio={ratio:.4f})"
            break

    return docs[:top_k], docs[top_k:], reason


def _aggregate_milvus_by_parent(milvus_docs: list[dict]) -> tuple[list[dict], list[dict]]:
    """
    Small-to-Big 父块去重聚合：
    - 输入已按 Rerank score 降序排列的本地子块；
    - 同一 parent_chunk_id 只保留得分最高的 1 条（max-pooling），其余归入 dup_dropped；
    - 兼容旧数据：若某切片无 parent_chunk_id，按 chunk_id 独立保留。
    """
    deduped: list[dict] = []
    dup_dropped: list[dict] = []
    seen_parent: dict[str, dict] = {}

    for doc in milvus_docs:
        pid = (doc.get("parent_chunk_id") or "").strip()
        if not pid:
            deduped.append(doc)
            continue
        if pid not in seen_parent:
            entry = dict(doc)
            entry["hit_children"] = 1
            seen_parent[pid] = entry
            deduped.append(entry)
        else:
            seen_parent[pid]["hit_children"] = seen_parent[pid].get("hit_children", 1) + 1
            dup_dropped.append(doc)
    return deduped, dup_dropped


def _hydrate_parent_chunks(milvus_kept: list[dict], trace_id: str = "-") -> list[dict]:
    """根据最终保留的 parent_chunk_id 批量查 MongoDB，将子块原文替换为完整父块原文。"""
    parent_ids = [
        (d.get("parent_chunk_id") or "").strip()
        for d in milvus_kept
        if (d.get("parent_chunk_id") or "").strip()
    ]
    if not parent_ids:
        return milvus_kept

    parent_map = get_parent_chunks_by_ids(parent_ids)
    hydrated_cnt = 0
    for doc in milvus_kept:
        pid = (doc.get("parent_chunk_id") or "").strip()
        parent_doc = parent_map.get(pid)
        if parent_doc and parent_doc.get("content"):
            doc["child_text"] = doc.get("text", "")
            doc["text"] = parent_doc["content"]
            if parent_doc.get("title"):
                doc["title"] = parent_doc["title"]
            if parent_doc.get("file_title"):
                doc["file_title"] = parent_doc["file_title"]
            if parent_doc.get("parent_title"):
                doc["parent_title"] = parent_doc["parent_title"]
            hydrated_cnt += 1

    logger.info(
        f"[阶段4b-父块回溯] trace_id={trace_id} | 需回溯={len(parent_ids)}条 | 成功替换父块原文={hydrated_cnt}条"
    )
    return milvus_kept


def _is_web_search_enabled(state: dict) -> bool:
    state_flag = state.get("web_search_enabled")
    if isinstance(state_flag, bool):
        return state_flag
    return os.getenv("WEB_SEARCH_ENABLED", "true").strip().lower() in ("1", "true", "yes")


def _build_refusal_answer(state: dict) -> str:
    item_names = state.get("item_names") or []
    item_desc = "「" + "、".join(item_names) + "」" if item_names else "该产品"
    if not _is_web_search_enabled(state):
        return (
            f"抱歉，当前本地知识库中未找到与{item_desc}该问题直接相关的说明。"
            "您可以尝试换个问法，或开启右上角“联网搜索”后重试。"
        )
    return (
        f"抱歉，当前知识库与联网检索均未找到与{item_desc}该问题直接相关的可靠依据，"
        "建议补充更具体的型号或问题描述后重试。"
    )


@step_log("step_5_dynamic_topk")
def step_5_dynamic_topk(merged_list, trace_id: str = "-"):
    """
    分路动态断崖截断 + Small-to-Big 父块去重回溯 + 本地优先配额合并 + Top-1 置信度熔断：
    - 先对联网路执行准入门槛过滤（>=0.50），并检查本地 Top-1 最高分；
    - 若本地 Top-1 低于 RERANK_MILVUS_REFUSAL_THRESHOLD 且无高分联网切片兜底，直接触发置信度熔断返回空列表；
    - 否则 milvus 子块按 parent_chunk_id 去重归并并做独立断崖截断 + 回填父块原文，再与联网高分切片合并。
    """
    raw_milvus_docs = [c for c in merged_list if c.get("type") != "web"]
    web_docs = [c for c in merged_list if c.get("type") == "web"]

    milvus_docs, dup_dropped = _aggregate_milvus_by_parent(raw_milvus_docs)

    web_kept, web_dropped, web_reason = _dynamic_cliff_filter(
        web_docs,
        min_topk=0,
        max_topk=RERANK_WEB_MAX_TOPK,
        min_score=RERANK_WEB_MIN_SCORE,
    )

    max_milvus_score = milvus_docs[0].get("score", 0.0) if milvus_docs else 0.0
    if max_milvus_score < RERANK_MILVUS_REFUSAL_THRESHOLD:
        if not web_kept:
            refusal_info = (
                f"置信度熔断 | max_milvus_score={max_milvus_score:.4f} < {RERANK_MILVUS_REFUSAL_THRESHOLD} "
                f"| web_kept=0/{len(web_docs)}({web_reason})"
            )
            logger.warning(f"[阶段4b-置信度熔断拒答] trace_id={trace_id} | {refusal_info}")
            log_stage_chunks(
                stage="阶段4b-精排最终保留切片(node_rerank)",
                chunks=[],
                dropped_chunks=milvus_docs + dup_dropped + web_dropped,
                trace_id=trace_id,
                extra=refusal_info,
            )
            return []
        milvus_kept = []
        milvus_dropped = milvus_docs
        milvus_reason = f"低于熔断阈值({max_milvus_score:.4f}<{RERANK_MILVUS_REFUSAL_THRESHOLD})，改由高分联网兜底"
    else:
        milvus_kept, milvus_dropped, milvus_reason = _dynamic_cliff_filter(
            milvus_docs,
            min_topk=RERANK_MILVUS_MIN_TOPK,
            max_topk=RERANK_MILVUS_MAX_TOPK,
            min_score=RERANK_MILVUS_MIN_SCORE,
        )
        milvus_kept = _hydrate_parent_chunks(milvus_kept, trace_id=trace_id)

    combined = milvus_kept + web_kept
    reranked_docs = combined[:RERANK_MAX_TOPK]
    overflow_dropped = combined[RERANK_MAX_TOPK:]
    dropped_docs = milvus_dropped + dup_dropped + web_dropped + overflow_dropped

    cliff_info = (
        f"分路截断 | milvus={len(milvus_kept)}/{len(milvus_docs)}(去重前{len(raw_milvus_docs)}子块, {milvus_reason}) "
        f"| web={len(web_kept)}/{len(web_docs)}({web_reason})"
    )
    logger.info(f"[阶段4b-分路动态截断] trace_id={trace_id} | {cliff_info}")
    log_stage_chunks(
        stage="阶段4b-精排最终保留切片(node_rerank)",
        chunks=reranked_docs,
        dropped_chunks=dropped_docs,
        trace_id=trace_id,
        extra=cliff_info,
    )
    return reranked_docs


@node_log("node_rerank")
def node_rerank(state):
    """
    节点功能：使用 Cross-Encoder 模型对 RRF 后的结果进行精确打分重排。
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # time.sleep(1)

    # 1. 获取并且校验参数 rrf_chunks / web_search_docs / rewritten_query / core_question / item_names
    rrf_chunks, web_search_docs, rewritten_query, core_question, item_names = step_1_validate_and_get_data(state)
    trace_id = state.get("session_id", "-")
    if (not rrf_chunks) and (not web_search_docs):
        state["reranked_docs"] = []
        state["answer"] = _build_refusal_answer(state)
        logger.warning(f"[阶段4-空候选短路拒答] trace_id={trace_id} | answer={state['answer']}")
        add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
        return state

    # 2. 对齐数据格式 rrf_chunks | web_search_docs
    merged_list = step_2_merge_rrf_and_web(rrf_chunks, web_search_docs)
    # 3. 构造问题+原文滑窗对（超长文本滑窗切分，单主体本地路用 core_question 去前缀）
    question_answer_pair, pair_doc_indices = step_3_create_question_answer_pair(
        merged_list,
        rewritten_query,
        core_question=core_question,
        item_names=item_names,
    )
    # 4. 批量打分、滑窗 max-pooling 聚合与排序
    step_4_list_score_and_rank(
        merged_list,
        question_answer_pair,
        pair_doc_indices=pair_doc_indices,
        trace_id=trace_id,
    )
    # 5. 进行动态内容截取（含 Top-1 置信度熔断）
    reranked_docs = step_5_dynamic_topk(merged_list, trace_id=trace_id)
    # 6. state状态修改
    state["reranked_docs"] = reranked_docs
    if not reranked_docs:
        state["answer"] = _build_refusal_answer(state)
        logger.warning(f"[阶段4-低置信度短路拒答] trace_id={trace_id} | answer={state['answer']}")
    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return state

if __name__ == "__main__":
    mock_rrf_chunks = [
        {"chunk_id": "local_1", "content": "RRF是一种倒数排名融合算法", "title": "算法介绍"},
        {"chunk_id": "local_2", "content": "BGE是一个强大的重排序模型", "title": "模型介绍"},
        {"chunk_id": "local_3", "content": "路漫漫其修远兮，吾将上下而求索", "title": "励志诗句"},
        {"chunk_id": "local_4", "content": "尚硅谷-让天下没有难学的技术", "title": "广告"}
    ]
    mock_web_docs = [
        {"title": "Rerank技术详解", "url": "http://web.com/1", "snippet": "Rerank即重排序，常用于RAG系统的第二阶段"},
    ]
    mock_state = {
        "session_id": "test_rerank_session",
        "rewritten_query": "什么是RRF和Rerank？",
        "rrf_chunks": mock_rrf_chunks,
        "web_search_docs": mock_web_docs,
        "is_stream": False,
    }
    result = node_rerank(mock_state)
    print(result)