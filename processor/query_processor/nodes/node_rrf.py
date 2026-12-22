import sys

from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_done_task, add_running_task
from common.logging.logger import node_log, logger, step_log, log_stage_chunks

from processor.query_processor.nodes.node_search_embedding import node_search_embedding
from processor.query_processor.nodes.node_search_embedding_hyde import node_search_embedding_hyde

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    """
    获取核心参数并做单路降级容错：
    允许 embedding_chunks 或 hyde_embedding_chunks 任一路甚至两路为空，
    避免单路异常打断整条查询链路（两路全空时交由 node_rerank 使用 web 兜底）。
    """
    embedding_chunks = state.get("embedding_chunks") or []
    hyde_embedding_chunks = state.get("hyde_embedding_chunks") or []
    if not embedding_chunks:
        logger.warning("[阶段3-RRF降级] embedding_chunks 为空，将仅使用其余非空检索路参与融合")
    if not hyde_embedding_chunks:
        logger.warning("[阶段3-RRF降级] hyde_embedding_chunks 为空，将仅使用其余非空检索路参与融合")
    return embedding_chunks, hyde_embedding_chunks

@step_log('step_2_use_rrf_rank')
def step_2_use_rrf_rank(data_list, trace_id: str = "-"):
    """
        使用rrf的权重排名
        公式 = weight *  1/k+rank
       :param data_list:
       :return:
       """
    # 记录得分[最终得分]! 做累加! 第二次获取第一次的分! 存分的时候,有一个统一的标识 chunk_id
    score_dict:dict[str,float] = {}
    chunk_dict:dict[str,dict] = {}
    source_trace: dict[str, list[str]] = {}
    route_names = ["embedding", "hyde"]
    for idx, (weight, chunks) in enumerate(data_list):
        route_name = route_names[idx] if idx < len(route_names) else f"route_{idx + 1}"
        for rank, chunk in enumerate(chunks, start=1):
            rrf_score = weight * (1 / (rank + 60))
            chunk_id = chunk.get("chunk_id")
            orig_score = chunk.get("score")
            orig_score_str = f"{float(orig_score):.4f}" if isinstance(orig_score, (int, float)) else "-"
            score_dict[chunk_id] = score_dict.get(chunk_id, 0) + rrf_score
            chunk_dict[chunk_id] = chunk
            source_trace.setdefault(chunk_id, []).append(f"{route_name}#{rank}({orig_score_str})")
    rrf_chunks: list[dict] = []
    for chunk_id, chunk in chunk_dict.items():
        # score -> milvus单路的分 => rrf融合分
        chunk['score'] = score_dict.get(chunk_id)
        rrf_chunks.append(chunk)
        # rrf_chunks进行排名
    logger.debug(f"排序之前,长度:{len(rrf_chunks)},内容: {rrf_chunks}")
    rrf_chunks.sort(key=lambda c: c.get("score", 0.0), reverse=True)
    logger.debug(f"排序之后,长度:{len(rrf_chunks)},内容: {rrf_chunks}")

    # 截取分最高的top（Small-to-Big 子块粒度更细，放宽至 15 以保留更多不同父块进入 Rerank）
    rrf_top_k = 15
    kept_chunks = rrf_chunks[:rrf_top_k]
    dropped_chunks = rrf_chunks[rrf_top_k:]
    kept_for_log = [{**c, "sources": "+".join(source_trace.get(c.get("chunk_id"), []))} for c in kept_chunks]
    dropped_for_log = [{**c, "sources": "+".join(source_trace.get(c.get("chunk_id"), []))} for c in dropped_chunks]
    log_stage_chunks(
        stage="阶段3-RRF多路融合(node_rrf)",
        chunks=kept_for_log,
        dropped_chunks=dropped_for_log,
        trace_id=trace_id,
        extra=f"融合前去重共{len(rrf_chunks)}条 -> Top{rrf_top_k}",
    )
    return kept_chunks



@node_log("node_rrf")
def node_rrf(state:QueryGraphState):
    """
       节点功能：Reciprocal Rank Fusion
       将多路召回的结果（向量、HyDE、Web）进行加权融合排序。
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))

    # 1. 获取并校验参数(state) embedding_chunks  hyde_embedding_chunks
    embedding_chunks, hyde_embedding_chunks = step_1_validate_and_get_data(state)

    data_list: list[tuple[float, list]] = [
        (0.5, embedding_chunks),
        (0.5, hyde_embedding_chunks)
    ]

    rrf_chunks = step_2_use_rrf_rank(data_list, trace_id=state.get("session_id", "-"))
    # 3. 更新state
    state['rrf_chunks'] = rrf_chunks

    add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream"))
    return state

if __name__ == "__main__":
    mock_state = {
        "session_id": "test_rrf_session",
        "is_stream": False,
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤是什么？",
        "item_names": ["HAK 180 烫金机"],
    }

    emb_res = node_search_embedding(mock_state)
    hyde_res = node_search_embedding_hyde(mock_state)
    mock_state["embedding_chunks"] = emb_res.get("embedding_chunks") or []
    mock_state["hyde_embedding_chunks"] = hyde_res.get("hyde_embedding_chunks") or []

    result = node_rrf(mock_state)
    print(result)