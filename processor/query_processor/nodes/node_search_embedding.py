import re
import sys

from common.config.milvus_config import milvus_config
from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_running_task, add_done_task
from utils.lm.embedding_utils import generate_embeddings
from utils.clients.milvus_utils import create_hybrid_search_requests, hybrid_search, get_milvus_client
from common.logging.logger import logger, node_log, step_log, log_stage_chunks
from dotenv import load_dotenv, find_dotenv


def _build_flexible_pattern(phrase: str) -> str:
    """将主体短语转为允许词间任意空格、忽略大小写的正则片段。"""
    parts = [re.escape(p) for p in re.split(r"\s+", phrase.strip()) if p]
    if not parts:
        return ""
    # 允许字母/数字/中文边界处存在可选空白，例如 "HAK 180烫金机" 也能匹配 "hak180烫金机"
    joined = r"\s*".join(parts)
    joined = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", r"\\s*", joined)
    return joined


def strip_item_names_from_query(query: str, item_names: list[str]) -> str:
    """
    仅用于 2a 普通向量检索的查询净化（不修改 state['rewritten_query']）：
    由于 Milvus 已通过 `item_name in [...]` 精确过滤主体，单主体检索时移除 query 中冗余的
    主体名称/前缀（如 `hak180烫金机：`、`Brother HAK 180烫金机`），避免高频产品词干扰
    BGE-M3 稀疏与稠密打分。多主体对比或净化后过短时自动回退原 query。
    """
    if not query or not item_names or len(item_names) != 1:
        return query

    raw_query = query.strip()
    item_name = (item_names[0] or "").strip()
    if not item_name:
        return raw_query

    cleaned = raw_query

    # 1. 处理 "产品前缀：具体问题" / "产品前缀: 具体问题" 格式
    prefix_match = re.match(r"^([^：:]{1,40})[：:]\s*(.+)$", cleaned)
    if prefix_match:
        prefix, rest = prefix_match.group(1), prefix_match.group(2)
        norm_prefix = re.sub(r"\s+", "", prefix).lower()
        norm_item = re.sub(r"\s+", "", item_name).lower()
        # 前缀与 item_name 存在包含关系或共享关键型号/词干时剥离前缀
        prefix_tokens = re.findall(r"[a-z]+\d+|\d+[a-z]+|[a-z]{2,}|[\u4e00-\u9fff]{2,}", norm_prefix)
        has_overlap = (
            (norm_prefix and norm_prefix in norm_item)
            or (norm_item and norm_item in norm_prefix)
            or any(tok in norm_item for tok in prefix_tokens)
        )
        if has_overlap and rest.strip():
            cleaned = rest.strip()

    # 2. 构造主体名及其常见去品牌后缀变体（按长度降序匹配，避免残片）
    candidates: list[str] = [item_name]
    tokens = [t for t in re.split(r"\s+", item_name) if t]
    if len(tokens) >= 2:
        # 去掉首段品牌词，如 "Brother HAK 180烫金机" -> "HAK 180烫金机"
        candidates.append(" ".join(tokens[1:]))
    # 去掉中英文紧邻的中文品牌前缀，如 "兄弟HAK 180烫金机" -> "HAK 180烫金机"
    no_cn_brand = re.sub(r"^[\u4e00-\u9fff]{1,6}(?=[A-Za-z0-9])", "", item_name).strip()
    if no_cn_brand and no_cn_brand != item_name:
        candidates.append(no_cn_brand)
    # 去掉空格的紧凑形式
    for base in list(candidates):
        compact = re.sub(r"\s+", "", base)
        if compact and compact != base:
            candidates.append(compact)
    # 提取独立型号段（如 "HAK 180" / "Mate60"），兜底未带品类的提法
    for model_seg in re.findall(r"[A-Za-z]+\s*\d+[A-Za-z0-9\-]*", item_name):
        candidates.append(model_seg.strip())
        candidates.append(re.sub(r"\s+", "", model_seg))

    seen: set[str] = set()
    unique_candidates: list[str] = []
    for cand in sorted(candidates, key=len, reverse=True):
        key = cand.lower()
        if len(cand) >= 2 and key not in seen:
            seen.add(key)
            unique_candidates.append(cand)

    for cand in unique_candidates:
        pattern = _build_flexible_pattern(cand)
        if pattern:
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

    # 3. 清理残留开头连接词/标点与多余空白
    cleaned = re.sub(r"^[\s：:，,、\-—]+", "", cleaned)
    cleaned = re.sub(r"^(?:的|这款|该款|这台|该台|这个|该)\s*", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    # 4. 安全兜底：有效非标点字符少于 4 个时回退原 query
    effective_chars = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", cleaned)
    if len(effective_chars) < 4:
        return raw_query
    return cleaned


@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state: QueryGraphState):
    # 1. 获取数据
    item_names: list[str] = state.get("item_names", [])
    rewritten_query: str = state.get("rewritten_query")
    core_question: str = (state.get("core_question") or "").strip()

    # 2. 参数校验：空则打警告，返回空，Graph继续往下跑
    if (not item_names) or (not rewritten_query):
        logger.warning(f"item_names或者rewritten_query为空，item_names={item_names}, rewritten_query={rewritten_query}")
        raise ValueError(f"item_names或者rewritten_query为空,业务无法继续,提前终止!")
    return item_names, rewritten_query, core_question
    
    
load_dotenv(find_dotenv())


@step_log("step_2_select_chunks_in_milvus")
def step_2_select_chunks_in_milvus(item_names: list[str], rewritten_query: str, core_question: str = ""):
    """向量检索，返回milvus原始检索结果"""
    # 0. 选择检索词：单主体优先使用 LLM 提炼的 core_question，缺失时降级走正则剥离
    if len(item_names) == 1:
        effective_core = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]", core_question or "")
        if len(effective_core) >= 4:
            search_query = core_question.strip()
            logger.info(f"[2a查询净化] 使用 core_question: {search_query} (原rewritten_query={rewritten_query})")
        else:
            search_query = strip_item_names_from_query(rewritten_query, item_names)
            if search_query != rewritten_query:
                logger.info(f"[2a查询净化-正则降级] 原query={rewritten_query} -> 检索query={search_query}")
    else:
        search_query = rewritten_query

    # 1. 生成稠密、稀疏向量 BGE-M3（查询侧使用 encode_queries）
    embeddings = generate_embeddings([search_query], is_query=True)
    dense_vec = embeddings.get("dense")[0]
    sparse_vec = embeddings.get("sparse")[0]

    # 2. 构造Milvus过滤表达式
    expr = f"item_name in {item_names}"
    logger.info(f"milvus filter expr: {expr}")

    # 3. 构建混合检索请求（Small-to-Big 子块粒度更细，适当放宽候选窗口至 15）
    reqs = create_hybrid_search_requests(
        dense_vector=dense_vec,
        sparse_vector=sparse_vec,
        expr=expr,
        limit=15
    )

    # 4. 读取集合名环境变量
    collection_name = milvus_config.chunks_collection

    # 5. 获取milvus客户端执行检索
    client = get_milvus_client()
    response = hybrid_search(
        client=client,
        collection_name=collection_name,
        reqs=reqs,
        ranker_weights=(0.5, 0.5),
        limit=15,
        norm_score=True,
        output_fields=[
            "chunk_id",
            "file_title",
            "item_name",
            "title",
            "parent_title",
            "parent_chunk_id",
            "part",
            "content"
        ]
    )

    if not response:
        return []
    return response[0]


@step_log("step_3_after_deal_milvus_result")
def step_3_after_deal_milvus_result(real_response):
    embedding_chunks:list[dict] = []

    if real_response:
        for item in real_response:
            chunk = item.get("entity")
            chunk["score"] = item.get("distance")
            chunk["type"] = "milvus"
            embedding_chunks.append(chunk)
    logger.info(f"完成了问题向量检索!检索的数量:{len(embedding_chunks)}")
    return embedding_chunks


@node_log("node_search_embedding")
def node_search_embedding(state:QueryGraphState):
    """
    节点功能：进行向量内容检索
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))

    item_names, rewritten_query, core_question = step_1_validate_and_get_data(state)
    # 2. 向量数据库混合检索（单路异常时降级返回空列表，交由 HyDE/Web 兜底）
    embedding_chunks: list[dict] = []
    try:
        real_response: list[dict] = step_2_select_chunks_in_milvus(item_names, rewritten_query, core_question)
        embedding_chunks = step_3_after_deal_milvus_result(real_response)
    except Exception as e:
        logger.warning(
            f"[阶段2a-普通向量降级] trace_id={state.get('session_id', '-')} | 检索异常({type(e).__name__}: {e})，降级为空列表"
        )
    display_query = core_question if (len(item_names) == 1 and core_question) else rewritten_query
    log_stage_chunks(
        stage="阶段2a-普通向量召回(node_search_embedding)",
        chunks=embedding_chunks,
        trace_id=state.get("session_id", "-"),
        extra=f"collection={milvus_config.chunks_collection} | expr=item_name in {item_names} | query={display_query}",
    )

    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    return {
        "embedding_chunks": embedding_chunks
    }
