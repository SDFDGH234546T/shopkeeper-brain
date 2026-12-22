import sys

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser

from processor.query_processor.state import QueryGraphState
from utils.task_utils import add_running_task, add_done_task
from utils.lm.embedding_utils import *
from utils.clients.milvus_utils import *
from common.logging.logger import logger, node_log, step_log, log_stage_chunks
from utils.load_prompt import load_prompt
from dotenv import load_dotenv, find_dotenv
from utils.lm.lm_utils import get_llm_client

load_dotenv(find_dotenv())

@node_log("node_search_embedding_hyde")
def node_search_embedding_hyde(state):
    """
    HyDE (Hypothetical Document Embedding) 检索节点
    核心思想：通过LLM生成假设性答案（HyDE文档），将其向量化后用于检索，以解决短查询语义稀疏问题。
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    # 1. 获取并校验参数(state) item_names = [] , rewritten_query
    item_names, rewritten_query = step_1_validate_and_get_data(state)
    # 2. 调用模型生成假设性答案并检索（单路异常时降级返回空列表，交由普通向量/Web 兜底）
    hyde_embedding_chunks: list[dict] = []
    try:
        hyde_answer = step_2_call_llm_by_rewritten_query(rewritten_query)
        real_response: list[dict] = step_3_select_chunks_in_milvus(item_names, rewritten_query, hyde_answer)
        hyde_embedding_chunks = step_4_after_deal_milvus_result(real_response)
    except Exception as e:
        logger.warning(
            f"[阶段2b-HyDE降级] trace_id={state.get('session_id', '-')} | HyDE召回异常({type(e).__name__}: {e})，降级为空列表"
        )
    log_stage_chunks(
        stage="阶段2b-HyDE假设文档召回(node_search_embedding_hyde)",
        chunks=hyde_embedding_chunks,
        trace_id=state.get("session_id", "-"),
        extra=f"collection={milvus_config.chunks_collection} | expr=item_name in {item_names} | query={rewritten_query}",
    )
    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state.get("is_stream"))
    return {
        "hyde_embedding_chunks": hyde_embedding_chunks
    }

@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state:QueryGraphState):
    # 1. 获取数据
    item_names:list[str] = state.get("item_names",[])
    rewritten_query:str  = state.get("rewritten_query")
    # 2. 参数校验
    if (not item_names) or (not rewritten_query):
        # [ for item in list if xx  else xxx -> 没有]
        # 值  if  xx else 值
        logger.error(f"item_names或者rewritten_query为空,业务无法继续,提前终止!")
        raise ValueError(f"item_names或者rewritten_query为空,业务无法继续,提前终止!")
    # 3. 返回结果
    return item_names,rewritten_query

@step_log("step_2_call_llm_by_rewritten_query")
def step_2_call_llm_by_rewritten_query(rewritten_query:str) -> str:
    """
      根据问题生成假设性答案
    :param rewritten_query:
    :return:
    """
    # 1. 获取模型客户端
    llm_client = get_llm_client()
    # 2. 拼接和加载提示词
    hyde_prompt:str = load_prompt("hyde_prompt",rewritten_query=rewritten_query)
    message = HumanMessage(
        content=hyde_prompt
    )
    # 3. 拼接调用
    chains = llm_client | StrOutputParser()
    # 4. 执行获取结果
    hyde_answer =  chains.invoke([message])
    # 5. 返回结果
    logger.info(f"基于:{rewritten_query},模型给与的假设性回答:{hyde_answer}")
    return hyde_answer



@step_log("step_3_select_chunks_in_milvus")
def step_3_select_chunks_in_milvus(item_names:list[str], rewritten_query:str,hyde_answer:str):
    """
      向量检索!
    :param item_names:
    :param rewritten_query:
    :return:
    """
    # 1. 使用bge-m3生成稠密和稀疏向量
    result =  generate_embeddings(["问题:"+rewritten_query+"\n 假设性回答:"+hyde_answer])
    dense_vector = result['dense'][0]
    sparse_vector = result['sparse'][0]
    # 2. 使用封装函数,生成annsearchrequest列表（Small-to-Big 子块候选放宽至 15）
    reqs = create_hybrid_search_requests(
        dense_vector = dense_vector,
        sparse_vector= sparse_vector,
        expr=f"item_name in {item_names}",
        limit=15
    )

    # 3. 调用混合检索函数获取结果
    response = hybrid_search(
        client=get_milvus_client(),
        collection_name=milvus_config.chunks_collection,
        reqs=reqs,
        ranker_weights=(0.5,0.5),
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
    # 4. 结果处理即可
    return response[0]

@step_log("step_4_after_deal_milvus_result")
def step_4_after_deal_milvus_result(real_response) -> list[dict]:
    """
      将milvus的结果解析成我们目标结果!
       [
        {
          chunk_id ...
          output_fields
          score: distance
          type: milvus   向量库 -> type milvus 网络检索 -> type web
        }
       ]
    :param real_response:
    :return:
    """
    embedding_chunks:list[dict] = []
    if real_response:
      # 循环处理
      for item in real_response:
          # chunk = {id:x,distance:x,entity:{x}}
          chunk = item.get("entity",{})
          embedding_chunks.append({
              "chunk_id": chunk.get("chunk_id"),  # 必须交chunk_id
              "file_title": chunk.get("file_title"),
              "item_name":chunk.get("item_name"),
              "title":chunk.get("title"),
              "parent_title":chunk.get("parent_title"),
              "parent_chunk_id":chunk.get("parent_chunk_id", ""),
              "part":chunk.get("part"),
              "content":chunk.get("content"),
              "score": item.get("distance",0.0),
              "type":"milvus"
          })
    logger.info(f"完成了问题向量检索!检索的数量:{len(embedding_chunks)}")
    return embedding_chunks
if __name__ == "__main__":
    mock_state = {
        "session_id": "test_hyde_session_001",
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤是什么？",
        "item_names": ["HAK 180 烫金机"],
        "is_stream": False,
    }
    result = node_search_embedding_hyde(mock_state)
    print(result)