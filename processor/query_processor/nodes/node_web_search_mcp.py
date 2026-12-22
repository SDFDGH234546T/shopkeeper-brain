import os
import sys
import time
import asyncio
import json

from common.config.bailian_mcp_config import mcp_config
from common.config.lm_config import lm_config
from utils.task_utils import add_done_task, add_running_task
from agents.mcp import MCPServerStreamableHttp

from common.logging.logger import logger, step_log, node_log, log_stage_chunks

# 联网搜索返回条数上限（控制网页噪音与精排占比，避免挤压本地知识库切片）
WEB_SEARCH_COUNT: int = 4


@node_log("node_web_search_mcp")
def node_web_search_mcp(state):
    """
    节点功能：调用外部搜索引擎补充信息
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state["is_stream"])
    # 1.获取并校验参数(state)
    rewritten_query: str = step_1_validate_and_get_data(state)
    web_search_docs: list[dict] = []
    state_web_enabled = state.get("web_search_enabled")
    if isinstance(state_web_enabled, bool):
        web_enabled = state_web_enabled
        web_source = "请求参数"
    else:
        web_enabled = os.getenv("WEB_SEARCH_ENABLED", "true").strip().lower() in ("1", "true", "yes")
        web_source = "环境变量"
    if not web_enabled:
        logger.info(
            f"[阶段2c-联网跳过] trace_id={state.get('session_id', '-')} | "
            f"web_search_enabled=false({web_source})，执行纯本地检索"
        )
    else:
        # 2. 调用mcp服务进行工具调用（联网失败/超时时优雅降级为空列表，不阻塞本地知识库问答）
        try:
            result = asyncio.run(step_2_call_mcp_tool(rewritten_query))
            if result and getattr(result, "content", None):
                text_result: str = result.content[0].text
                web_search_docs = json.loads(text_result).get("pages", [])[:WEB_SEARCH_COUNT]
            else:
                logger.warning(f"[阶段2c-联网降级] trace_id={state.get('session_id', '-')} | MCP返回空结果，降级为0条网页")
        except Exception as e:
            logger.warning(
                f"[阶段2c-联网降级] trace_id={state.get('session_id', '-')} | 联网搜索异常({type(e).__name__}: {e})，降级为0条网页继续执行"
            )
    log_stage_chunks(
        stage="阶段2c-联网搜索召回(node_web_search_mcp)",
        chunks=web_search_docs,
        trace_id=state.get("session_id", "-"),
        extra=f"query={rewritten_query}",
    )

    add_done_task(state["session_id"], sys._getframe().f_code.co_name, state["is_stream"])
    return {
        "web_search_docs": web_search_docs
    }
@step_log("step_1_validate_and_get_data")
def step_1_validate_and_get_data(state):
    rewritten_query = state.get("rewritten_query")
    if not rewritten_query:
        logger.error(f"重写的问题为空,业务无法继续,提前终止!")
        raise ValueError(f"重写的问题为空,业务无法继续,提前终止!")
    return rewritten_query

@step_log("step_2_call_mcp_tool")
async def step_2_call_mcp_tool(rewritten_query:str):
    """
       open ai提供的技术
       uv add openai-agents open api包
       from agents.mcp import MCPServerStreamableHttp
    :param rewritten_query:
    :return:
    """
    # 1. 创建一个mcp的服务端连接对应mcp
    mcp_server = MCPServerStreamableHttp(
        name="bailian_web_search",
        params={
            "url": mcp_config.mcp_base_url,
            "headers": {"Authorization": f"Bearer {mcp_config.api_key}"},
            "timeout": 30,
        },
        cache_tools_list=True,
        max_retry_attempts=2,
        client_session_timeout_seconds=20,
    )
    # 2. 主动触发连接
    await mcp_server.connect()

    try:
        # 3. 查询所有工具信息
        list_tool = await mcp_server.list_tools()
        logger.debug(f"查询指定服务器:{mcp_config.mcp_base_url},获取工具列表:{list_tool}")
        # 4. 调用工具返回结果
        result = await mcp_server.call_tool(
            tool_name="bailian_web_search",
            arguments={
                "query": rewritten_query,
                "count": WEB_SEARCH_COUNT
            }
        )
        return result
    except Exception as e:
        logger.exception(f"连接mcp报错,错误信息:{str(e)}")
    finally:
        # 5. 释放资源
        await mcp_server.cleanup()

if __name__ == "__main__":
    test_state = {
        "session_id": "xxxx",
        "is_stream": False,
        "rewritten_query": "HAK 180 在出厂默认状态下，若想在纸张上只把烫金膜转印到顶部 50 mm–170 mm 的局部区域，应在操作面板上如何设置",
    }
    result_state = node_web_search_mcp(test_state)
    print(result_state.keys())
    print(result_state)