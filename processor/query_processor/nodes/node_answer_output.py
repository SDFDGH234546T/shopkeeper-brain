import sys
import re

from common.config.lm_config import lm_config
from common.logging.logger import node_log,logger,step_log
from utils.lm.lm_utils import get_llm_client

from processor.query_processor.state import QueryGraphState
from utils.clients.mongo_history_utils import save_chat_message, get_recent_messages
from utils.task_utils import add_done_task,add_running_task,push_to_session
from utils.sse_utils import SSEEvent

from utils.load_prompt import load_prompt


@step_log("step_1_has_answer")
def step_1_has_answer(state):
    answer = state.get("answer")
    return True if answer else False

@step_log("step_2_validate_and_get_data")
def step_2_validate_and_get_data(state:QueryGraphState):
    reranked_docs = state.get("reranked_docs")
    session_id = state.get("session_id")
    item_names = state.get("item_names")
    rewritten_query = state.get("rewritten_query")
    is_stream = state.get("is_stream",False)

    if (not reranked_docs) or (not session_id) or (not item_names) or (not rewritten_query):
        logger.error("核心参数为空,业务无法继续,提前终止!")
        raise ValueError("核心参数为空,业务无法继续,提前终止!")
    return reranked_docs,session_id,item_names,rewritten_query,is_stream


@step_log("step_3_get_history_by_session_id")
def step_3_get_history_by_session_id(session_id:str)->list[dict]:
    """
      获取当前session_id对应有效的聊天记录
    :param session_id:
    :return:
    """
    # 1.调用mongo的函数获取聊天记录
    """
      {
        _id:ObjectId(1),
        role: user / assistant
        text: user-> original_query  assistant -> answer
        rewritten_query => 重写的问题
        item_names = [] 关联的item_name 不为空!!
        image_urls = []
        ts = 时间戳...
       }
    """
    history_list:list[dict]= get_recent_messages(session_id=session_id,limit=10)
    logger.debug(f"根据:{session_id}查询到的聊天记录:{len(history_list)}")
    # 2.筛选有效的数据
    history_list = [ item for item in history_list if item.get("item_names")]
    logger.debug(f"根据:{session_id}过滤后的有效聊天记录:{len(history_list)}")
    # 3.返回聊天记录结果
    return history_list


@step_log("step_4_create_answer_prompt")
def step_4_create_answer_prompt(reranked_docs, history_message, item_names, rewritten_query):
    """
      拼接提示词
    :param reranked_docs:
    :param history:
    :param item_names:
    :param rewritten_query:
    :return:
    """
    # reranked_docs => [{ chunk_id , [  title , text , type , score ] ,url   }]
    # f"标题:xxx,数据类源:{'联网搜索' or '向量数据库'},置信度:xxx,内容:xxx
    context:str = ""
    for doc in reranked_docs:
        context += (f"标题:{doc.get('title')},数据类源:{ '联网搜索' if doc.get('type') == 'web' else '向量数据库'}, "
                    f"置信度:{doc.get('score')},内容:{doc.get('text')} \n")

    # history_text:str = ""
    if history_message:
        history_text_list: list[str] = []

        for index, history in enumerate(history_message, start=1):
            if history.get("role") == 'user':
                history_text_list.append((
                                             f"编号:{index},用户提问,原始问题:{history.get('text')},重写后的问题:{history.get('rewritten_query')},"
                                             f"关联item_name:{','.join(history.get('item_names'))}"))
            else:
                history_text_list.append((
                                             f"编号:{index},助手回答,重写问题:{history.get('rewritten_query')},回答结果:{history.get('text')[:50]},"
                                             f"关联item_name:{','.join(history.get('item_names'))}"))
        history_text = "\n".join(history_text_list)
    else:
        history_text = "没有有效的历史聊天记录!"

    # 关联主体
    item_names_str:str = ",".join(item_names)

    answer_prompt_text = load_prompt("answer_out",context=context,history=history_text,item_names=item_names_str,question=rewritten_query)
    return answer_prompt_text


@step_log("step_5_call_llm_create_answer")
def step_5_call_llm_create_answer(answer_prompt:str, is_stream:bool,session_id:str) -> str:
    """
      调用模型回答问题! -> answer  流式需要stream执行模型,每次推送delta
        is_stream = True
           流式 -> 模型 -> 一段 一段 -> push_to_session(delta)
        answer 同步 / final
    :param answer_prompt:
    :param is_stream:
    :return:
    """
    # 1.获取大语言模型对象（最终回答优先使用独立配置的 LLM_ANSWER_*，支持路由至 Colab/vLLM 等端点）
    llm_model = get_llm_client(
        model=lm_config.answer_model,
        base_url=lm_config.answer_base_url,
        api_key=lm_config.answer_api_key,
    )
    # 2.声明answer
    answer:str = ""
    # 3.根据流式状态判断执行
    if is_stream:
        stream = llm_model.stream(answer_prompt)
        for chunk in stream:
            # 1 2    3 4 5    6    7 8
            chunk_str =  chunk.content
            # 每块都要给前端返回 -> push_to_session(session_id,事件类型,数据字典) -> 队列 -> sse -> 推
            push_to_session(
                session_id=session_id,
                event=SSEEvent.DELTA,
                data={"delta":chunk_str}  #d.delta
            )
            answer += chunk_str
    else:
        # answer
        response = llm_model.invoke(answer_prompt)
        answer = response.content
    # 4.返回answer
    return answer


def clean_answer_image_block(answer: str, valid_image_urls: list[str] | None = None) -> str:
    """
    确定性清洗模型输出中的图片区块与占位符：
    - 剔除模型照抄的 `<图片URL1>` / `<图片URL2>` 等占位符；
    - 当存在 `【图片】` 区块时：若无真实可用图片 URL（或不在参考切片提取出的 valid_image_urls 中），
      直接移除整个 `【图片】` 区块；
    - 若存在有效真实图片 URL，规范化为每行一个裸 URL（去除误加的尖括号 `<...>`）并去重。
    """
    if not answer:
        return answer

    # 1. 清理散落在正文中的占位符
    cleaned = re.sub(r"<\s*图片URL\d*\s*>", "", answer)

    # 2. 检查并规范化末尾的【图片】区块
    block_pattern = re.compile(r"(?:\r?\n)*【图片】[\s\S]*$")
    match = block_pattern.search(cleaned)
    if not match:
        return cleaned.strip()

    body = cleaned[:match.start()].rstrip()
    block_text = match.group(0)
    valid_set = {u.strip() for u in (valid_image_urls or []) if isinstance(u, str) and u.strip()}

    if not valid_set:
        # 参考切片中本就没有真实图片，直接移除整个【图片】区块
        return body

    # 提取区块中的真实 http/https URL（自动去除外层尖括号、引号、中文/英文右括号）
    raw_urls = re.findall(r"https?://[^\s<>\"'）)】\]]+", block_text)
    kept_urls: list[str] = []
    seen: set[str] = set()
    for url in raw_urls:
        u = url.strip()
        if u in valid_set and u not in seen:
            seen.add(u)
            kept_urls.append(u)

    if not kept_urls:
        return body

    return f"{body}\n\n【图片】\n" + "\n".join(kept_urls)


@step_log("step_6_extract_chunk_and_url_image")
def step_6_extract_chunk_and_url_image(reranked_docs) -> list[str]:
    """
      提取我们参考内容中的图片地址
    :param reranked_docs:
    :return:
    """
    """
      reranked_docs = [{text:"文本 ![](http..) xxx  ![](http..)" , url: "xx.jpg"}]
    """
    rep = re.compile(r"\!\[.*?\]\((.*?)\)")  # 匹配md中的图片  findall  http.. http..
    # (".png", ".jpg", ".gif", ".jpeg", ".svg")
    image_urls:list[str] = []
    # 循环获取每个chunk片段
    for chunk in reranked_docs:
        # 先判断路径是不是
        url:str  = chunk.get("url")
        text = chunk.get("text")
        # 再判断内容有没有
        if url:
            if url.endswith((".png", ".jpg", ".gif", ".jpeg", ".svg")):
                image_urls.append(url)
        if text:
            image_url_list:list[str] = rep.findall(text)
            if image_url_list:
                image_urls.extend(image_url_list)
    logger.info(f"完成切片中的图片提取,提取数量:{len(image_urls)},内容:{image_urls}")
    return image_urls


def extract_sources(reranked_docs: list[dict] | None) -> list[dict]:
    """
    确定性提取最终参考来源元数据（零 LLM 开销、零幻觉）：
    - 保留文档/章节标题、来源类型（local/web）、Rerank 置信分与网页 URL；
    - 按 (type, file_title, title, url) 去重保序并生成从 1 开始的 index。
    """
    if not reranked_docs:
        return []

    sources: list[dict] = []
    seen: set[tuple[str, str, str, str]] = set()
    for doc in reranked_docs:
        if not isinstance(doc, dict):
            continue
        raw_type = str(doc.get("type") or "milvus").strip().lower()
        source_type = "web" if raw_type == "web" else "local"
        file_title = str(doc.get("file_title") or "").strip()
        title = str(doc.get("title") or doc.get("parent_title") or "").strip()
        url = str(doc.get("url") or "").strip()
        item_name = str(doc.get("item_name") or "").strip()
        dedup_key = (source_type, file_title, title, url)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        try:
            score = round(float(doc.get("score") or 0.0), 4)
        except (TypeError, ValueError):
            score = 0.0

        sources.append({
            "index": len(sources) + 1,
            "type": source_type,
            "file_title": file_title,
            "title": title,
            "item_name": item_name,
            "score": score,
            "url": url,
        })
    return sources


@step_log("step_7_save_assistant_message")
def step_7_save_assistant_message(state):
    """
      保存模型回答的聊天记录
    :param state:
    :return:
    """
    save_chat_message(
        session_id=state.get("session_id"),
        role="assistant",
        text=state.get("answer"),
        rewritten_query=state.get("rewritten_query"),
        item_names = state.get("item_names",[]),
        image_urls=state.get("image_urls",[]),
        sources=state.get("sources", []),
    )


@node_log("node_answer_output")
def node_answer_output(state):
    """
    节点功能：生成最终回答并交付给用户（支持流式/非流式）。
    """
    add_running_task(state["session_id"], sys._getframe().f_code.co_name, state["is_stream"])
    # 1. 获取和判断answer是否存在
    bool_answer = step_1_has_answer(state)
    # 2. 不存在,模型回答answer以及提取image_urls的过程
    if bool_answer:
        logger.info(
            f"[阶段5-答案输出(node_answer_output)] trace_id={state.get('session_id', '-')} "
            f"| 命中前置短路answer，直接返回: {state.get('answer')}"
        )
        state.setdefault("image_urls", [])
        state.setdefault("sources", [])
        step_7_save_assistant_message(state)
        add_done_task(state['session_id'], sys._getframe().f_code.co_name, state.get("is_stream", False))
    if not bool_answer:
        # 2.1 获取并校验参数
        reranked_docs, session_id, item_names, rewritten_query, is_stream = step_2_validate_and_get_data(state)
        milvus_cnt = sum(1 for d in reranked_docs if d.get("type") != "web")
        web_cnt = sum(1 for d in reranked_docs if d.get("type") == "web")
        # 2.2 读取有效的聊天记录
        history = step_3_get_history_by_session_id(session_id)
        logger.info(
            f"[阶段5-答案生成输入] trace_id={session_id} | item_names={item_names} | rewritten_query={rewritten_query} "
            f"| 送入LLM切片={len(reranked_docs)}条(milvus={milvus_cnt}, web={web_cnt}) | 有效历史={len(history)}条"
        )
        # 2.3 拼接提问提示词
        answer_prompt: str = step_4_create_answer_prompt(reranked_docs, history, item_names, rewritten_query)
        # 2.4 调用模型获取answer
        # 1.流式->push  2.流式|非流式 answer
        answer: str = step_5_call_llm_create_answer(answer_prompt, is_stream, session_id)
        # 2.5 提取片段中的图片image_urls 与结构化参考来源 sources
        image_urls: list[str] = step_6_extract_chunk_and_url_image(reranked_docs)
        sources: list[dict] = extract_sources(reranked_docs)
        # 2.6 确定性清理无效【图片】占位区块与尖括号 URL
        raw_answer_len = len(answer)
        answer = clean_answer_image_block(answer, image_urls)
        if len(answer) != raw_answer_len:
            logger.info(
                f"[阶段5-答案图片区块清洗] trace_id={session_id} | 清洗前={raw_answer_len}字 -> 清洗后={len(answer)}字 "
                f"| 有效切片图片数={len(image_urls)}"
            )
        # 2.7 更新state
        state['answer'] = answer
        state['image_urls'] = image_urls
        state['sources'] = sources

        # 3. 保存聊天记录(助手回答)
        step_7_save_assistant_message(state)
        add_done_task(state['session_id'], sys._getframe().f_code.co_name, state["is_stream"])
        logger.info(
            f"[阶段5-答案输出完成] trace_id={session_id} | 答案长度={len(answer)}字 | 图片数={len(image_urls)} | 来源数={len(sources)}\n"
            f"  最终答案: {answer}"
        )
    return state

if __name__ == "__main__":
    mock_reranked_docs = [
        {
            "chunk_id": "local_101",
            "type": "milvus",
            "title": "HAK 180 烫金机操作手册_v2.pdf",
            "score": 0.95,
            "text": """
            HAK 180 烫金机的操作面板位于机器正前方。
            具体的操作面板布局请参考下图：
            ![操作面板布局图](http://local-server/images/panel_view.jpg)
            """,
        }
    ]
    mock_history = [
        {"role": "user", "text": "你好，这款机器怎么用？", "rewritten_query": "HAK 180 烫金机的具体操作步骤和面板设置方法"},
    ]
    mock_state = {
        "session_id": "test_answer_session_001",
        "original_query": "HAK 180 烫金机怎么操作？",
        "rewritten_query": "HAK 180 烫金机的具体操作步骤和面板设置方法",
        "item_names": ["HAK 180 烫金机"],
        "history": mock_history,
        "reranked_docs": mock_reranked_docs,
        "is_stream": False,
        "answer": None,
    }
    result = node_answer_output(mock_state)
    print(result)