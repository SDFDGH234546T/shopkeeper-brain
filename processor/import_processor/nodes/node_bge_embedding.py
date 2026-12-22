import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.lm.embedding_utils import generate_embeddings
from utils.task_utils import add_done_task, add_running_task

# 向量化批次大小：每批处理 5 条切片，避免显存溢出
EMBEDDING_BATCH_SIZE = 5

# 正常文本字符白名单（用于识别并剔除 PDF/OCR 解析产生的跨语种乱码串，如 "儎⑟ഴḽ䆜..."）
_ALLOWED_CHAR_RE = re.compile(
    r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef\x20-\x7e\s"
    r"\u2010-\u2027\u2030-\u205e\u00b0-\u00ff\u00d7\u00f7\u25cb\u25cf\u25a0\u25a1]"
)


def clean_text_for_embedding(text: str) -> str:
    """
    仅用于生成向量前的文本清洗（不修改存入 Milvus 的 content 原文）：
    1. 剥离 Markdown 图片 URL，仅保留图注文字（避免路径中的产品名/哈希污染稀疏向量）
    2. 剥离 Markdown 链接 URL 及裸 HTTP/HTTPS URL
    3. 清理 PDF/OCR 产生的跨语种乱码片段
    4. 归一化多余空白字符
    """
    if not text:
        return ""

    # 1. Markdown 图片：![图注](url) -> 图注
    cleaned = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    # 2. Markdown 普通链接：[文本](http...) -> 文本，并移除裸 URL
    cleaned = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)

    # 3. 过滤含 >=2 个异常非白名单字符的 OCR 乱码词块（整块移除，避免残留伪汉字）
    cleaned_lines: list[str] = []
    for line in cleaned.splitlines():
        tokens = line.split()
        kept_tokens = []
        for token in tokens:
            abnormal_count = sum(1 for ch in token if not _ALLOWED_CHAR_RE.match(ch))
            if abnormal_count >= 2:
                continue
            kept_tokens.append(token)
        if kept_tokens:
            cleaned_lines.append(" ".join(kept_tokens))

    cleaned = "\n".join(cleaned_lines).strip()
    # 兜底：防止极端情况下被清空导致向量模型输入空串
    return cleaned if cleaned else text.strip()

@step_log('step_1_validate_get_data')
def step_1_validate_get_data(state:ImportGraphState)->list[dict[str,Any]]:
    """
         获取数据,并且校验
       :param state:
       :return:
       """
    # 1. 获取数据
    chunks: list[dict[str, Any]] = state.get("chunks")
    # 2. 数据校验
    if not chunks:
        # 核心参数错了
        md_path: str = state.get("md_path")
        md_path_obj: Path = Path(md_path)
        if md_path_obj.is_file():
            json_path_obj: Path = md_path_obj.with_name(f"{md_path_obj.stem}.json")
            if json_path_obj.is_file():
                chunks = json.loads(json_path_obj.read_text(encoding="utf-8"))
                for chunk in chunks:
                    chunk['item_name'] = state.get("item_name")
                state['chunks'] = chunks
            else:
                logger.error(f"chunks没有值,json备份文件不存在,抛出异常!")
                raise ValueError(f"chunks没有值,json备份文件不存在,抛出异常!")
        else:
            logger.error(f"chunks没有值,同时也没有读取到对应json备份数据,抛出异常!")
            raise ValueError(f"chunks没有值,同时也没有读取到对应json备份数据,抛出异常!")
    # 3. 返回结果
    return chunks

@step_log('step_2_batch_generate_vector')
def step_2_batch_generate_vector(chunks):
    """
        批量生成向量
        为什么要批量?? 提高设备的能力 | 减少通信次数
        多少为一批合适??  思考1: 嵌入式模型的窗口大小 8192 一个中文 1.3 ~ 1.4  预估 5个为一批!! 思考2: 你显卡的显存大小
       :param chunks:
       :return:
       """
    # chunks = [1 +,2,3,4,5,6  + ,7,8,9,10,11  + ,12]  1,2,3,4,5  6,7,8,9,10  11,12
    # range( [起始,终止),步长)
    for index in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        current_chunks = chunks[index:index + EMBEDDING_BATCH_SIZE]
        # 仅对送入向量模型的文本做清洗（去 URL 保留图注、清乱码、不拼 item_name 前缀），
        # chunk["content"] 原文保持不变以兼容前端图片提取。
        content_list: list[str] = [
            clean_text_for_embedding(chunk.get("content") or "")
            for chunk in current_chunks
        ]
        if index == 0 and current_chunks:
            raw_sample = current_chunks[0].get("content") or ""
            clean_sample = content_list[0]
            logger.info(
                f"[向量文本清洗示例] 清洗前={len(raw_sample)}字 -> 清洗后={len(clean_sample)}字 | "
                f"清洗后预览={clean_sample[:120].replace(chr(10), ' ')}"
            )
        result = generate_embeddings(content_list)
        sparse_list = result["sparse"]
        dense_list = result["dense"]
        for idx,chunk in enumerate(current_chunks):
            chunk["sparse_vector"] = sparse_list[idx]
            chunk["dense_vector"] = dense_list[idx]
    logger.info(f"chunks已经批量生成向量! {chunks[:2]}")




@node_log("node_bge_embedding")
def node_bge_embedding(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 向量化 (node_bge_embedding)
    为什么叫这个名字: 使用 BGE-M3 模型将文本转换为向量 (Embedding)。
    """
    # 日志和任务队列处理
    add_running_task(state['task_id'],'node_bge_embedding')
    # 1. 获取并校验参数 [如果chunks ->备份文件读取 -> item_name]
    chunks = step_1_validate_get_data(state)
    # 2. 批量给chunks的content生成向量
    step_2_batch_generate_vector(chunks)
    # 3. 更新state
    state['embeddings_content'] = chunks
    add_done_task(state['task_id'], "node_bge_embedding")
    return state
if __name__ == '__main__':
    # 加载环境变量：定位项目根目录下的.env，读取模型路径/设备等配置
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    load_dotenv(os.path.join(project_root, ".env"))

    # 构造模拟测试状态：模拟上游节点输出的chunks数据，贴合真实业务场景
    test_state = ImportGraphState({
        "task_id": "test_task_embedding_001",  # 测试任务ID
        "chunks": [  # 模拟带item_name的文本切片（上游商品名称识别节点产出）
            {
                "content": "这是一个测试文档的内容，用于验证向量化是否成功。",
                "title": "测试文档标题",
                "item_name": "测试项目",
                "file_title": "测试文件.pdf"
            },
            {
                "content": "这是第二个测试文档的内容，用于验证批量处理逻辑。",
                "title": "测试文档标题2",
                "item_name": "测试项目",
                "file_title": "测试文件.pdf"
            }
        ]
    })

    # 执行本地测试
    logger.info("=== BGE-M3向量化节点本地单元测试启动 ===")
    try:
        # 调用核心节点函数
        result_state = node_bge_embedding(test_state)
        # 提取测试结果
        result_chunks = result_state.get("chunks", [])

        # 打印测试结果统计
        logger.info(f"=== 向量化节点本地测试完成 ===")
        logger.info(f"测试任务ID：{test_state.get('task_id')}")
        logger.info(f"待处理切片数：2 | 实际处理切片数：{len(result_chunks)}")
        logger.info(f"返回的结果:{result_chunks}")


    except Exception as e:
        logger.error(f"=== 向量化节点本地测试失败 ===" f"错误原因：{str(e)}", exc_info=True)
        # 新手友好提示：给出核心排查方向
        logger.warning("排查提示：请检查BGE-M3模型路径、显存是否充足、环境变量配置是否正确")