import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from common.logging.logger import logger, node_log, step_log
from processor.import_processor.state import ImportGraphState
from utils.task_utils import add_done_task, add_running_task

# ====================== 全局配置（可根据模型调整）======================
# 父块（Big，喂给 LLM 生成的完整上下文）配置（按扣除图片 URL 后的可见文本字数衡量）
CHUNK_MAX_SIZE = 1000
CHUNK_SIZE = 600
CHUNK_OVERLAP = 50
CHUNK_MIN = 400

# 子块（Small，用于 BGE-M3 向量检索与 Rerank 精排）配置
CHILD_CHUNK_SIZE = 220
CHILD_CHUNK_OVERLAP = 30
CHILD_SPLIT_MIN_VISIBLE_LEN = 260

_MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
_BARE_URL_RE = re.compile(r"https?://\S+")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*•●▪]|(?:\d+[.、）)])|(?:[（(]\d+[）)]))\s*")


def _visible_text_len(text: str) -> int:
    """计算扣除 Markdown 图片 URL 与裸链接后的可见文本长度，避免长链接扭曲切分粒度。"""
    if not text:
        return 0
    stripped = _MD_IMG_RE.sub(r"\1", text)
    stripped = _BARE_URL_RE.sub("", stripped)
    return len(stripped.strip())


def _is_table_block(text: str) -> bool:
    """判断段落是否包含 HTML/Markdown 表格。"""
    if not text:
        return False
    lower = text.lower()
    if "<table" in lower or "<tr" in lower:
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    pipe_lines = sum(1 for ln in lines if ln.startswith("|") and ln.count("|") >= 2)
    return pipe_lines >= 2


def _strip_title_prefix(content: str, title: str) -> str:
    """安全剥离 content 开头的 `{title}\\n` 前缀。"""
    prefix = f"{title}\n"
    if title and content.startswith(prefix):
        return content[len(prefix):]
    return content

@step_log('step_1_validate_get_data')
def step_1_validate_get_data(state:ImportGraphState)->tuple[str,str,str]:
    """
       获取并校验参数
    :param state:
    :return: (md_content,file_title)
    """
    # 1.获取相关的参数 md_content,file_title,md_path
    md_content:str = state['md_content']
    file_title:str = state['file_title']
    md_path:str = state['md_path']
    # 2.非空校验和空值更新
    if not md_content:
        # md_content为空,重新获取
        if not md_path or (not Path(md_path).is_file()):
            # md_path为空,或者是不存在(不是文件)
            logger.error(f"md_content内容为空,md_path也为空或者没有对应的文件,业务无法继续,提前终止!")
            raise ValueError(f"md_content内容为空,md_path也为空或者没有对应的文件,业务无法继续,提前终止!")
        md_content = Path(md_path).read_text(encoding='utf-8')
        state['md_content']=md_content
    if not file_title:
        #文件名为空
        file_title = Path(md_path).stem or 'default'
        logger.warning(f"file_title为空,给与默认值:{file_title}")
        state['file_title'] = file_title
    # 清洗和替换数据 统一不同的系统 换成 \n
    md_content = md_content.replace('\r\n', '\n').replace('\r', '\n')
    state['md_content'] = md_content
    return md_content,file_title,md_path

@step_log('step_2_split_document_by_title')
def step_2_split_document_by_title(md_content:str, file_title:str)->list[dict[str,Any]]:
    # 存储最终返回的切块列表
    chunks : list[dict[str,Any]] = []

    # 当前激活的完整嵌套标题  （例如：#标题1_##标题2）
    current_title :str|None = None

    # chunk正文缓存区  存放当前标题下的正文与代码行，不包含标题行本身
    current_content_lines:list[str] = []

    # 孤儿数据缓存区   第一个标题出现前的所有文本行
    orphan_lines:list[str] = []

    # 标记位： 记录开头累积的孤儿数据是否已经被成功合并到了首个chunk中
    has_flushed_first_chunks:bool = False

    # 状态标记  标记当前行是否处于代码块内部(```或者~~~)
    is_code:bool = False

    # 多级标题栈: 用于标记H1~H6   例如： ["H1","H2",None,"H4"]
    heading_stack:list[str] = []

    # 将md_content按行进行分割
    document_lines = md_content.splitlines()

    # 定义匹配标题的正则表达式
    title_reg = re.compile(r'^#{1,6}\s.+')

    for line in document_lines:
        #去除前后空格
        line_strip = line.strip()

        if not line_strip:
            continue

        # 判断是不是代码标记行
        if line_strip.startswith('```') or line_strip.startswith('~~~'):
            is_code = not is_code
            if not current_title:
                orphan_lines.append(line_strip)
            else:
                current_content_lines.append(line_strip)
            continue

        # 判断是否处于代码块内部
        if is_code:
            if not current_title:
                orphan_lines.append(line_strip)
            else:
                current_content_lines.append(line_strip)
            continue

        # 判断是不是标题
        if title_reg.match(line_strip):
            # 如果是标题 -- 标题的处理逻辑
            # 获取当前标题级别
            heading_level = len(line_strip) - len(line_strip.lstrip('#'))
            if current_title and len(current_content_lines) > 0:
                if not has_flushed_first_chunks and orphan_lines:
                    has_flushed_first_chunks = True
                    current_content_lines = orphan_lines + current_content_lines
                    orphan_lines = []
                full_content = f'{current_title}\n'+'\n'.join(current_content_lines)
                chunks.append({
                    'title': current_title,
                    'content': full_content,
                    'file_title': file_title
                })
                # 清空正文缓冲区
                current_content_lines = []
            # 维护多级标题栈
            while len(heading_stack)<heading_level:
                heading_stack.append(None)

            heading_stack = heading_stack[:heading_level]
            heading_stack[heading_level-1] = line_strip
            current_title = '_'.join([h for h in heading_stack if h])
            continue

        else:
            if not current_title:
                orphan_lines.append(line_strip)
            else:
                current_content_lines.append(line_strip)

    if current_title and len(current_content_lines) > 0 or (not has_flushed_first_chunks and len(orphan_lines)>0):
        if not has_flushed_first_chunks and orphan_lines:
            has_flushed_first_chunks = True
            current_content_lines = orphan_lines + current_content_lines
            orphan_lines = []
        full_content = f'{current_title}\n'+'\n'.join(current_content_lines)
        chunks.append({
            'title': current_title,
            'content': full_content,
            'file_title': file_title
        })
    elif (not current_title) and len(orphan_lines) :
        chunks.append({
            'title': file_title,
            'content': '\n'.join(orphan_lines),
            'file_title': file_title
        })
    logger.info(f"已经根据标题进行多级切块（极简稳健版），现有的块: {len(chunks)}")
    return  chunks

@step_log('_split_chunk_content')
def _split_chunk_content(chunk:dict[str,Any]):
    """
          内部函数, chunk -> sub_chunks 长 -> 短
        :param chunk:
        :return:
        """

    """
       chunk => {title = "#警告",content="行1\n行2...",file_title}
       sub_chunks_list = [{parent_title = chunk.title,title = #警告_1,part = 1,2,content="",file_title = 不变}]
    """
    sub_chunks_list: list[dict[str,Any]] =[]
    # 获取content,需要先清空原有的开始title [#警告\n->剔除->切割->添加]
    # "\n" = 1  r"\n" = 2
    content = chunk.get('content')
    title = chunk.get('title') or ''
    deal_content = _strip_title_prefix(content, title)
    prefix = title + '\n'

    # 表格块尽量保持完整，避免按字符硬切丢失表头
    if _is_table_block(deal_content):
        return [{
            'file_title': chunk.get('file_title'),
            'parent_title': title,
            'title': f"{title}_1",
            'content': content,
            'part': 1,
        }]

    spliter = RecursiveCharacterTextSplitter(
        chunk_size=max(CHUNK_SIZE - len(prefix), 200),
        chunk_overlap=CHUNK_OVERLAP,
        length_function=_visible_text_len,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "]
    )

    for index, text in enumerate(spliter.split_text(deal_content), start=1):
        sub_chunks_list.append(
            {
                'file_title': chunk.get('file_title'),
                'parent_title': title,
                'title': f"{title}_{index}",
                'content': prefix + text,
                'part': min(index, 127)
            }
        )
    return sub_chunks_list

@step_log('_merge_chunk_content')
def _merge_chunk_content(refine_chunks:list[dict[str,Any]])->list[dict[str,Any]]:
    """
         合并同一个parent_title下的小于400,合并后小于1000的块!!
         条件1: 同一parent_title  注意: 掉入None陷阱 [非空判断 and == ]
         条件2: 前一个小于400合并后小于1000   [350] <= 550  合并    [300] [400] [290] 不会合并! 因为base超过了400
       :param refine_chunks:
       :return:
       """
    merge_refine_chunks: list[dict[str,Any]] = []
    # 1. 获取base作为基准(size 和 parent_title)
    # 核心思路: 第一个base next从第二个开始
    base_chunk:dict[str,Any] = None
    # 2. 循环获取next作为合并入内容
    for next_chunk in refine_chunks:
        if base_chunk is None:
            # base_chunk为空 第一次来
            base_chunk = next_chunk
            continue
        # 3. 先判断base是否超过了400（按扣除 URL 后的可见文本长度）
        is_too_long = _visible_text_len(base_chunk.get("content")) > CHUNK_MIN
        if not is_too_long:
            # 小于等于400
            # 4. 判断同一个parent_title以及并后小于1000
            is_same_parent_title = (base_chunk.get("parent_title")
                                    and base_chunk.get("parent_title") == next_chunk.get("parent_title"))
            if is_same_parent_title:
                # 同一个父标题
                base_content: str = base_chunk.get("content")
                next_cleared_content: str = _strip_title_prefix(
                    next_chunk.get("content"), next_chunk.get("parent_title") or ""
                )
                is_merged_too_long = (
                    _visible_text_len(base_content) + _visible_text_len(next_cleared_content)
                ) > CHUNK_MAX_SIZE
                if not is_merged_too_long:
                    # 小于等于
                    # 合并
                    base_chunk['content'] = base_content + "\n" + next_cleared_content
                else:
                    # 同一个父标题,大于1000,不需要合并
                    merge_refine_chunks.append(base_chunk)
                    base_chunk = next_chunk
            else:
                # 不是同一个父标题 不需要合并
                merge_refine_chunks.append(base_chunk)
                base_chunk = next_chunk
        else:
            # base大于400 不需要合并
            merge_refine_chunks.append(base_chunk)
            base_chunk = next_chunk

        # 情况1: 同一个父标题, 合并后小于1000! 倒数第一个(next) 会合并到 倒数第二个(base) -> base没有添加到chunks..
        # 情况2: 倒数第二个base 倒数第一个next -> 不是同一个父标题,或者合并后的长度大于1000,上次合并base大于400 -> 老base->chunks next-> base ->base没有添加到chunks..
        # todo 最后一定会剩下一个base


    if base_chunk:
        merge_refine_chunks.append(base_chunk)

    logger.info(f"完成小于400的chunk的合并,合并后的数量:{len(merge_refine_chunks)}")
    return merge_refine_chunks


@step_log('step_3_refine_split_and_merge_chunks')
def step_3_refine_split_and_merge_chunks(chunks:list[dict[str,Any]])->list[dict[str,Any]]:
    """
          精细切割!!
        :param chunks:
        :return:
        """
    # 1.定义一个接收本方法返回的chunk 列表
    refine_chunks:list[dict[str,Any]] = []
    # 2.循环chunks -> chunk -> 是否超长 -> 触发切割
    for chunk in chunks:
        if _visible_text_len(chunk.get('content')) > CHUNK_SIZE:
            # 切割 chunk -> sub_chunk -> []
            refine_chunks.extend(_split_chunk_content(chunk))
        else:
            # 标题下,没超过600,不用切割
            refine_chunks.append(chunk)
    logger.info(f"chunks经过超长以后向短切割处理! 切割后的数量:{len(refine_chunks)}")
    # 3.进行切割后列表进行短合并处理
    # refine_chunks -> [没被切割过的块{title,content,file_title},超过600被切割的块 {parent_title,title,part,content,file_title}]
    # 超过600被切割的块 {parent_title,title,part,content,file_title} -> 触达400[尽量再次处理 -> 1000] 相邻合并大于600的场景!
    refine_chunks = _merge_chunk_content(refine_chunks)
    return refine_chunks

@step_log("step_4_padding_chunks_metadata")
def step_4_padding_chunks_metadata(chunks):
    """
    补充父块属性并分配确定性 parent_chunk_id（用于 Small-to-Big 父子关联）
    """
    for idx, chunk in enumerate(chunks, start=1):
        if "parent_title" not in chunk:
            chunk['parent_title'] = chunk.get("title")
        if "part" not in chunk:
            chunk['part'] = 1
        chunk['part'] = min(int(chunk['part']), 127)
        file_title = chunk.get("file_title") or "doc"
        chunk["parent_chunk_id"] = f"{file_title}::p{idx}"
    logger.info(f"完成父块元数据与 parent_chunk_id 分配，共 {len(chunks)} 个父块")


def _split_body_to_child_texts(body: str) -> list[str]:
    """
    将父块正文细切为子块文本列表（Small）：
    1. 短文本或表格块不硬拆；
    2. 列表/多条款段落按条目聚合（每组可见字数 <= CHILD_CHUNK_SIZE），避免无关条款混杂稀释；
    3. 其余长叙述段落按 RecursiveCharacterTextSplitter(220/30) 细切。
    """
    clean_body = (body or "").strip()
    if not clean_body:
        return []
    if _visible_text_len(clean_body) <= CHILD_SPLIT_MIN_VISIBLE_LEN or _is_table_block(clean_body):
        return [clean_body]

    lines = [ln.strip() for ln in clean_body.splitlines() if ln.strip()]
    list_line_cnt = sum(1 for ln in lines if _LIST_ITEM_RE.match(ln))
    # 含多条独立行/列表项的安全手册段落，优先按行/条款聚合为小粒度子块
    if len(lines) >= 3 and (list_line_cnt >= 2 or len(lines) >= 4):
        groups: list[str] = []
        buf: list[str] = []
        buf_len = 0
        for ln in lines:
            ln_len = _visible_text_len(ln)
            if buf and (buf_len + ln_len > CHILD_CHUNK_SIZE):
                groups.append("\n".join(buf))
                buf = [ln]
                buf_len = ln_len
            else:
                buf.append(ln)
                buf_len += ln_len
        if buf:
            groups.append("\n".join(buf))
        if len(groups) > 1:
            return groups

    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHILD_CHUNK_SIZE,
        chunk_overlap=CHILD_CHUNK_OVERLAP,
        length_function=_visible_text_len,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " "],
    )
    parts = [p.strip() for p in child_splitter.split_text(clean_body) if p.strip()]
    return parts or [clean_body]


@step_log("step_5_build_child_chunks")
def step_5_build_child_chunks(parent_chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """基于父块生成细粒度子块（Small），每条子块绑定 parent_chunk_id 供精排后回溯。"""
    child_chunks: list[dict[str, Any]] = []
    for parent in parent_chunks:
        parent_id = parent["parent_chunk_id"]
        parent_title = parent.get("parent_title") or parent.get("title") or ""
        base_title = parent.get("title") or parent_title
        file_title = parent.get("file_title") or ""
        body = _strip_title_prefix(parent.get("content") or "", parent_title)
        prefix = f"{parent_title}\n" if parent_title else ""

        child_texts = _split_body_to_child_texts(body)
        for child_idx, c_text in enumerate(child_texts, start=1):
            child_chunks.append(
                {
                    "parent_chunk_id": parent_id,
                    "file_title": file_title,
                    "parent_title": parent_title,
                    "title": f"{base_title}_c{child_idx}" if len(child_texts) > 1 else base_title,
                    "content": f"{prefix}{c_text}" if prefix else c_text,
                    "part": min(child_idx, 127),
                }
            )
    logger.info(
        f"[Small-to-Big切分] 父块={len(parent_chunks)}个 -> 子块={len(child_chunks)}个"
    )
    return child_chunks


@step_log("step_6_backup_chunks_json")
def step_5_backup_chunks_json(
    chunks: list[dict[str, Any]],
    md_path,
    parent_chunks: list[dict[str, Any]] | None = None,
):
    """
    进行子块与父块数据备份
    """
    md_obj = Path(md_path)
    json_path_obj: Path = md_obj.parent / f"{md_obj.stem}.json"
    json_path_obj.write_text(data=json.dumps(chunks, ensure_ascii=False, indent=4), encoding="utf-8")
    logger.info(f"完成子块 chunks 备份, 备份位置:{str(json_path_obj)}")

    if parent_chunks is not None:
        parent_json_obj: Path = md_obj.parent / f"{md_obj.stem}_parents.json"
        parent_json_obj.write_text(
            data=json.dumps(parent_chunks, ensure_ascii=False, indent=4),
            encoding="utf-8",
        )
        logger.info(f"完成父块 parent_chunks 备份, 备份位置:{str(parent_json_obj)}")

@node_log("node_document_split")
def node_document_split(state: ImportGraphState) -> ImportGraphState:
    """
    节点: 文档切分 (node_document_split)
    采用 Small-to-Big 父子切分：产出 parent_chunks（完整上下文）与 child_chunks（细粒度检索单元）。
    """

    # 1. 进行任务和日志处理
    add_running_task(state['task_id'], 'node_document_split')
    # 2. 获取并校验参数
    md_content, file_title, md_path = step_1_validate_get_data(state)
    # 3. 根据语义(标题进行内容的切割)
    raw_chunks: list[dict[str, Any]] = step_2_split_document_by_title(md_content, file_title)
    # 4. 生成父块（Big：600~1000 可见字数）
    parent_chunks: list[dict[str, Any]] = step_3_refine_split_and_merge_chunks(raw_chunks)
    # 5. 补充父块元数据与 parent_chunk_id
    step_4_padding_chunks_metadata(parent_chunks)
    # 6. 基于父块细切子块（Small：150~250 可见字数，带 parent_chunk_id）
    child_chunks: list[dict[str, Any]] = step_5_build_child_chunks(parent_chunks)
    # 7. 备份子块与父块 JSON
    step_5_backup_chunks_json(child_chunks, md_path, parent_chunks=parent_chunks)
    # 8. 更新 state
    state['parent_chunks'] = parent_chunks
    state['chunks'] = child_chunks
    add_done_task(state['task_id'], 'node_document_split')
    return state

if __name__ == '__main__':
    """
    单元测试：联合node_md_img（图片处理节点）进行集成测试
    测试条件：1.已配置.env（MinIO/大模型环境） 2.存在测试MD文件 3.能导入node_md_img
    测试流程：先运行图片处理→再运行文档切分，验证端到端流程
    """

    """本地测试入口：单独运行该文件时，执行MD图片处理全流程测试"""
    from utils.path_util import PROJECT_ROOT
    from processor.import_processor.nodes.node_md_img import node_md_img

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    # 测试MD文件路径（需手动将测试文件放入对应目录）
    test_md_name = os.path.join(r"output\hak180产品安全手册", "hak180产品安全手册.md")
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    # 校验测试文件是否存在
    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
    else:
        # 构造测试状态对象，模拟流程入参
        test_state = {
            "md_path": test_md_path,
            "task_id": "test_task_123456",
            "md_content": "",
            "file_title": "hak180产品安全手册",
            "local_dir":os.path.join(PROJECT_ROOT, "output"),
        }
        logger.info("开始本地测试 - MD图片处理全流程")
        # 执行核心处理流程
        result_state = node_md_img(test_state)
        logger.info(f"本地测试完成 - 处理结果状态：{result_state}")
        logger.info("\n=== 开始执行文档切分节点集成测试 ===")

        logger.info(">> 开始运行当前节点：node_document_split（文档切分）")
        final_state = node_document_split(result_state)
        final_chunks = final_state.get("chunks", [])
        logger.info(f"✅ 测试成功：最终生成{len(final_chunks)}个有效Chunk{final_chunks}")