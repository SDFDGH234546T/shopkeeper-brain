import json
from pathlib import Path
from typing import Any
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from common.config.milvus_config import milvus_config
from pymilvus import DataType

# 1. 流程状态载体：ImportGraphState为LangGraph流程的统一状态管理对象
from processor.import_processor.state import ImportGraphState
# 2. Milvus工具：获取单例Milvus客户端，实现连接复用
from utils.clients.milvus_utils import get_milvus_client
# 3. 大模型工具：获取大模型客户端，统一模型调用入口
from utils.lm.lm_utils import get_llm_client
# 4. 向量工具：BGE-M3模型实例、向量生成方法（稠密+稀疏向量）
from utils.lm.embedding_utils import generate_embeddings
# 5. 稀疏向量工具：归一化处理，保证向量长度为1，提升检索准确性
# 6. 任务工具：更新任务运行状态，用于任务监控和管理
from utils.task_utils import add_running_task,add_done_task
# 7. 日志工具：项目统一日志入口，分级输出（info/warning/error）
from common.logging.logger import logger,node_log,step_log
# 8. 提示词工具：加载本地prompt模板，实现提示词与代码解耦
from utils.load_prompt import load_prompt

# 主体识别上下文切片数：取前 K 个切片用于 LLM 识别
ITEM_NAME_CONTENT_CHUNK_K = 5
# 主体识别上下文总字符数上限：防止上下文过长导致大模型输入超限
ITEM_NAME_CONTENT_TOTAL_MAX_CHARS = 2000

@step_log("step_1_validate_abd_get_data")
def step_1_validate_abd_get_data(state)->tuple[list[dict[str,Any]],str]:
    """
    步骤1: 获取并校验参数 chunks file_title
    """
    chunks = state.get('chunks')
    file_title = state.get('file_title')

    if not chunks:
        md_path = state.get('md_path')
        md_path_obj = Path(md_path)
        if md_path_obj.is_file():
            json_path_obj:Path = md_path_obj.parent / f"{md_path_obj.stem}_chunks.json"
            if json_path_obj.is_file():
                chunks = json.loads(json_path_obj.read_text(encoding='utf-8'))
                state['chunks'] = chunks
                logger.warning("从备份文件中读取chunks")
            else:
                logger.error(f"chunks没有值,同时也没有读取到对应json备份数据,抛出异常!")
                raise ValueError(f"chunks没有值,同时也没有读取到对应json备份数据,抛出异常!")
        else:
            logger.error(f"chunks没有值,同时也没有读取到对应md_path,抛出异常!")
            raise ValueError(f"chunks没有值,同时也没有读取到对应md_path,抛出异常!")
    if not file_title:
        file_title = md_path_obj.stem or 'default_title'
        state['file_title'] = file_title
        logger.warning(f"file_title不存在,给与默认值:{file_title}")
    return chunks,file_title

@step_log("step_2_call_llm_return_item_name")
def step_2_call_llm_return_item_name(chunks, file_title)->str:
    """
        调用模型识别item_name
        :param chunks:
        :param file_title:
        :return:
        """
    # 1.获取模型客户端对象 [大语言模型]
    llm_model = get_llm_client()
    # 2.拼接模型对应的提示词 (5 / 10000)
    # file_title  context => chunks -> top5 最多不超过2000
    # context -> [{ [ parent_title ] ,title,part, [ content ] ,file_title},{}] -> 模型 -> item_name
    # 标题: parent_title , 内容: content \n
    # 标题: parent_title , 内容: content \n
    # 标题: parent_title , 内容: content \n
    content = ''
    for chunks in chunks[:ITEM_NAME_CONTENT_CHUNK_K]:
        content += f"标题: {chunks.get('parent_title')} , 内容: {chunks.get('content')} \n"
    content = content[:ITEM_NAME_CONTENT_TOTAL_MAX_CHARS]
    item_name_recognition_prompt :str = load_prompt('item_name_recognition',file_title=file_title,context=content)
    message = HumanMessage(content=item_name_recognition_prompt)
    # 3.拼接执行调用链和执行
    chains = llm_model | StrOutputParser()
    item_name = chains.invoke([message])
    # 4.判断item_name是否获取成功
    if not item_name:
        item_name = file_title
        logger.warning(f"没有识别出item_name,使用file_title赋值:{item_name}")
    # 5.返回item_name
    return item_name

@step_log("step_3_padding_item_name_to_chunks")
def step_3_padding_item_name_to_chunks(chunks, item_name):
    for chunk in chunks:
        chunk['item_name'] = item_name

@step_log("step_4_prepare_item_name_collection")
def step_4_prepare_item_name_collection():
    """
       创建item_name对应的集合的
       :return:
    """
    milvus_client = get_milvus_client()

    # 检查是否存在集合
    has_collection = milvus_client.has_collection(collection_name=milvus_config.item_name_collection)

    if has_collection:
        logger.info(f"{milvus_config.item_name_collection}已经存在,可以直接使用!")
        return
    logger.info(f"{milvus_config.item_name_collection}不存在,进行集合的创建!")
    # 1.创建schema
    schema = milvus_client.create_schema(
        auto_id=True,
        enable_dyn_field=True
    )
    # 数据类型: https://milvus.io/docs/zh/number.md  datatype = DataType -> milvus . 类型
    schema.add_field(field_name='pk', datatype=DataType.INT64, is_primary=True)
    schema.add_field(field_name='item_name', datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name='file_title', datatype=DataType.VARCHAR, max_length=512)
    schema.add_field(field_name='dense_vector', datatype=DataType.FLOAT_VECTOR,dim=1024)
    schema.add_field(field_name='sparse_vector', datatype=DataType.SPARSE_FLOAT_VECTOR)
    # 2.创建索引
    index_params = milvus_client.prepare_index_params()
    index_params.add_index(
        field_name='dense_vector',
        index_type='HNSW',
        index_params='dense_vector_index',
        params = {
            'M':64,
            'efConstruction':100
        },
        metric_type='COSINE'
    )
    #稀疏
    index_params.add_index(
        field_name='sparse_vector',
        index_type='SPARSE_INVERTED_INDEX',
        index_name='sparse_vector_index',
        params={"inverted_index_algo": "DAAT_MAXSCORE"},  # 跳过低分! 计算高分数据集!!
        metric_type='IP'
    )

    #创建集合
    milvus_client.create_collection(
        collection_name=milvus_config.item_name_collection,
        schema=schema,
        index_params=index_params
    )

@step_log("step_5_insert_item_name_data")
def step_5_insert_item_name_data(item_name, file_title):
    """
        插入数据
        :param item_name:
        :param file_title:
        :return:
        """
    # 1. 生成向量 [稠密和稀疏量]
    result = generate_embeddings([item_name])
    # result = {"dense":[[]],"sparse":[{}]}
    dense_vector = result["dense"][0]
    sparse_vector = result["sparse"][0]
    # 2. 先删除数据
    # 文档 -> 集合 -> 先删除旧的数据 -> file_title | item_name
    milvus_client = get_milvus_client()
    milvus_client.delete(
        collection_name=milvus_config.item_name_collection,
        filter=f"file_title == '{file_title}' "
    )
    # 3. 插入数据
    milvus_client.insert(
        collection_name=milvus_config.item_name_collection,
        data=[
            {
                # field_name : 值
                "item_name": item_name,
                "sparse_vector": sparse_vector,
                "file_title": file_title,
                "dense_vector": dense_vector
            }
        ]
    )

@node_log("node_item_name_recognition")
def node_item_name_recognition(state: ImportGraphState) -> ImportGraphState:
    """
       节点: 主体识别 (node_item_name_recognition) 识别文档核心描述的物品/商品名称 (Item Name)。
       """
    # 日志和任务处理
    add_running_task(state['task_id'], 'node_item_name_recognition')
    # 步骤1: 获取并校验参数 chunks file_title
    chunks,file_title = step_1_validate_abd_get_data(state)
    # 步骤2: 使用模型提取item_name(chunks file_title) -> item_name
    item_name :str = step_2_call_llm_return_item_name(chunks,file_title)
    # 步骤3: 先修改chunks（及 parent_chunks）的数据 -> item_name
    step_3_padding_item_name_to_chunks(chunks, item_name)
    parent_chunks = state.get("parent_chunks") or []
    if parent_chunks:
        step_3_padding_item_name_to_chunks(parent_chunks, item_name)
        state["parent_chunks"] = parent_chunks
    """
         创建集合的步骤:
            1. 创建schema约束
               schema = client.create_schema(
                     auto_id = True,
                     enable_dyn_field = True )
               schema.add_filed(name=,data_type...)
            2. 创建索引数据[可选]
               index_param = client.prepared_index_params()
               index_param.add_index(...)
               索引: 一种高效的有序的数据结构!提高查询效率! 最终关联主体数据! (频繁查询的添加索引)
            3. 创建集合
               client.create_collection(
                   collection_name = 集合名,
                   schema=xx
                   index_param=xxx
       """
    # 步骤4:创建存储item_name需要的集合
    step_4_prepare_item_name_collection()
    # 步骤5: 向集合存储item_name (item_name,稠密和稀疏,file_title)
    step_5_insert_item_name_data(item_name,file_title)
    # 步骤6: 更新state
    state["item_name"] = item_name
    state["chunks"] = chunks
    add_done_task(state['task_id'], 'node_item_name_recognition')
    return state
# ===================== 本地测试方法（直接运行调试，无需启动LangGraph） =====================
def test_node_item_name_recognition():
    """
    商品名称识别节点本地测试方法
    功能：模拟LangGraph流程输入，独立测试node_item_name_recognition节点全链路逻辑
    适用场景：本地开发、调试、单节点功能验证，无需启动整个LangGraph流程
    测试前准备：
        1. 确保项目环境变量配置完成（MILVUS_URL/ITEM_NAME_COLLECTION等）
        2. 确保大模型、Milvus、BGE-M3服务均可正常访问
        3. 确保prompt模板（item_name_recognition/product_recognition_system）已存在
    使用方法：
        直接运行该函数：if __name__ == "__main__": test_node_item_name_recognition()
    """
    logger.info("=== 开始执行商品名称识别节点本地测试 ===")
    try:
        # 1. 构造模拟的ImportGraphState状态（模拟上游节点产出数据）
        mock_state = ImportGraphState({
            "task_id": "test_task_123456",  # 测试任务ID
            "file_title": "华为Mate60 Pro手机使用说明书",  # 模拟文件标题
            "file_name": "华为Mate60Pro说明书.pdf",  # 模拟原始文件名（兜底用）
            "md_path":r"D:\dev\workspace\shopkeeper-brain-demo\output\hak180产品安全手册\hak180产品安全手册_new.md",
            # 模拟文本切片列表（上游切片节点产出，含title/content字段）
            "chunks": [
                {
                    "title": "产品简介",
                    "parent_title":"产品简介",
                    "content": "华为Mate60 Pro是华为公司2023年发布的旗舰智能手机，搭载麒麟9000S芯片，支持卫星通话功能，屏幕尺寸6.82英寸，分辨率2700×1224。"
                },
                {
                    "title": "拍照功能",
                    "parent_title": "拍照功能",
                    "content": "华为Mate60 Pro后置5000万像素超光变摄像头+1200万像素超广角摄像头+4800万像素长焦摄像头，支持5倍光学变焦，100倍数字变焦。"
                },
                {
                    "title": "电池参数",
                    "parent_title": "电池参数",
                    "content": "电池容量5000mAh，支持88W有线超级快充，50W无线超级快充，反向无线充电功能。"
                }
            ]
        })

        # 2. 调用商品名称识别核心节点
        result_state = node_item_name_recognition(mock_state)

        # 3. 打印测试结果（调试用）
        logger.info("=== 商品名称识别节点本地测试完成 ===")
        logger.info(f"测试任务ID：{result_state.get('task_id')}")
        logger.info(f"最终识别商品名称：{result_state.get('item_name')}")
        logger.info(f"切片数量：{len(result_state.get('chunks', []))}")
        logger.info(f"第一个切片商品名称：{result_state.get('chunks', [{}])[0].get('item_name')}")

        # # 4. 验证Milvus存储（可选）
        # milvus_client = get_milvus_client()
        # collection_name = os.environ.get("ITEM_NAME_COLLECTION")
        # if milvus_client and collection_name:
        #     milvus_client.load_collection(collection_name)
        #     # 检索测试结果
        #     item_name = result_state.get('item_name')
        #     safe_name = escape_milvus_string(item_name)
        #     res = milvus_client.query(
        #         collection_name=collection_name,
        #         filter=f'item_name=="{safe_name}"',
        #         output_fields=["file_title", "item_name"]
        #     )
        #     logger.info(f"Milvus中检索到的数据：{res}")

    except Exception as e:
        logger.error(f"商品名称识别节点本地测试失败，原因：{str(e)}", exc_info=True)


# 测试方法运行入口：直接执行该文件即可触发测试
if __name__ == "__main__":
    # 执行本地测试
    test_node_item_name_recognition()
    print('')