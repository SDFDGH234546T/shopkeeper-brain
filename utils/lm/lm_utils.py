# 环境配置与依赖导入
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.exceptions import LangChainException
from typing import Optional

# 项目内部依赖
from common.config.lm_config import lm_config
from common.logging.logger import logger

# 全局缓存：键为(模型名, JSON输出模式)元组，值为ChatOpenAI实例
# 作用：避免重复初始化客户端，提升性能，统一实例管理
_llm_client_cache = {}


def get_llm_client(
    model: Optional[str] = None,
    json_mode: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> ChatOpenAI:
    """
    获取带全局缓存的LangChain ChatOpenAI客户端实例
    适配OpenAI/千问/智谱/自建vLLM等**OpenAI兼容API**，支持自定义模型、独立端点和JSON标准化输出
    核心特性：缓存机制+配置统一加载+异常精准捕获+国产/开源模型参数适配

    :param model: 模型名称，优先级：传入参数 > 配置文件lm_config.llm_model > 内置默认qwen3-32b
    :param json_mode: 是否开启JSON输出模式，开启后返回标准json_object格式（适配结构化数据解析）
    :param base_url: 可选独立API基础地址（默认回退 lm_config.base_url，用于按节点路由至 Colab/vLLM 等端点）
    :param api_key: 可选独立API密钥（默认回退 lm_config.api_key）
    :return: 初始化完成的ChatOpenAI实例（优先从全局缓存获取，未命中则新建并缓存）
    :raise ValueError: 缺失API密钥/基础地址等核心配置
    :raise Exception: 模型初始化失败（LangChain封装层异常）
    """
    # 1. 确定目标模型与端点（优先级递减，保证非空）
    target_model = model or lm_config.llm_model or "qwen3-32b"
    target_base_url = base_url or lm_config.base_url
    target_api_key = api_key or lm_config.api_key
    # 缓存键：模型名+JSON模式+端点地址，避免不同端点同名模型互相串用
    cache_key = (target_model, json_mode, target_base_url)

    # 2. 缓存命中：直接返回已初始化的实例，避免重复创建
    if cache_key in _llm_client_cache:
        logger.debug(
            f"[LLM客户端] 缓存命中，直接返回实例：模型={target_model}，JSON模式={json_mode}，端点={target_base_url}"
        )
        return _llm_client_cache[cache_key]

    # 3. 核心配置校验：拦截缺失的API关键配置，提前抛出明确异常
    if not target_api_key:
        raise ValueError("[LLM客户端] 配置缺失：请在.env中配置OPENAI_API_KEY（或LLM_ANSWER_API_KEY）")
    if not target_base_url:
        raise ValueError("[LLM客户端] 配置缺失：请在.env中配置OPENAI_BASE_URL（或LLM_ANSWER_BASE_URL）")
    logger.info(f"[LLM客户端] 开始初始化新实例：模型={target_model}，JSON模式={json_mode}，端点={target_base_url}")

    # 4. 配置参数组装：区分「厂商/框架私有参数」和「OpenAI通用参数」
    # 按厂商/模型适配思考链开关，避免跨厂商透传不兼容参数
    base_url_lower = (target_base_url or "").lower()
    model_lower = target_model.lower()
    extra_body = None
    if "aliyuncs.com" in base_url_lower:
        extra_body = {"enable_thinking": False}  # 百炼千问：关闭思考链输出
    elif "bigmodel.cn" in base_url_lower and model_lower.startswith("glm-5"):
        extra_body = {"reasoning_effort": "low"}  # 智谱 GLM-5 系始终思考，不能 disabled，设为 low 降开销
    elif "bigmodel.cn" in base_url_lower and any(
        model_lower.startswith(p) for p in ("glm-4.5", "glm-4.6", "glm-4.7", "glm-z1")
    ):
        extra_body = {"thinking": {"type": "disabled"}}  # 智谱 4.5+ 推理系模型：关闭思考链
    elif "qwen3" in model_lower:
        # 自建 vLLM / OpenAI 兼容端点上的 Qwen3 系列：通过 chat_template_kwargs 关闭思考链
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    # model_kwargs：OpenAI通用参数，所有兼容API均支持
    model_kwargs = {}
    if json_mode:
        # 开启JSON标准输出模式，强制模型返回可解析的json_object
        model_kwargs["response_format"] = {"type": "json_object"}
        logger.debug(f"[LLM客户端] 已开启JSON输出模式，模型将返回标准JSON结构")

    # 5. 客户端初始化：捕获LangChain封装层异常，抛出更友好的提示
    try:
        client_kwargs = dict(
            model=target_model,  # 目标模型名
            temperature=lm_config.llm_temperature or 0.1,  # 低温度保证输出确定性（0~1）
            api_key=target_api_key,  # API密钥
            base_url=target_base_url,  # API基础地址
            model_kwargs=model_kwargs,  # OpenAI通用参数
        )
        if extra_body is not None:
            client_kwargs["extra_body"] = extra_body
        llm_client = ChatOpenAI(**client_kwargs)
    except LangChainException as e:
        raise Exception(f"[LLM客户端] 模型【{target_model}】初始化失败（LangChain层）：{str(e)}") from e

    # 6. 新实例存入全局缓存，供后续调用复用
    _llm_client_cache[cache_key] = llm_client
    logger.info(f"[LLM客户端] 实例初始化成功并缓存：模型={target_model}，JSON模式={json_mode}")

    return llm_client


# 测试示例：验证客户端创建、缓存机制及日志输出
if __name__ == "__main__":
    logger.info("===== 开始执行LLM客户端工具测试 =====")
    try:
        # 测试1：默认配置（默认模型+普通模式）
        client1 = get_llm_client()
        logger.info("✅ 测试1通过：默认配置客户端创建成功")

        # 测试2：指定多模态模型（qwen-vl-plus）+ 普通模式
        client2 = get_llm_client(model="qwen-vl-plus")
        logger.info("✅ 测试2通过：指定多模态模型客户端创建成功")

        # 测试3：同一模型+模式，验证缓存命中
        client3 = get_llm_client(model="qwen-vl-plus")
        logger.info(f"✅ 测试3通过：缓存机制验证成功，client2与client3为同一实例：{client2 is client3}")

        # 测试4：开启JSON输出模式
        client4 = get_llm_client(model="qwen3-32b", json_mode=True)
        logger.info("✅ 测试4通过：JSON输出模式客户端创建成功")

    except Exception as e:
        logger.error(f"❌ LLM客户端工具测试失败：{str(e)}", exc_info=True)
    finally:
        logger.info("===== LLM客户端工具测试结束 =====")