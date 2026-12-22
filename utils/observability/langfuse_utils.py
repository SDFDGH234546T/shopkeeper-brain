"""Langfuse v3 可观测性统一封装（支持云端与自托管零代码切换）。

通过 .env 控制：
- LANGFUSE_ENABLED=true/false
- LANGFUSE_PUBLIC_KEY
- LANGFUSE_SECRET_KEY
- LANGFUSE_BASE_URL（云端如 https://us.cloud.langfuse.com，私有化如 http://127.0.0.1:3000）

未开启或连接/认证异常时自动降级，绝不阻塞主业务链路。
"""

import os
from contextlib import contextmanager
from typing import Any, Iterator

from dotenv import load_dotenv

from common.logging.logger import logger

load_dotenv()

_initialized: bool = False
_enabled_ready: bool = False
_public_key: str = ""


def _is_enabled() -> bool:
    return os.getenv("LANGFUSE_ENABLED", "false").strip().lower() in {"1", "true", "yes", "on"}


def _ensure_initialized() -> bool:
    """懒加载初始化 Langfuse 客户端，失败时静默降级。"""
    global _initialized, _enabled_ready, _public_key
    if _initialized:
        return _enabled_ready

    _initialized = True
    if not _is_enabled():
        _enabled_ready = False
        return False

    pub = (os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip().strip('"').strip("'")
    sec = (os.getenv("LANGFUSE_SECRET_KEY") or "").strip().strip('"').strip("'")
    url = (os.getenv("LANGFUSE_BASE_URL") or "").strip().strip('"').strip("'")

    if not pub or not sec or not url:
        logger.warning("[Langfuse] LANGFUSE_ENABLED=true 但缺少 KEY/BASE_URL，已自动降级关闭")
        _enabled_ready = False
        return False

    try:
        from langfuse import Langfuse

        Langfuse(public_key=pub, secret_key=sec, base_url=url)
        _public_key = pub
        _enabled_ready = True
        logger.info(f"[Langfuse] 已启用可观测性追踪：base_url={url}")
    except Exception as e:
        logger.warning(f"[Langfuse] 初始化失败，已自动降级关闭：{e}")
        _enabled_ready = False

    return _enabled_ready


def get_langfuse_config() -> dict[str, Any]:
    """返回可直接传给 LangGraph invoke/stream 的 config 字典。"""
    if not _ensure_initialized():
        return {}
    try:
        from langfuse.langchain import CallbackHandler

        return {"callbacks": [CallbackHandler(public_key=_public_key)]}
    except Exception as e:
        logger.warning(f"[Langfuse] 创建 CallbackHandler 失败，已降级为空配置：{e}")
        return {}


@contextmanager
def langfuse_trace_context(
    trace_name: str,
    session_id: str | None = None,
    tags: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """
    统一追踪上下文管理器：
    - 进入时设置 trace_name / session_id / tags，并 yield 可传给 LangGraph 的 config；
    - 退出时自动 flush，确保短生命周期脚本（如 eval.py）不会丢 Trace。
    """
    if not _ensure_initialized():
        yield {}
        return

    config = get_langfuse_config()
    if not config:
        yield {}
        return

    try:
        from langfuse import propagate_attributes

        attrs: dict[str, Any] = {"trace_name": trace_name}
        if session_id:
            attrs["session_id"] = str(session_id)
        if tags:
            attrs["tags"] = tags
        cm = propagate_attributes(**attrs)
    except Exception as e:
        logger.warning(f"[Langfuse] 构造 propagate_attributes 异常，降级为无追踪执行：{e}")
        cm = None

    try:
        if cm is not None:
            with cm:
                yield config
        else:
            yield {}
    finally:
        flush_langfuse()


def flush_langfuse() -> None:
    """将缓存的观测事件刷出至 Langfuse 服务端。"""
    if not _enabled_ready:
        return
    try:
        from langfuse import get_client

        get_client(public_key=_public_key).flush()
    except Exception as e:
        logger.warning(f"[Langfuse] flush 异常：{e}")


def check_langfuse_auth() -> tuple[bool, str]:
    """显式检查 Langfuse 连通性与密钥认证状态（供诊断脚本调用）。"""
    if not _ensure_initialized():
        return False, "Langfuse 未启用或初始化失败"
    try:
        from langfuse import get_client

        ok = bool(get_client(public_key=_public_key).auth_check())
        return ok, ("认证成功" if ok else "auth_check 返回 False（请检查 PUBLIC_KEY / SECRET_KEY 与区域 BASE_URL）")
    except Exception as e:
        return False, f"认证请求异常：{e}"
