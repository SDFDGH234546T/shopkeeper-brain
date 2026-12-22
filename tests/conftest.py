"""离线纯函数测试的轻量依赖隔离。

仅 stub 外部重依赖与带数据库连接/模型加载副作用的模块，
确保 `pytest` 无需 GPU、Milvus、MongoDB、MinIO 或 API Key 即可直接验证真实源码逻辑。
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _noop_decorator(*args: Any, **kwargs: Any):
    def _wrap(fn):
        return fn

    return _wrap


def _make_module(name: str, **attrs: Any) -> types.ModuleType:
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _install_stubs() -> None:
    fake_logger = types.SimpleNamespace(
        debug=lambda *a, **kw: None,
        info=lambda *a, **kw: None,
        warning=lambda *a, **kw: None,
        error=lambda *a, **kw: None,
        success=lambda *a, **kw: None,
    )

    stubs: dict[str, types.ModuleType] = {
        "dotenv": _make_module("dotenv", load_dotenv=lambda *a, **kw: None, find_dotenv=lambda *a, **kw: ""),
        "common.logging.logger": _make_module(
            "common.logging.logger",
            logger=fake_logger,
            node_log=_noop_decorator,
            step_log=_noop_decorator,
            log_stage_chunks=lambda *a, **kw: None,
        ),
        "common.config.lm_config": _make_module(
            "common.config.lm_config",
            lm_config=types.SimpleNamespace(answer_model="", answer_base_url="", answer_api_key=""),
        ),
        "common.config.milvus_config": _make_module(
            "common.config.milvus_config",
            milvus_config=types.SimpleNamespace(chunks_collection="kb_chunks", item_name_collection="kb_item_names"),
        ),
        "utils.lm.lm_utils": _make_module("utils.lm.lm_utils", get_llm_client=lambda *a, **kw: None),
        "utils.lm.embedding_utils": _make_module(
            "utils.lm.embedding_utils",
            generate_embeddings=lambda *a, **kw: None,
        ),
        "utils.lm.reranker_utils": _make_module(
            "utils.lm.reranker_utils",
            get_reranker_model=lambda: None,
            compute_token_number=lambda text: len(text),
            split_text_by_token_window=lambda text, *a, **kw: [text],
        ),
        "utils.clients.milvus_utils": _make_module(
            "utils.clients.milvus_utils",
            create_hybrid_search_requests=lambda *a, **kw: [],
            hybrid_search=lambda *a, **kw: [],
            get_milvus_client=lambda: None,
        ),
        "utils.clients.mongo_history_utils": _make_module(
            "utils.clients.mongo_history_utils",
            save_chat_message=lambda *a, **kw: "",
            get_recent_messages=lambda *a, **kw: [],
        ),
        "utils.clients.mongo_parent_chunk_utils": _make_module(
            "utils.clients.mongo_parent_chunk_utils",
            get_parent_chunks_by_ids=lambda ids: {},
        ),
        "utils.task_utils": _make_module(
            "utils.task_utils",
            add_done_task=lambda *a, **kw: None,
            add_running_task=lambda *a, **kw: None,
            push_to_session=lambda *a, **kw: None,
        ),
        "utils.sse_utils": _make_module(
            "utils.sse_utils",
            SSEEvent=types.SimpleNamespace(DELTA="delta", FINAL="final", PROGRESS="progress", ERROR="error"),
        ),
        "utils.load_prompt": _make_module("utils.load_prompt", load_prompt=lambda *a, **kw: ""),
    }

    for name, mod in stubs.items():
        sys.modules.setdefault(name, mod)


_install_stubs()


def load_target_module(module_path: str) -> types.ModuleType:
    """导入目标业务模块（依赖已被轻量 stub 隔离）。"""
    return importlib.import_module(module_path)
