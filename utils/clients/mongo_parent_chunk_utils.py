"""MongoDB 父块存储工具（Small-to-Big 父子索引）。

集合：kb_parent_chunks（复用 MONGO_URL / MONGO_DB_NAME），
提供按 file_title 先删后插的幂等写入与按 parent_chunk_id 批量回溯查询。
"""

import os
from datetime import datetime
from typing import Any

from dotenv import load_dotenv
from pymongo import ASCENDING, MongoClient

from common.logging.logger import logger

load_dotenv()

PARENT_CHUNKS_COLLECTION = os.getenv("MONGO_PARENT_CHUNKS_COLLECTION", "kb_parent_chunks")

_parent_chunk_store = None


class ParentChunkMongoStore:
    """父块集合懒加载单例封装。"""

    def __init__(self) -> None:
        self.mongo_url = os.getenv("MONGO_URL")
        self.db_name = os.getenv("MONGO_DB_NAME")
        if not self.mongo_url or not self.db_name:
            raise ValueError("MONGO_URL 或 MONGO_DB_NAME 未配置，无法初始化父块存储！")

        self.client = MongoClient(self.mongo_url, serverSelectionTimeoutMS=10000)
        self.db = self.client[self.db_name]
        self.collection = self.db[PARENT_CHUNKS_COLLECTION]
        # 幂等创建索引：支持按 parent_chunk_id 批量查询与按 file_title 先删后插
        self.collection.create_index([("parent_chunk_id", ASCENDING)], unique=True)
        self.collection.create_index([("file_title", ASCENDING)])
        self.collection.create_index([("item_name", ASCENDING)])
        logger.info(
            f"[ParentChunkMongoStore] 已连接 MongoDB={self.db_name}, collection={PARENT_CHUNKS_COLLECTION}"
        )


def get_parent_chunk_store() -> ParentChunkMongoStore:
    """懒加载获取父块存储单例，避免模块导入期触发网络连接。"""
    global _parent_chunk_store
    if _parent_chunk_store is None:
        _parent_chunk_store = ParentChunkMongoStore()
    return _parent_chunk_store


def replace_parent_chunks_by_file_title(file_title: str, parent_chunks: list[dict[str, Any]]) -> int:
    """按 file_title 先删后插父块列表，保证重导文档幂等。"""
    if not file_title or not parent_chunks:
        return 0

    store = get_parent_chunk_store()
    del_res = store.collection.delete_many({"file_title": file_title})
    now = datetime.utcnow()

    docs: list[dict[str, Any]] = []
    for p in parent_chunks:
        pid = (p.get("parent_chunk_id") or "").strip()
        if not pid:
            continue
        docs.append(
            {
                "parent_chunk_id": pid,
                "file_title": p.get("file_title") or file_title,
                "item_name": p.get("item_name") or "",
                "title": p.get("title") or "",
                "parent_title": p.get("parent_title") or p.get("title") or "",
                "part": int(p.get("part") or 1),
                "content": p.get("content") or "",
                "updated_at": now,
            }
        )

    if not docs:
        return 0

    store.collection.insert_many(docs, ordered=False)
    logger.info(
        f"[父块入库] file_title={file_title} | 删除旧父块={del_res.deleted_count}条 | 写入新父块={len(docs)}条"
    )
    return len(docs)


def get_parent_chunks_by_ids(parent_chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
    """根据 parent_chunk_id 列表批量查询父块，返回 {parent_chunk_id: doc}。"""
    clean_ids = list({pid.strip() for pid in parent_chunk_ids if isinstance(pid, str) and pid.strip()})
    if not clean_ids:
        return {}

    try:
        store = get_parent_chunk_store()
        cursor = store.collection.find(
            {"parent_chunk_id": {"$in": clean_ids}},
            {"_id": 0},
        )
        return {doc["parent_chunk_id"]: doc for doc in cursor if doc.get("parent_chunk_id")}
    except Exception as e:
        logger.warning(f"[父块回溯查询失败] ids={clean_ids} | error={e}，将自动降级使用子块原文")
        return {}
