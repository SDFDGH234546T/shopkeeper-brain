"""
项目日志工具类
基于loguru实现，支持.env配置控制台/文件双输出，自动生成logs/app_年月日.log
特性：
1. 配置驱动：通过.env开关输出、修改日志级别
2. 自动路径：文件日志默认输出到 项目根/logging/app_YYYYMMDD.log
3. 自动清理：按配置保留日志，自动删除过期文件
4. 中文友好：utf-8编码，彻底解决中文乱码
5. 异步安全：开启异步入队，支持多线程/异步场景，避免日志错乱
6. 开箱即用：项目所有模块直接导入logger即可使用
7. 位置终极精准：穿透loguru内部+工具类自身，完美显示业务模块实际调用位置
"""
import sys
import inspect
import re
import shutil
from datetime import datetime, timedelta
from pathlib import Path
import os
from dotenv import load_dotenv
from loguru import logger

from utils.path_util import PROJECT_ROOT

# -------------------------- 第一步：加载.env配置文件 --------------------------
load_dotenv()

# -------------------------- 第二步：读取.env配置（带默认值，防止配置缺失） --------------------------
LOG_CONSOLE_ENABLE = os.getenv("LOG_CONSOLE_ENABLE", "True").lower() == "true"
LOG_CONSOLE_LEVEL = os.getenv("LOG_CONSOLE_LEVEL", "INFO").upper()
LOG_FILE_ENABLE = os.getenv("LOG_FILE_ENABLE", "True").lower() == "true"
LOG_FILE_LEVEL = os.getenv("LOG_FILE_LEVEL", "INFO").upper()
LOG_FILE_RETENTION = os.getenv("LOG_FILE_RETENTION", "7 days")
LOG_FILE_ROTATION = os.getenv("LOG_FILE_ROTATION", "20 MB")
# 检索切片内容日志预览最大字符数（0 表示输出完整切片内容不截断）
LOG_CHUNK_PREVIEW_CHARS = int(os.getenv("LOG_CHUNK_PREVIEW_CHARS", "300"))

# -------------------------- 第三步：定义日志路径（按日期文件夹 + 入口名_启动时间） --------------------------
LOG_DIR = PROJECT_ROOT / "logs"


def _resolve_log_entry_name() -> str:
    """推导当前进程入口名（如 eval / query_service / import_service），异常情况回退为 app。"""
    env_name = (os.getenv("LOG_APP_NAME") or "").strip()
    if env_name:
        safe = re.sub(r"[^A-Za-z0-9_\-]+", "_", env_name).strip("_")
        if safe:
            return safe

    argv0 = (sys.argv[0] if sys.argv else "").strip()
    if not argv0 or argv0 in {"-c", "-m", "-"}:
        return "app"
    stem = Path(argv0).stem.strip()
    safe_stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", stem).strip("_")
    return safe_stem or "app"


def _build_log_file_path() -> Path:
    """生成 logs/YYYYMMDD/<entry>_HHMMSS.log 路径（同秒冲突时附加 PID）。"""
    now = datetime.now()
    date_dir = LOG_DIR / now.strftime("%Y%m%d")
    entry_name = _resolve_log_entry_name()
    time_str = now.strftime("%H%M%S")
    candidate = date_dir / f"{entry_name}_{time_str}.log"
    if candidate.exists():
        candidate = date_dir / f"{entry_name}_{time_str}_{os.getpid()}.log"
    return candidate


def _cleanup_expired_date_dirs(log_root: Path, retention_expr: str) -> None:
    """清理超过保留天数的 YYYYMMDD 日期日志目录，不影响其他文件或子目录。"""
    match = re.search(r"(\d+)\s*day", str(retention_expr or ""), flags=re.IGNORECASE)
    if not match or not log_root.is_dir():
        return
    keep_days = int(match.group(1))
    cutoff_date = (datetime.now() - timedelta(days=keep_days)).date()
    for child in log_root.iterdir():
        if not child.is_dir() or not re.fullmatch(r"\d{8}", child.name):
            continue
        try:
            dir_date = datetime.strptime(child.name, "%Y%m%d").date()
            if dir_date < cutoff_date:
                shutil.rmtree(child, ignore_errors=True)
        except Exception:
            continue


LOG_FILE_PATH = _build_log_file_path()
LOG_FILE_NAME = LOG_FILE_PATH.name

# -------------------------- 第四步：定义日志格式（彩色、结构化、易读） --------------------------
LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name: <20}</cyan>:<cyan>{function: <15}</cyan>:<cyan>{line: <4}</cyan> - "
    "<level>{message}</level>"
)

# -------------------------- 第五步：初始化日志配置（核心方法） --------------------------
def init_logger():
    """
    初始化全局日志配置
    1. 移除loguru默认控制台输出（避免重复打印）
    2. 根据.env配置开启/关闭控制台输出
    3. 根据.env配置开启/关闭文件输出（自动创建 logs/YYYYMMDD 文件夹）
    4. 配置日志格式、级别、分割、保留策略
    :return: 配置完成的loguru logger实例
    """
    # 1. 移除loguru默认的控制台输出
    logger.remove()

    # 2. 配置控制台输出（若.env开启）
    if LOG_CONSOLE_ENABLE:
        logger.add(
            sink=sys.stdout,
            level=LOG_CONSOLE_LEVEL,
            format=LOG_FORMAT,
            colorize=True,
            enqueue=True
        )

    # 3. 配置文件输出（若.env开启）
    if LOG_FILE_ENABLE:
        LOG_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _cleanup_expired_date_dirs(LOG_DIR, LOG_FILE_RETENTION)
        logger.add(
            sink=LOG_FILE_PATH,
            level=LOG_FILE_LEVEL,
            format=LOG_FORMAT,
            rotation=LOG_FILE_ROTATION,
            retention=LOG_FILE_RETENTION,
            encoding="utf-8",
            enqueue=True,
            backtrace=True,
            diagnose=True
        )

    return logger

# -------------------------- 第六步：初始化并终极修正全局logger --------------------------
base_logger = init_logger()

def fix_log_position(record):
    """遍历调用栈，跳过loguru内部帧+工具类自身帧，提取业务代码实际调用位置"""
    for frame in inspect.stack():
        # 终极过滤：排除loguru内部 + 排除工具类logger.py自身，直接定位业务模块
        if (
            "_logger.py" in frame.filename
            or frame.function == "_log"
            or "logging.py" in frame.filename
            or (frame.filename.endswith("logger.py") and frame.function in {"fix_log_position", "log_stage_chunks"})
        ):
            continue
        # 更新日志字段为业务代码实际位置
        record.update(
            name=frame.filename.split("/")[-1].split("\\")[-1],
            function=frame.function,
            line=frame.lineno
        )
        break

# 应用终极修复，导出全局可用的logger
logger = base_logger.patch(fix_log_position)


from functools import wraps
import time
from typing import Any, Mapping, Sequence

def _trace_id(state) -> str:
    if isinstance(state, Mapping):
        return str(state.get("session_id") or state.get("task_id") or "-")
    return "-"


def _truncate_text(text: Any, max_chars: int) -> tuple[str, int]:
    """将切片文本规范为单行预览并返回原始字符长度。"""
    raw = "" if text is None else str(text)
    raw_len = len(raw)
    normalized = " ".join(raw.replace("\r\n", "\n").split())
    if max_chars > 0 and len(normalized) > max_chars:
        return f"{normalized[:max_chars]}...(共{raw_len}字)", raw_len
    return normalized, raw_len


def _format_single_chunk(rank: int, chunk: Any, preview_chars: int) -> str:
    """格式化单条检索切片，兼容 milvus / web / rerank 等多种结构。"""
    if not isinstance(chunk, Mapping):
        preview, raw_len = _truncate_text(chunk, preview_chars)
        return f"  [#{rank}] (len={raw_len}) {preview}"

    source_type = chunk.get("type") or ("web" if chunk.get("url") and not chunk.get("chunk_id") else "milvus")
    score = chunk.get("score")
    score_str = f"{float(score):.4f}" if isinstance(score, (int, float)) else "-"

    meta_parts = [f"type={source_type}", f"score={score_str}"]
    if chunk.get("sources"):
        meta_parts.append(f"from={chunk.get('sources')}")
    if chunk.get("chunk_id"):
        meta_parts.append(f"chunk_id={chunk.get('chunk_id')}")
    if chunk.get("item_name"):
        meta_parts.append(f"item={chunk.get('item_name')}")
    if chunk.get("file_title"):
        meta_parts.append(f"file={chunk.get('file_title')}")
    if chunk.get("parent_title"):
        meta_parts.append(f"parent={chunk.get('parent_title')}")
    if chunk.get("title"):
        meta_parts.append(f"title={chunk.get('title')}")
    if chunk.get("part") is not None and chunk.get("part") != "":
        meta_parts.append(f"part={chunk.get('part')}")
    if chunk.get("url"):
        meta_parts.append(f"url={chunk.get('url')}")

    raw_text = chunk.get("content")
    if raw_text is None:
        raw_text = chunk.get("text")
    if raw_text is None:
        raw_text = chunk.get("snippet")
    preview, raw_len = _truncate_text(raw_text, preview_chars)

    return f"  [#{rank}] {' | '.join(meta_parts)} | len={raw_len}\n      内容: {preview}"


def log_stage_chunks(
    stage: str,
    chunks: Sequence[Any],
    trace_id: str = "-",
    extra: str = "",
    dropped_chunks: Sequence[Any] | None = None,
    preview_chars: int | None = None,
) -> None:
    """
    统一打印查询各阶段检索到的切片明细，便于定位召回/融合/精排各环节问题。
    """
    max_chars = LOG_CHUNK_PREVIEW_CHARS if preview_chars is None else preview_chars
    chunk_list = list(chunks or [])
    header = f"========== [{stage}] trace_id={trace_id} | 命中/保留={len(chunk_list)}条"
    if extra:
        header += f" | {extra}"
    header += " =========="

    lines = [header]
    if not chunk_list:
        lines.append("  (空)")
    else:
        for idx, item in enumerate(chunk_list, start=1):
            lines.append(_format_single_chunk(idx, item, max_chars))

    if dropped_chunks is not None:
        dropped_list = list(dropped_chunks)
        lines.append(f"  --- [{stage}] 本阶段截断/淘汰={len(dropped_list)}条 ---")
        if not dropped_list:
            lines.append("  (无)")
        else:
            start_rank = len(chunk_list) + 1
            for offset, item in enumerate(dropped_list):
                lines.append(_format_single_chunk(start_rank + offset, item, max_chars))

    lines.append("=" * 60)
    logger.info("\n" + "\n".join(lines))

def node_log(node_name: str):
    def deco(func):
        @wraps(func)
        def wrapper(state, *args, **kwargs):
            trace_id = _trace_id(state)
            start_ts = time.time()
            logger.info(f"[{node_name}] 节点开始，追踪ID={trace_id}")
            try:
                result = func(state, *args, **kwargs)
                cost_ms = int((time.time() - start_ts) * 1000)
                logger.info(f"[{node_name}] 节点完成，追踪ID={trace_id}，耗时={cost_ms}ms")
                return result
            except Exception:
                logger.exception(f"[{node_name}] 节点异常，追踪ID={trace_id}")
                raise
        return wrapper
    return deco

def step_log(step_name: str):
    """
    步骤日志装饰器：
    - 自动打印 步骤开始 / 步骤完成 / 步骤异常（含堆栈）
    - 不吞异常，保持原有业务语义
    """
    def deco(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_ts = time.time()
            logger.info(f"[{step_name}] 步骤开始")
            try:
                result = func(*args, **kwargs)
                cost_ms = int((time.time() - start_ts) * 1000)
                logger.info(f"[{step_name}] 步骤完成，耗时={cost_ms}ms")
                return result
            except Exception:
                logger.exception(f"[{step_name}] 步骤异常")
                raise
        return wrapper
    return deco

# -------------------------- 测试代码（验证修复效果） --------------------------
if __name__ == '__main__':
    logger.info("【测试】logging.py内部调用（仅测试，业务模块调用会显示正确文件名）")
    print(f"日志文件输出路径：{LOG_FILE_PATH}")
    logger.error("【测试】logging.py内部调用（仅测试，业务模块调用会显示正确文件名）")

    # 异常堆栈演示：logging.exception() 需要放在 except 代码块中
    try:
        # 伪代码：模拟业务异常（例如数据库查询、网络调用、文件解析等）
        result = 10 / 0
        logger.info(f"业务结果：{result}")
    except Exception:
        logger.exception("【测试】捕获到业务异常，输出完整堆栈信息")