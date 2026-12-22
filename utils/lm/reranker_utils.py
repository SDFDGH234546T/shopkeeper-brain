import threading
import torch
from FlagEmbedding import FlagReranker
from common.config.reranker_config import reranker_config
from common.logging.logger import logger

_reranker_model = None
_reranker_lock = threading.RLock()


class _ThreadSafeRerankerProxy:
    """为 FlagReranker 提供线程安全的 compute_score 代理，透传其余属性。"""

    def __init__(self, model: FlagReranker, lock: threading.RLock):
        self._model = model
        self._lock = lock

    def compute_score(self, *args, **kwargs):
        with self._lock:
            return self._model.compute_score(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._model, name)


def get_reranker_model():
    global _reranker_model
    if _reranker_model is not None:
        return _reranker_model

    with _reranker_lock:
        if _reranker_model is not None:
            return _reranker_model

        device = reranker_config.bge_reranker_device or "cpu"
        use_fp16 = reranker_config.bge_reranker_fp16 or False
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                f"BGE_RERANKER_DEVICE 已配置为 {device}，但当前 PyTorch 未检测到可用 CUDA GPU（torch={torch.__version__}）"
            )

        raw_model = FlagReranker(
            model_name_or_path=reranker_config.bge_reranker_large,
            device=device,
            use_fp16=use_fp16
        )
        _reranker_model = _ThreadSafeRerankerProxy(raw_model, _reranker_lock)
        if str(device).startswith("cuda") and torch.cuda.is_available():
            alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
            logger.success(f"BGE-Reranker模型初始化成功（设备={device}，FP16={use_fp16}，当前累计显存={alloc_mb:.1f}MB）")
        return _reranker_model


def compute_token_number(content: str):
    """
      计算字符串对应的token的数量
    :param content:
    :return:
    """
    reranker_model = get_reranker_model()
    with _reranker_lock:
        tokenizer = reranker_model.tokenizer
        token_list = tokenizer.encode(content, add_special_tokens=False)
    return len(token_list)


def split_text_by_token_window(
    content: str,
    max_tokens: int,
    stride_tokens: int,
    max_windows: int = 8,
) -> list[str]:
    """
    按 BGE-Reranker tokenizer 的真实 token 窗口对超长文本进行滑动窗口切分（不篡改原文）。
    短文本（<= max_tokens）直接原样返回单元素列表。
    """
    if not content:
        return [""]
    max_tokens = max(int(max_tokens), 16)
    step = max(1, min(int(stride_tokens), max_tokens))
    max_windows = max(int(max_windows), 1)

    reranker_model = get_reranker_model()
    with _reranker_lock:
        tokenizer = reranker_model.tokenizer
        token_ids = tokenizer.encode(content, add_special_tokens=False)
        total_tokens = len(token_ids)
        if total_tokens <= max_tokens:
            return [content]

        windows: list[str] = []
        for start in range(0, total_tokens, step):
            end = min(start + max_tokens, total_tokens)
            window_text = tokenizer.decode(token_ids[start:end], skip_special_tokens=True).strip()
            if window_text:
                windows.append(window_text)
            if end >= total_tokens or len(windows) >= max_windows:
                break

    return windows if windows else [content]