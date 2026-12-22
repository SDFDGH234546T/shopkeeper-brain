"""基于 Ragas 的 RAG 系统离线评估脚本。

读取评估集 eval/qa.csv，调用查询工作流 query_app.invoke 获取答案与重排上下文（reranked_docs），
基于项目内置 LLM 与 BGE-M3 Embedding 客户端计算 Ragas 五大指标，并将结果写入 eval/result.csv。
"""

import argparse
import asyncio
import json
import sys
import uuid
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from dotenv import load_dotenv

# 将项目根目录加入模块搜索路径，确保直接运行 python eval/eval.py 时可正确导入项目模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 加载项目根目录下的 .env 环境变量配置
load_dotenv(PROJECT_ROOT / ".env")

from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings.base import BaseRagasEmbeddings
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics._answer_correctness import AnswerCorrectness
from ragas.metrics._answer_relevance import AnswerRelevancy
from ragas.metrics._context_precision import ContextPrecision
from ragas.metrics._context_recall import ContextRecall
from ragas.metrics._faithfulness import Faithfulness
from ragas.run_config import RunConfig

from common.logging.logger import logger, step_log
from processor.query_processor.main_graph import query_app
from processor.query_processor.state import create_query_default_state
from utils.lm.embedding_utils import get_bge_m3_ef
from utils.lm.lm_utils import get_llm_client
from utils.observability.langfuse_utils import langfuse_trace_context

# 默认输入输出文件路径
DEFAULT_QA_PATH = PROJECT_ROOT / "eval" / "qa.csv"
DEFAULT_RESULT_DIR = PROJECT_ROOT / "eval"


def build_timestamped_result_path(result_dir: Path = DEFAULT_RESULT_DIR) -> Path:
    """按当前日期时间生成默认评估结果文件路径：eval/result_YYYYMMDD_HHMMSS.csv。"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return result_dir / f"result_{timestamp}.csv"

# 输出 CSV 严格要求的 9 列名称及顺序
RESULT_COLUMNS = [
    "question",
    "contexts",
    "answer",
    "ground_truth",
    "Faithfulness",
    "Answer Relevancy",
    "Context Precision",
    "Context Recall",
    "Answer Correctness",
]

# Ragas 内部指标名到输出 CSV 列名的映射
METRIC_COLUMN_MAP = {
    "faithfulness": "Faithfulness",
    "answer_relevancy": "Answer Relevancy",
    "context_precision": "Context Precision",
    "context_recall": "Context Recall",
    "answer_correctness": "Answer Correctness",
}


class BgeM3RagasEmbeddings(BaseRagasEmbeddings):
    """将项目内 BGE-M3 模型实例（BGEM3EmbeddingFunction）适配为 Ragas 可用的向量接口。"""

    def __init__(self, embedding_fn: Optional[Any] = None, run_config: Optional[RunConfig] = None):
        """初始化 BGE-M3 Ragas 向量适配器。

        Args:
            embedding_fn: 可选的 BGEM3EmbeddingFunction 实例，默认通过 get_bge_m3_ef() 获取。
            run_config: Ragas 运行配置对象。
        """
        super().__init__()
        self._ef = embedding_fn or get_bge_m3_ef()
        self.set_run_config(run_config or RunConfig())

    def _encode_dense(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        """调用 BGE-M3 生成归一化稠密向量并转换为 Python 浮点列表。

        Args:
            texts: 待编码的文本列表。
            is_query: 是否按查询向量方式编码。

        Returns:
            与输入文本一一对应的稠密向量列表。
        """
        if not texts:
            return []
        # 将空字符串替换为单个空格，避免余弦相似度计算时出现零向量除零问题
        safe_texts = [text if (isinstance(text, str) and text.strip()) else " " for text in texts]
        raw = self._ef.encode_queries(safe_texts) if is_query else self._ef.encode_documents(safe_texts)
        dense_vectors = raw.get("dense", [])
        return [
            vec.tolist() if hasattr(vec, "tolist") else [float(x) for x in vec]
            for vec in dense_vectors
        ]

    def embed_query(self, text: str) -> list[float]:
        """同步生成单条查询文本的稠密向量。

        Args:
            text: 查询文本。

        Returns:
            单条查询的稠密向量。
        """
        return self._encode_dense([text], is_query=True)[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """同步批量生成多条文档文本的稠密向量。

        Args:
            texts: 文档文本列表。

        Returns:
            多条文档的稠密向量列表。
        """
        return self._encode_dense(texts, is_query=False)

    async def aembed_query(self, text: str) -> list[float]:
        """异步生成单条查询文本的稠密向量。

        Args:
            text: 查询文本。

        Returns:
            单条查询的稠密向量。
        """
        return await asyncio.to_thread(self.embed_query, text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """异步批量生成多条文档文本的稠密向量。

        Args:
            texts: 文档文本列表。

        Returns:
            多条文档的稠密向量列表。
        """
        return await asyncio.to_thread(self.embed_documents, texts)


def _extract_contexts_from_state(result_state: dict[str, Any]) -> list[str]:
    """从 RAG 状态字典的 reranked_docs 字段中提取纯文本上下文列表。

    Args:
        result_state: query_app.invoke 返回的状态字典。

    Returns:
        提取出的上下文文本列表。
    """
    reranked_docs = result_state.get("reranked_docs") or []
    contexts: list[str] = []
    for doc in reranked_docs:
        if isinstance(doc, dict):
            # node_rerank 写入的字段为 text，兼容兜底 content
            text = doc.get("text") or doc.get("content") or ""
        elif isinstance(doc, str):
            text = doc
        else:
            text = str(doc)
        text = text.strip()
        if text:
            contexts.append(text)
    return contexts


@step_log("step_1_load_qa_dataset")
def step_1_load_qa_dataset(qa_csv_path: Path, limit: Optional[int] = None) -> list[dict[str, str]]:
    """步骤 1：加载并校验评估测试集 qa.csv。

    Args:
        qa_csv_path: 测试集 CSV 文件路径。
        limit: 可选抽样条数上限（传入时仅取前 limit 条用于快速验证）。

    Returns:
        包含 question 与 ground_truth 字段的字典列表。
    """
    if not qa_csv_path.exists():
        raise FileNotFoundError(f"评估测试集文件不存在：{qa_csv_path}")

    df = pd.read_csv(qa_csv_path, encoding="utf-8-sig")
    required_cols = {"question", "ground_truth"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"测试集缺少必需列：{sorted(missing_cols)}，当前列为：{list(df.columns)}")

    qa_records: list[dict[str, str]] = []
    for idx, row in df.iterrows():
        question = "" if pd.isna(row["question"]) else str(row["question"]).strip()
        ground_truth = "" if pd.isna(row["ground_truth"]) else str(row["ground_truth"]).strip()
        if not question:
            logger.warning(f"第 {idx + 1} 行 question 为空，已跳过")
            continue
        qa_records.append({"question": question, "ground_truth": ground_truth})

    if limit is not None and limit > 0:
        qa_records = qa_records[:limit]

    if not qa_records:
        raise ValueError(f"测试集 {qa_csv_path} 中无有效评估样本")

    logger.info(f"成功加载评估样本共 {len(qa_records)} 条：{qa_csv_path}")
    return qa_records


@step_log("step_2_run_rag_queries")
def step_2_run_rag_queries(qa_records: list[dict[str, str]]) -> list[dict[str, Any]]:
    """步骤 2：批量调用 query_app.invoke 执行 RAG 推理并采集上下文与答案。

    Args:
        qa_records: 由步骤 1 加载的测试集记录列表。

    Returns:
        包含 question、contexts、answer、ground_truth 的评估样本列表。
    """
    rag_records: list[dict[str, Any]] = []
    total = len(qa_records)

    for idx, item in enumerate(qa_records, start=1):
        question = item["question"]
        ground_truth = item["ground_truth"]
        # 为每条测试问题分配独立 session_id，防止历史会话污染后续评测样本
        session_id = f"eval_{uuid.uuid4().hex[:12]}"
        logger.info(f"[{idx}/{total}] 开始执行 RAG 推理，session_id={session_id}，问题={question}")

        answer = ""
        contexts: list[str] = []
        try:
            init_state = create_query_default_state(
                session_id=session_id,
                original_query=question,
                is_stream=False,
            )
            with langfuse_trace_context(
                trace_name="shopkeeper-eval-query",
                session_id=session_id,
                tags=["eval", "ragas"],
            ) as lf_config:
                result_state = (query_app.invoke(init_state, config=lf_config) if lf_config else query_app.invoke(init_state)) or {}
            answer = str(result_state.get("answer") or "").strip()
            contexts = _extract_contexts_from_state(result_state)
            logger.info(
                f"[{idx}/{total}] RAG 推理完成：召回重排上下文 {len(contexts)} 条，答案长度 {len(answer)} 字符"
            )
        except Exception as exc:
            logger.exception(f"[{idx}/{total}] RAG 推理异常（问题={question}）：{exc}")

        rag_records.append(
            {
                "question": question,
                "contexts": contexts,
                "answer": answer,
                "ground_truth": ground_truth,
            }
        )

    return rag_records


@step_log("step_3_init_ragas_components")
def step_3_init_ragas_components() -> tuple[LangchainLLMWrapper, BgeM3RagasEmbeddings, list[Any]]:
    """步骤 3：初始化 Ragas 评估所需的 LLM、Embedding 适配器与五大评估指标。

    Returns:
        (ragas_llm, ragas_embeddings, metrics) 元组。
    """
    # 屏蔽 Ragas 对 LangchainLLMWrapper 的废弃提示，保持控制台输出整洁
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        llm_client = get_llm_client()
        # 开启 bypass_n=True，避免百炼兼容接口因不支持 n>1 在 AnswerRelevancy 评估时报错
        ragas_llm = LangchainLLMWrapper(llm_client, bypass_n=True)

    ragas_embeddings = BgeM3RagasEmbeddings(embedding_fn=get_bge_m3_ef())

    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
        ContextPrecision(),
        ContextRecall(),
        AnswerCorrectness(),
    ]
    logger.info("Ragas LLM、BGE-M3 Embedding 及五大评估指标初始化完成")
    return ragas_llm, ragas_embeddings, metrics


@step_log("step_4_run_ragas_evaluation")
def step_4_run_ragas_evaluation(
    rag_records: list[dict[str, Any]],
    ragas_llm: LangchainLLMWrapper,
    ragas_embeddings: BgeM3RagasEmbeddings,
    metrics: list[Any],
) -> pd.DataFrame:
    """步骤 4：构建 Ragas EvaluationDataset 并执行五大指标评估。

    Args:
        rag_records: 步骤 2 采集的 RAG 推理结果列表。
        ragas_llm: 封装后的 Ragas LLM 客户端。
        ragas_embeddings: 封装后的 BGE-M3 Ragas 向量适配器。
        metrics: 待评估的五大 Ragas 指标实例列表。

    Returns:
        包含指定 9 列的评估结果 DataFrame。
    """
    samples = [
        SingleTurnSample(
            user_input=rec["question"],
            # 当单条样本未召回上下文时传空列表，配合 raise_exceptions=False 防止整批中断
            retrieved_contexts=rec["contexts"],
            response=rec["answer"],
            reference=rec["ground_truth"],
        )
        for rec in rag_records
    ]
    eval_dataset = EvaluationDataset(samples=samples)
    run_config = RunConfig(timeout=120, max_retries=2, max_workers=4)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        eval_result = evaluate(
            dataset=eval_dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_embeddings,
            run_config=run_config,
            raise_exceptions=False,
            show_progress=True,
        )

    scores_df = eval_result.to_pandas()

    # 组装严格对齐 9 列名称与顺序的输出数据表
    rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(rag_records):
        score_row = scores_df.iloc[idx] if idx < len(scores_df) else {}
        row_data: dict[str, Any] = {
            "question": rec["question"],
            # 使用 JSON 数组字符串保存多段上下文，保留完整结构且避免 CSV 换行错列
            "contexts": json.dumps(rec["contexts"], ensure_ascii=False),
            "answer": rec["answer"],
            "ground_truth": rec["ground_truth"],
        }
        for raw_col, target_col in METRIC_COLUMN_MAP.items():
            row_data[target_col] = score_row[raw_col] if raw_col in scores_df.columns else float("nan")
        rows.append(row_data)

    result_df = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    logger.info(f"Ragas 评估完成，共生成 {len(result_df)} 条结果记录")
    return result_df


@step_log("step_5_save_eval_result")
def step_5_save_eval_result(result_df: pd.DataFrame, output_csv_path: Path) -> Path:
    """步骤 5：将评估结果保存至 eval/result.csv 并输出五大指标均值摘要。

    Args:
        result_df: 步骤 4 生成的 9 列评估结果 DataFrame。
        output_csv_path: 结果 CSV 保存路径。

    Returns:
        实际保存的结果文件路径。
    """
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    # 使用 utf-8-sig 编码写入，兼容 Windows Excel 直接打开中文不乱码
    result_df.to_csv(output_csv_path, index=False, encoding="utf-8-sig")

    summary = {
        col: (round(float(result_df[col].mean(skipna=True)), 4) if result_df[col].notna().any() else None)
        for col in METRIC_COLUMN_MAP.values()
    }
    logger.success(f"评估结果已保存至：{output_csv_path}")
    logger.info(f"五大指标均值汇总：{json.dumps(summary, ensure_ascii=False)}")
    return output_csv_path


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    Returns:
        解析后的参数命名空间对象。
    """
    parser = argparse.ArgumentParser(description="基于 Ragas 的 RAG 评估脚本")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_QA_PATH,
        help=f"输入评估集 CSV 路径（默认：{DEFAULT_QA_PATH}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出评估结果 CSV 路径（默认自动按日期时间生成：eval/result_YYYYMMDD_HHMMSS.csv）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="可选：仅评估前 N 条样本，用于快速联调验证",
    )
    return parser.parse_args()


def main() -> None:
    """执行完整 Ragas 评估主流程。"""
    args = parse_args()
    output_path = args.output if args.output is not None else build_timestamped_result_path()
    qa_records = step_1_load_qa_dataset(args.input, limit=args.limit)
    rag_records = step_2_run_rag_queries(qa_records)
    ragas_llm, ragas_embeddings, metrics = step_3_init_ragas_components()
    result_df = step_4_run_ragas_evaluation(rag_records, ragas_llm, ragas_embeddings, metrics)
    step_5_save_eval_result(result_df, output_path)


if __name__ == "__main__":
    main()
