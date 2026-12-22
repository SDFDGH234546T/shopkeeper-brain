"""
Shopkeeper-Brain SFT 数据集自动化构建脚本（Gold-Grounded + 同文档 BGE-M3 Hard Negative）

核心流程：
1. 读取 doc/sft_docs/*.pdf（与现有 3 份测试文档 100% 物理隔离防泄露），PyMuPDF 提取文本并按 600~1000 字切分父块；
2. 使用本地 BGE-M3 计算同文档父块 Dense 向量，为每条样本挖掘高相似 Hard Negative 干扰块（或拒答样本的无答案同文档块）；
3. 调用 Teacher 模型（默认 glm-5.3-flash，reasoning_effort=low）对着纯净 Gold 父块一次性产出高质量标准 (question, answer)；
4. 将 Gold 父块与干扰父块随机打乱，100% 复用线上 node_answer_output 的 Prompt 拼接格式，生成标准 OpenAI messages JSONL；
5. 支持逐条落盘断点续传、自动质检过滤、以及 --smoke 5 试跑模式。

示例用法：
  # 1) 试跑 5 条抽检质量（覆盖 single / multi / refusal）
  .venv\\Scripts\\python.exe scripts\\build_sft_dataset.py --smoke 5

  # 2) 全量构建（默认 900 train + 100 val，支持中断后断点续传）
  .venv\\Scripts\\python.exe scripts\\build_sft_dataset.py --train-total 900 --val-total 100
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import numpy as np
from dotenv import load_dotenv

# 确保从脚本路径直接运行时可导入项目模块
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from utils.lm.embedding_utils import get_bge_m3_ef
from utils.load_prompt import load_prompt

DEFAULT_PDF_DIR = PROJECT_ROOT / "doc" / "sft_docs"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "sft"
DEFAULT_VAL_DOC = "网络安防_海康威视_NVR-78K1-K2_说明书.pdf"
DEFAULT_TEACHER_MODEL = "glm-5.3-flash"

# 拒答标准回复模板（多样化但严格忠实）
REFUSAL_TEMPLATES = [
    "根据参考内容，未提及{product}关于该问题的相关说明，无法准确回答。",
    "参考内容中没有找到关于{product}该问题的具体信息，建议查阅完整产品说明书或联系官方售后确认。",
    "根据现有参考内容，未能找到{product}在此方面的说明或参数，无法为您提供准确答案。",
]

# 规则清洗：拦截占位符/脏输出
BAD_ANSWER_PATTERNS = [
    re.compile(r"<图片URL\d*>", re.IGNORECASE),
    re.compile(r"【图片】"),
    re.compile(r"```json", re.IGNORECASE),
    re.compile(r"^\s*\{.*\}\s*$", re.DOTALL),
]


@dataclass
class ParentChunk:
    doc_name: str
    product_name: str
    chunk_idx: int
    title: str
    text: str


def extract_product_name(filename: str) -> str:
    """从规范文件名提取干净的产品名，如 '影音数码_索尼_WH-1000XM5_说明书.pdf' -> '索尼 WH-1000XM5'。"""
    stem = Path(filename).stem
    stem = re.sub(r"_?说明书$", "", stem)
    parts = [p.strip() for p in stem.split("_") if p.strip()]
    if len(parts) >= 3:
        # 去掉首段品类前缀（如 厨电小家电/影音数码/智能大家电/智能穿戴/网络安防）
        return " ".join(parts[1:])
    return " ".join(parts) if parts else stem


def clean_page_text(raw: str) -> str:
    """清洗单页 PDF 文本：去掉目录点线、纯页码行和多余空行。"""
    lines = []
    for line in raw.splitlines():
        s = line.strip()
        if not s:
            continue
        # 过滤纯数字页码或 '- 12 -'
        if re.fullmatch(r"[-—–\s]*\d{1,4}[-—–\s]*", s):
            continue
        # 过滤目录点线（如 '安全须知 ............ 5'）
        if re.search(r"[.·…]{5,}\s*\d+$", s):
            continue
        lines.append(s)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_low_value_chunk(text: str) -> bool:
    """过滤目录、纯版权声明、过短或非中文内容过多的无效块。"""
    if len(text) < 200:
        return True
    # 中文字符占比过低（如纯英文/纯数字表）跳过
    zh_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    if zh_count < 60:
        return True
    # 目录页特征：大量短行以页码结尾
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        toc_like = sum(1 for ln in lines if re.search(r"\s+\d{1,3}$", ln))
        if toc_like / len(lines) > 0.45:
            return True
    # 版权/目录关键词密集页
    if text.count("目录") >= 2 or (text.count("版权所有") >= 1 and len(text) < 400):
        return True
    return False


def split_pdf_to_parent_chunks(
    pdf_path: Path, min_chars: int = 550, target_chars: int = 850, max_chars: int = 1050
) -> list[ParentChunk]:
    """用 PyMuPDF 提取文本并按 600~1000 字切分语义父块。"""
    product_name = extract_product_name(pdf_path.name)
    doc = fitz.open(pdf_path)
    paragraphs: list[str] = []
    try:
        for page in doc:
            cleaned = clean_page_text(page.get_text("text"))
            if not cleaned:
                continue
            for para in re.split(r"\n{2,}", cleaned):
                p = para.strip()
                if p:
                    paragraphs.append(p)
    finally:
        doc.close()

    chunks: list[ParentChunk] = []
    buf: list[str] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if not buf:
            return
        merged = "\n".join(buf).strip()
        if not is_low_value_chunk(merged):
            idx = len(chunks)
            chunks.append(
                ParentChunk(
                    doc_name=pdf_path.name,
                    product_name=product_name,
                    chunk_idx=idx,
                    title=f"{product_name}_p{idx}",
                    text=merged,
                )
            )
        buf = []
        buf_len = 0

    for p in paragraphs:
        # 超长单段按句号切分
        if len(p) > max_chars:
            flush()
            sentences = re.split(r"(?<=[。！？；\n])", p)
            sub_buf, sub_len = [], 0
            for sent in sentences:
                if sub_len + len(sent) > target_chars and sub_len >= min_chars:
                    buf = ["".join(sub_buf)]
                    buf_len = sub_len
                    flush()
                    sub_buf, sub_len = [], 0
                sub_buf.append(sent)
                sub_len += len(sent)
            if sub_buf:
                buf = ["".join(sub_buf)]
                buf_len = sub_len
                flush()
            continue

        if buf_len + len(p) > max_chars and buf_len >= min_chars:
            flush()
        buf.append(p)
        buf_len += len(p) + 1
        if buf_len >= target_chars:
            flush()

    flush()
    return chunks


def encode_chunks_dense(chunks: list[ParentChunk]) -> np.ndarray:
    """使用项目本地 BGE-M3 计算父块单位归一化 Dense 向量矩阵 (N, D)。"""
    ef = get_bge_m3_ef()
    texts = [c.text for c in chunks]
    batch_size = 32
    vecs = []
    for i in range(0, len(texts), batch_size):
        out = ef.encode_documents(texts[i : i + batch_size])
        dense = np.asarray(out["dense"], dtype=np.float32)
        vecs.append(dense)
    mat = np.vstack(vecs)
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


def call_teacher_json(
    prompt: str,
    model: str = DEFAULT_TEACHER_MODEL,
    max_retries: int = 3,
    timeout: int = 60,
) -> dict[str, Any]:
    """直连智谱 OpenAI 兼容 API（glm-5.3-flash + reasoning_effort=low），返回解析后的 JSON。"""
    base_url = (os.getenv("OPENAI_BASE_URL") or "").rstrip("/")
    api_key = os.getenv("OPENAI_API_KEY") or ""
    if not base_url or not api_key:
        raise RuntimeError("缺少 OPENAI_BASE_URL 或 OPENAI_API_KEY，请检查 .env")

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "你是严谨的产品手册问答专家与数据标注师。请严格按要求返回合法 JSON，不要输出 Markdown 代码块或任何额外解释。",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.4,
        "response_format": {"type": "json_object"},
    }
    if "bigmodel.cn" in base_url.lower() and model.lower().startswith("glm-5"):
        payload["reasoning_effort"] = "low"

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=data,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            content = (body["choices"][0]["message"].get("content") or "").strip()
            # 容错剥离 ```json ... ```
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
            parsed = json.loads(content)
            if isinstance(parsed, dict):
                return parsed
            raise ValueError(f"Teacher 返回非 dict JSON: {type(parsed)}")
        except Exception as e:
            last_err = e
            wait = min(2 * attempt, 8)
            print(f"  [重试 {attempt}/{max_retries}] Teacher 调用失败: {e}，{wait}s 后重试...", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Teacher 连续 {max_retries} 次调用失败: {last_err}")


def build_qa_generation_prompt(product_name: str, gold_chunks: list[ParentChunk], sample_type: str) -> str:
    """构造让 Teacher 基于纯净 Gold 原文产出标准 (question, answer) 的提示词。"""
    source_text = "\n\n".join(f"[片段{i+1}]\n{c.text}" for i, c in enumerate(gold_chunks))

    if sample_type == "multi":
        task_desc = (
            "请综合【全部 2 个原文片段】的信息，生成 1 个真实用户会问的复合问题（例如同时询问两个相关操作/条件/参数或步骤+注意事项），"
            "并写出标准参考答案。"
        )
    elif sample_type == "refusal":
        task_desc = (
            "请基于下面这段产品说明书原文，生成 1 个具体、明确、只有看过这段原文才能回答的真实用户问题"
            "（该问题后续将用于构造“上下文缺失时的拒答样本”，因此问题必须足够具体，问具体参数/特定功能步骤/特定故障码）。"
            "answer 字段可留空字符串。"
        )
    else:
        task_desc = (
            "请基于下面这段产品说明书原文，生成 1 个真实用户常问的具体问题（参数规格、操作步骤、使用禁忌、指示灯含义或故障排查），"
            "并写出标准参考答案。"
        )

    return f"""产品名称：{product_name}
任务：{task_desc}

标准答案（answer）必须严格满足以下要求（若为拒答出题任务则 answer 留空）：
1. 严格忠实于给定原文，禁止编造原文未提及的事实、数值或常识性延伸建议；
2. 回答开头自然带上产品名称或清晰主语（提升问题相关性），直接紧扣问题要点作答；
3. 关键数值、单位、条件、步骤必须与原文完全一致，不遗漏要点，也不要拓展未询问的额外注意事项；
4. 禁止输出“【图片】”、“<图片URL>”或任何 Markdown 大标题装饰，保持自然精炼（建议 30~260 字）。

请仅输出 JSON，格式如下：
{{"question": "包含产品名称的具体用户问题", "answer": "精炼忠实的标准答案"}}

【说明书原文】
{source_text}
"""


def render_online_user_prompt(
    context_items: list[tuple[ParentChunk, float]],
    product_name: str,
    question: str,
) -> str:
    """100% 复刻 processor/query_processor/nodes/node_answer_output.py 的真实 Prompt 拼接格式。"""
    context = ""
    for chunk, score in context_items:
        context += (
            f"标题:{chunk.title},数据类源:向量数据库, "
            f"置信度:{score:.4f},内容:{chunk.text} \n"
        )
    return load_prompt(
        "answer_out",
        context=context,
        history="没有有效的历史聊天记录!",
        item_names=product_name,
        question=question,
    )


def pick_distractors(
    chunks: list[ParentChunk],
    sim_matrix: np.ndarray,
    gold_indices: list[int],
    sample_type: str,
    rng: random.Random,
) -> list[tuple[ParentChunk, float]]:
    """
    为每条样本从同文档父块池挑选干扰块：
    - single / multi：挑相似度最高的 1~2 个非 Gold 块（Hard Negative）
    - refusal：排除 Gold 及其紧邻前后 2 块，从同文档中相似度区间（0.30~0.65 优先）挑 2~3 个无答案块
    """
    n = len(chunks)
    # 以主 Gold 块为锚点排序相似度
    anchor = gold_indices[0]
    sims = sim_matrix[anchor]

    if sample_type == "refusal":
        forbidden = set()
        for gi in gold_indices:
            for offset in (-2, -1, 0, 1, 2):
                if 0 <= gi + offset < n:
                    forbidden.add(gi + offset)
        candidates = [i for i in range(n) if i not in forbidden]
        if len(candidates) < 2:
            candidates = [i for i in range(n) if i not in set(gold_indices)]
        # 优先中低相似度（同产品其他章节，确保不含目标答案）
        mid_cands = [i for i in candidates if 0.25 <= float(sims[i]) <= 0.65]
        pool = mid_cands if len(mid_cands) >= 2 else candidates
        rng.shuffle(pool)
        chosen = pool[: rng.choice([2, 3])]
        return [(chunks[i], round(rng.uniform(0.38, 0.72), 4)) for i in chosen]

    # single / multi: 选同文档高相似 Hard Negative
    excluded = set(gold_indices)
    ranked = [i for i in np.argsort(-sims) if i not in excluded]
    need = 2 if sample_type == "single" else 1
    # 从 Top-6 高相似候选中随机抽，增加多样性
    top_pool = ranked[: min(6, len(ranked))]
    rng.shuffle(top_pool)
    chosen = top_pool[:need]

    items: list[tuple[ParentChunk, float]] = []
    for gi in gold_indices:
        items.append((chunks[gi], round(rng.uniform(0.78, 0.98), 4)))
    for di in chosen:
        # 干扰块给合理的高/中置信度，防止模型只看 score 偷懒
        items.append((chunks[di], round(rng.uniform(0.55, 0.86), 4)))
    rng.shuffle(items)
    return items


def validate_qa(question: str, answer: str, sample_type: str) -> tuple[bool, str]:
    """规则质检：剔除过短、过长、占位符泄露或格式异常的脏样本。"""
    q = (question or "").strip()
    a = (answer or "").strip()
    if len(q) < 10 or len(q) > 140:
        return False, f"question 长度异常({len(q)})"
    if len(a) < 15 or len(a) > 550:
        return False, f"answer 长度异常({len(a)})"
    for pat in BAD_ANSWER_PATTERNS:
        if pat.search(a):
            return False, f"answer 命中违规模式({pat.pattern})"
    if sample_type != "refusal" and any(k in a for k in ("无法回答", "未提及", "没有找到")):
        return False, "非拒答样本却输出了拒答话术"
    return True, "ok"


def plan_tasks_for_doc(
    chunks: list[ParentChunk],
    quota: int,
    rng: random.Random,
) -> list[tuple[str, list[int]]]:
    """为单份文档规划 (sample_type, gold_indices) 任务清单：65% single / 25% multi / 10% refusal。"""
    n = len(chunks)
    if n == 0 or quota <= 0:
        return []

    n_refusal = max(1, round(quota * 0.10))
    n_multi = max(1, round(quota * 0.25)) if n >= 3 else 0
    n_single = max(0, quota - n_refusal - n_multi)

    indices = list(range(n))
    rng.shuffle(indices)

    tasks: list[tuple[str, list[int]]] = []
    # 1. single
    for k in range(n_single):
        idx = indices[k % n]
        tasks.append(("single", [idx]))
    # 2. multi (相邻两块)
    pair_starts = list(range(max(1, n - 1)))
    rng.shuffle(pair_starts)
    for k in range(n_multi):
        s = pair_starts[k % len(pair_starts)]
        tasks.append(("multi", [s, min(s + 1, n - 1)]))
    # 3. refusal
    ref_indices = list(range(n))
    rng.shuffle(ref_indices)
    for k in range(n_refusal):
        tasks.append(("refusal", [ref_indices[k % n]]))

    rng.shuffle(tasks)
    return tasks


def load_done_ids(raw_path: Path) -> set[str]:
    done: set[str] = set()
    if not raw_path.exists():
        return done
    with raw_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "task_id" in rec:
                    done.add(rec["task_id"])
            except Exception:
                continue
    return done


def build_split(
    split_name: str,
    doc_quotas: list[tuple[Path, int]],
    out_dir: Path,
    teacher_model: str,
    seed: int = 42,
    workers: int = 4,
) -> Path:
    """构建一个数据集切分（train / val / smoke），支持多线程并发与断点续传。"""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"raw_{split_name}.jsonl"
    final_path = out_dir / f"{split_name}.jsonl"

    done_ids = load_done_ids(raw_path)
    seen_questions: set[str] = set()
    if raw_path.exists():
        with raw_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    seen_questions.add(json.loads(line)["meta"]["question"])
                except Exception:
                    pass

    print(
        f"\n========== 开始构建 [{split_name}]（已断点缓存 {len(done_ids)} 条，并发={workers}）==========",
        flush=True,
    )
    write_lock = threading.Lock()

    with raw_path.open("a", encoding="utf-8") as fout:
        for pdf_path, quota in doc_quotas:
            chunks = split_pdf_to_parent_chunks(pdf_path)
            if len(chunks) < 3:
                print(f"[跳过] {pdf_path.name} 有效父块不足 3 个（{len(chunks)}）", flush=True)
                continue
            print(
                f"\n[文档] {pdf_path.name} | 产品={chunks[0].product_name} | 有效父块={len(chunks)} | 目标样本={quota}",
                flush=True,
            )
            dense_mat = encode_chunks_dense(chunks)
            sim_matrix = dense_mat @ dense_mat.T
            tasks = plan_tasks_for_doc(chunks, quota, rng)

            pending_jobs = []
            ok_cnt = 0
            for seq, (sample_type, gold_indices) in enumerate(tasks):
                task_id = hashlib.md5(
                    f"{split_name}|{pdf_path.name}|{seq}|{sample_type}|{gold_indices}".encode("utf-8")
                ).hexdigest()[:16]
                if task_id in done_ids:
                    ok_cnt += 1
                    continue
                pending_jobs.append((seq, task_id, sample_type, gold_indices))

            if not pending_jobs:
                print(f"  [断点跳过] {pdf_path.name} 全部 {len(tasks)} 条已完成", flush=True)
                continue

            product_name = chunks[0].product_name

            def _run_one(job: tuple[int, str, str, list[int]]) -> dict[str, Any] | None:
                seq, task_id, sample_type, gold_indices = job
                local_rng = random.Random(seed + seq * 9973 + int(task_id[:6], 16))
                gold_chunks = [chunks[i] for i in gold_indices]
                gen_prompt = build_qa_generation_prompt(product_name, gold_chunks, sample_type)
                try:
                    qa = call_teacher_json(gen_prompt, model=teacher_model)
                except Exception as e:
                    print(f"  [跳过] task={task_id} 生成失败: {e}", flush=True)
                    return None

                question = str(qa.get("question") or "").strip()
                if sample_type == "refusal":
                    answer = local_rng.choice(REFUSAL_TEMPLATES).format(product=product_name)
                else:
                    answer = str(qa.get("answer") or "").strip()

                valid, reason = validate_qa(question, answer, sample_type)
                if not valid:
                    print(f"  [质检淘汰] {reason} | Q={question[:40]}", flush=True)
                    return None

                context_items = pick_distractors(chunks, sim_matrix, gold_indices, sample_type, local_rng)
                user_prompt = render_online_user_prompt(context_items, product_name, question)
                return {
                    "task_id": task_id,
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": answer},
                    ],
                    "meta": {
                        "split": split_name,
                        "doc_name": pdf_path.name,
                        "product_name": product_name,
                        "sample_type": sample_type,
                        "gold_indices": gold_indices,
                        "context_titles": [c.title for c, _ in context_items],
                        "question": question,
                    },
                }

            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = [pool.submit(_run_one, job) for job in pending_jobs]
                for fut in as_completed(futures):
                    rec = fut.result()
                    if rec is None:
                        continue
                    q = rec["meta"]["question"]
                    st = rec["meta"]["sample_type"]
                    ans_len = len(rec["messages"][1]["content"])
                    with write_lock:
                        if q in seen_questions:
                            print(f"  [跳过重复] {q[:40]}...", flush=True)
                            continue
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        done_ids.add(rec["task_id"])
                        seen_questions.add(q)
                        ok_cnt += 1
                        if ok_cnt % 15 == 0 or ok_cnt == len(tasks) or split_name.startswith("smoke"):
                            print(
                                f"  [{ok_cnt}/{len(tasks)}] ({st:7s}) Q={q[:45]} | A_len={ans_len}",
                                flush=True,
                            )

    # 导出纯净 OpenAI messages 训练文件（打乱顺序）
    all_records = []
    with raw_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if line:
                all_records.append(json.loads(line))
    rng.shuffle(all_records)
    with final_path.open("w", encoding="utf-8") as fout:
        for rec in all_records:
            fout.write(json.dumps({"messages": rec["messages"]}, ensure_ascii=False) + "\n")

    print(f"✅ [{split_name}] 导出完成：{final_path}（共 {len(all_records)} 条有效样本）", flush=True)
    return final_path


def allocate_train_quotas(train_pdfs: list[Path], train_total: int) -> list[tuple[Path, int]]:
    """均衡分配训练文档样本数：短文档（如 美的 D5 < 10k 字）按上限 40 条封顶，其余均分。"""
    quotas: dict[Path, int] = {}
    small_docs: list[Path] = []
    normal_docs: list[Path] = []
    for p in train_pdfs:
        chunks = split_pdf_to_parent_chunks(p)
        if len(chunks) <= 15:
            small_docs.append(p)
            quotas[p] = min(40, max(10, len(chunks) * 3))
        else:
            normal_docs.append(p)

    remaining = max(0, train_total - sum(quotas.values()))
    if normal_docs:
        base = remaining // len(normal_docs)
        rem = remaining % len(normal_docs)
        for i, p in enumerate(normal_docs):
            quotas[p] = base + (1 if i < rem else 0)

    return [(p, quotas[p]) for p in train_pdfs]


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 Shopkeeper-Brain SFT 训练与验证数据集")
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR, help="训练/验证 PDF 所在目录")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="JSONL 输出目录")
    parser.add_argument("--val-doc", type=str, default=DEFAULT_VAL_DOC, help="留作独立验证集的 PDF 文件名")
    parser.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER_MODEL, help="Teacher 模型名")
    parser.add_argument("--train-total", type=int, default=900, help="训练集目标条数")
    parser.add_argument("--val-total", type=int, default=100, help="验证集目标条数")
    parser.add_argument("--smoke", type=int, default=0, help="试跑模式：仅生成 N 条样本用于肉眼抽检")
    parser.add_argument("--workers", type=int, default=4, help="Teacher API 并发线程数（默认 4）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    all_pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if not all_pdfs:
        raise FileNotFoundError(f"未在 {args.pdf_dir} 找到任何 PDF 文件")

    if args.smoke > 0:
        # 试跑：从前 2 份中等文档抽 5 条，确保覆盖 single / multi / refusal
        smoke_pdfs = [p for p in all_pdfs if p.name != args.val_doc][:2]
        q1 = max(3, args.smoke // 2 + 1)
        q2 = max(1, args.smoke - q1)
        smoke_raw = args.out_dir / "raw_smoke.jsonl"
        if smoke_raw.exists():
            smoke_raw.unlink()
        build_split(
            "smoke",
            [(smoke_pdfs[0], q1), (smoke_pdfs[1], q2)],
            args.out_dir,
            args.teacher_model,
            seed=args.seed,
            workers=args.workers,
        )
        return

    val_pdfs = [p for p in all_pdfs if p.name == args.val_doc]
    train_pdfs = [p for p in all_pdfs if p.name != args.val_doc]
    if not val_pdfs:
        val_pdfs = [all_pdfs[-1]]
        train_pdfs = all_pdfs[:-1]

    train_quotas = allocate_train_quotas(train_pdfs, args.train_total)
    val_quotas = [(val_pdfs[0], args.val_total)]

    print("训练集配额：", [(p.name, q) for p, q in train_quotas])
    print("验证集配额：", [(p.name, q) for p, q in val_quotas])

    build_split("train", train_quotas, args.out_dir, args.teacher_model, seed=args.seed, workers=args.workers)
    build_split("val", val_quotas, args.out_dir, args.teacher_model, seed=args.seed + 1, workers=args.workers)


if __name__ == "__main__":
    main()
