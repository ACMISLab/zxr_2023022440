#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG Experiment Script - 多模型独立并行 + 向量缓存 + 断点续跑
支持：读取已有结果、跳过成功条目、只重跑失败/缺失项

支持模型: Llama 3.2-3B, Llama 3.3-70B, GPT-5-Mini, Gemini 2.5-Flash,
          Qwen3-Max, DeepSeek-V3.1, Qwen3-14B, Qwen3-32B
"""

import json
import os
import sys
import time
import math
import logging
import requests
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Tuple, Optional, Set
from openai import OpenAI

# ============================================================
# 0. 配置区域
# ============================================================

# ---- 文件路径 ----
DOCUMENTS_PATH = r"C:\Users\14029\Desktop\rep_1\rag_corpus.json"
QUESTIONS_PATH = r"C:\Users\14029\Desktop\rep_1\astroRAG600.json"
OUTPUT_DIRECT = "repDouble/results_direct_run2.json"
OUTPUT_RAG = "repDouble/results_rag_run2.json"

# ---- 嵌入模型配置 ----
EMBED_MODEL = "nv-embed-v2"  # "text-embedding-3-small" | "nv-embed-v2"

OPENAI_EMBED_URL = "https://api.chatanywhere.tech"
OPENAI_EMBED_KEY = "REDACTED_API_KEY"
NV_EMBED_V2_URL = "http://210.40.16.205:34093/embeddings"

# ---- RAG配置 ----
TOP_K = 3

# ---- 并发配置 ----
MAX_WORKERS_PER_MODEL = 1   # 每个模型内部的问题并发数（降低以避免API限流）

# ---- 失败重试配置 ----
MAX_RETRY_ROUNDS = 3        # 最大重试轮数
RETRY_DELAY_SECONDS = 5     # 每轮重试前等待秒数（给网络恢复时间）
RETRY_MAX_WORKERS = 1       # 重试时的并发数（降低以避免API限流）

# ---- 日志配置 ----
LOG_LEVEL = logging.INFO
LOG_FILE = "repDouble/run2.log"


# ============================================================
# 日志设置
# ============================================================


def setup_logging(log_file: str = LOG_FILE, level: int = LOG_LEVEL) -> logging.Logger:
    logger = logging.getLogger("RAGExp")
    logger.setLevel(level)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(level)
    console.setFormatter(formatter)
    logger.addHandler(console)

    file = logging.FileHandler(log_file, encoding="utf-8")
    file.setLevel(level)
    file.setFormatter(formatter)
    logger.addHandler(file)
    return logger


logger = setup_logging()


# ============================================================
# 1. 模型配置
# ============================================================

MODEL_CONFIGS = {
    "llama-3.2-3b": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key": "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",
        "model_id": "meta/llama-3.2-3b-instruct",
        "use_stream": True,
        "extra_kwargs": {"temperature": 0.2, "top_p": 0.7, "max_tokens": 1024},
        "platform": "NVIDIA",
    },
    "gpt-5-mini": {
        "base_url": "https://api.chatanywhere.tech",
        "api_key": "REDACTED_API_KEY",
        "model_id": "gpt-5-mini",
        "use_stream": False,
        "extra_kwargs": {},
        "platform": "Proxy",
    },
    "gemini-2.5-flash": {
        "base_url": "https://api.chatanywhere.tech",
        "api_key": "REDACTED_API_KEY",
        "model_id": "gemini-2.5-flash",
        "use_stream": False,
        "extra_kwargs": {},
        "platform": "Proxy",
    },
    "qwen3-max": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": "REDACTED_API_KEY",
        "model_id": "qwen3-max",
        "use_stream": False,
        "extra_kwargs": {},
        "extra_body": {"enable_thinking": False},
        "platform": "DashScope",
    },
    "deepseek-v3.1": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": "REDACTED_API_KEY",
        "model_id": "deepseek-v3.1",
        "use_stream": False,
        "extra_kwargs": {},
        "platform": "DashScope",
    },
    "qwen3-14b": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": "REDACTED_API_KEY",
        "model_id": "qwen3-14b",
        "use_stream": False,
        "extra_kwargs": {},
        "extra_body": {"enable_thinking": False},
        "platform": "DashScope",
    },
    "qwen3-32b": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_key": "REDACTED_API_KEY",
        "model_id": "qwen3-32b",
        "use_stream": False,
        "extra_kwargs": {},
        "extra_body": {"enable_thinking": False},
        "platform": "DashScope",
    },
}


# ============================================================
# 2. 向量缓存
# ============================================================

class EmbeddingCache:
    """向量缓存：预计算并缓存所有文本的嵌入向量"""

    def __init__(self):
        self._doc_embeddings: Dict[str, List[float]] = {}
        self._query_embeddings: Dict[str, List[float]] = {}

    def get_doc_embedding(self, doc_id: str) -> Optional[List[float]]:
        return self._doc_embeddings.get(doc_id)

    def get_query_embedding(self, q_id: str) -> Optional[List[float]]:
        return self._query_embeddings.get(q_id)

    def cache_doc_embeddings(self, doc_ids: List[str], embeddings: List[List[float]]):
        for did, emb in zip(doc_ids, embeddings):
            self._doc_embeddings[did] = emb
        logger.info(f"[Cache] 缓存 {len(doc_ids)} 个文档向量")

    def cache_query_embeddings(self, q_ids: List[str], embeddings: List[List[float]]):
        for qid, emb in zip(q_ids, embeddings):
            self._query_embeddings[qid] = emb
        logger.info(f"[Cache] 缓存 {len(q_ids)} 个问题向量")


embed_cache = EmbeddingCache()


def get_embeddings_batch(text_list: List[str], desc: str = "") -> List[List[float]]:
    """批量获取向量（底层调用）"""
    if not text_list:
        return []

    logger.info(f"[Embed] {desc}: 请求 {len(text_list)} 条文本的嵌入 ({EMBED_MODEL})")
    start = time.time()

    if EMBED_MODEL == "nv-embed-v2":
        result = _get_nv_embeddings(text_list)
    elif EMBED_MODEL == "text-embedding-3-small":
        result = _get_openai_embeddings(text_list)
    else:
        raise ValueError(f"不支持的嵌入模型: {EMBED_MODEL}")

    if result is None:
        raise RuntimeError(f"[Embed] {desc}: 嵌入请求失败，所有重试均已失败")

    elapsed = time.time() - start
    logger.info(f"[Embed] {desc}: 完成 {len(result)} 个向量，耗时 {elapsed:.2f}s")
    return result


def _get_openai_embeddings(text_list: List[str]) -> List[List[float]]:
    client = OpenAI(base_url=OPENAI_EMBED_URL, api_key=OPENAI_EMBED_KEY)
    response = client.embeddings.create(input=text_list, model="text-embedding-3-small")
    return [item.embedding for item in response.data]


def _get_nv_embeddings(text_list: List[str], max_retries: int = 3, retry_delay: int = 3) -> Optional[List[List[float]]]:
    if not NV_EMBED_V2_URL:
        raise ValueError("NV_EMBED_V2_URL 未配置")
    data = {
        "text_list": text_list,
        "instruction": "retrieve passages that answer the question",
        "max_length": 32768
    }
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(NV_EMBED_V2_URL, json=data, timeout=30)
            if response.status_code == 200:
                return response.json()["embeddings"]
            else:
                if attempt < max_retries:
                    logger.warning(f"[NV-Embed] 失败，状态码: {response.status_code}，重试 ({attempt+1}/{max_retries})")
                    time.sleep(retry_delay)
                else:
                    logger.error(f"[NV-Embed] 所有重试失败: {response.status_code}")
                    return None
        except requests.exceptions.RequestException as e:
            if attempt < max_retries:
                logger.warning(f"[NV-Embed] 网络错误: {e}，重试 ({attempt+1}/{max_retries})")
                time.sleep(retry_delay)
            else:
                logger.error(f"[NV-Embed] 所有重试失败: {e}")
                return None
    return None


# ============================================================
# 3. 检索函数
# ============================================================

def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_top_k(query_emb: List[float], doc_ids: List[str], doc_embs: List[List[float]], k: int = TOP_K) -> List[Tuple[str, float]]:
    similarities = []
    for doc_id, doc_emb in zip(doc_ids, doc_embs):
        score = cosine_similarity(query_emb, doc_emb)
        similarities.append((doc_id, score))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:k]


# ============================================================
# 4. 模型调用
# ============================================================

def call_model(config: dict, messages: List[dict]) -> Tuple[str, float]:
    """调用单个模型，返回 (answer, time)"""
    client = OpenAI(base_url=config["base_url"], api_key=config["api_key"])
    model_id = config["model_id"]
    use_stream = config.get("use_stream", False)
    extra_kwargs = config.get("extra_kwargs", {})
    extra_body = config.get("extra_body", None)

    start = time.time()
    try:
        if use_stream:
            completion = client.chat.completions.create(
                model=model_id, messages=messages, stream=True, **extra_kwargs
            )
            answer = ""
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content is not None:
                    answer += chunk.choices[0].delta.content
        else:
            kwargs = {"model": model_id, "messages": messages, **extra_kwargs}
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            answer = resp.choices[0].message.content or ""
        elapsed = time.time() - start
        return answer.strip(), elapsed
    except Exception as e:
        elapsed = time.time() - start
        return f"[ERROR] {type(e).__name__}: {str(e)[:200]}", elapsed


def build_prompt_direct(question: str) -> List[dict]:
    return [
        {"role": "system", "content": "You are a helpful astronomy assistant. Answer the question concisely and accurately."},
        {"role": "user", "content": question}
    ]


def build_prompt_rag(question: str, retrieved_docs: List[str]) -> List[dict]:
    context = "\n\n".join([f"[{i+1}] {doc}" for i, doc in enumerate(retrieved_docs)])
    prompt = f"""Based on the following reference information, please answer the question.

=== Reference Information ===
{context}

=== Question ===
{question}

Please answer concisely and accurately."""
    return [
        {"role": "system", "content": "You are a helpful astronomy assistant. Use the provided reference information to answer accurately."},
        {"role": "user", "content": prompt}
    ]


# ============================================================
# 5. 进度加载：读取已有结果，跳过成功条目
# ============================================================

def load_existing_results(filepath: str) -> Dict[str, dict]:
    """
    读取已有结果文件，返回 {q_id: {model_name: entry}} 格式的字典。
    如果文件不存在，返回空字典。
    """
    if not os.path.exists(filepath):
        logger.info(f"[Progress] 结果文件不存在: {filepath}，将全新运行")
        return {}

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"[Progress] 读取失败: {filepath}: {e}，将全新运行")
        return {}

    # 将列表格式转换为字典格式 {q_id: {model_name: entry}}
    results = {}
    for entry in data:
        q_id = entry.get("question_id", "")
        model_map = entry.get("model", {})
        if q_id and model_map:
            results[q_id] = model_map

    # 统计
    total_entries = sum(len(v) for v in results.values())
    error_entries = sum(
        1 for qid, mmap in results.items() for m, e in mmap.items()
        if isinstance(e.get("answer", ""), str) and e["answer"].startswith("[ERROR]")
    )
    logger.info(f"[Progress] 加载: {filepath} | {len(results)} 个问题, {total_entries} 条记录, {error_entries} 个失败")
    return results


def identify_pending_questions(
    questions: List[dict],
    model_name: str,
    existing_direct: Dict[str, dict],
    existing_rag: Dict[str, dict],
) -> Tuple[List[dict], int, int]:
    """
    找出某个模型需要处理的问题。
    返回: (pending_questions, success_skipped, error_skipped)
    """
    pending = []
    success_skipped = 0
    error_skipped = 0

    for q in questions:
        q_id = q["id"]
        # 检查 Direct 和 RAG 是否都成功（非ERROR）
        direct_entry = existing_direct.get(q_id, {}).get(model_name, {})
        rag_entry = existing_rag.get(q_id, {}).get(model_name, {})

        direct_ok = direct_entry and not direct_entry.get("answer", "").startswith("[ERROR]")
        rag_ok = rag_entry and not rag_entry.get("answer", "").startswith("[ERROR]")

        if direct_ok and rag_ok:
            success_skipped += 1
        else:
            pending.append(q)
            if not direct_ok and direct_entry:
                error_skipped += 1
            if not rag_ok and rag_entry:
                error_skipped += 1

    return pending, success_skipped, error_skipped


# ============================================================
# 6. 每个模型的独立工作线程
# ============================================================

def run_model_pipeline(
    model_name: str,
    config: dict,
    questions: List[dict],
    doc_map: dict,
    doc_ids: List[str],
    doc_embs: List[List[float]],
    results_lock: threading.Lock,
    direct_results: dict,
    rag_results: dict,
    direct_existing: dict,
    rag_existing: dict,
):
    """
    每个模型独立运行。先加载已有成功结果，只跑缺失/失败的条目。
    """
    # ---- 复制已有成功结果 ----
    copy_success = 0
    for q in questions:
        q_id = q["id"]
        # Direct: 已有成功则复制
        d_entry = direct_existing.get(q_id, {}).get(model_name)
        if d_entry and not d_entry.get("answer", "").startswith("[ERROR]"):
            with results_lock:
                if q_id not in direct_results:
                    direct_results[q_id] = {}
                direct_results[q_id][model_name] = d_entry
            copy_success += 1
        # RAG: 已有成功则复制
        r_entry = rag_existing.get(q_id, {}).get(model_name)
        if r_entry and not r_entry.get("answer", "").startswith("[ERROR]"):
            with results_lock:
                if q_id not in rag_results:
                    rag_results[q_id] = {}
                rag_results[q_id][model_name] = r_entry
            copy_success += 1

    # ---- 确定需要新跑的问题 ----
    pending, success_skip, _ = identify_pending_questions(
        questions, model_name, direct_existing, rag_existing
    )

    logger.info(f"[Model:{model_name}] 已复制 {copy_success} 条成功结果，需新跑 {len(pending)} 个问题 (跳过 {success_skip} 个成功)")

    if not pending:
        logger.info(f"[Model:{model_name}] 无需处理，全部已有成功结果")
        return

    model_start = time.time()

    def process_one_question(q_data: dict) -> Tuple[str, dict, dict]:
        q_id = q_data["id"]
        question = q_data.get("question_rewrite") or q_data.get("question_original", "")

        # 从缓存获取问题向量
        query_emb = embed_cache.get_query_embedding(q_id)
        if query_emb is None:
            logger.error(f"[Model:{model_name}] 问题 {q_id} 的向量未缓存！")
            query_emb = [0.0] * len(doc_embs[0])

        # Top-K 检索
        top_k = retrieve_top_k(query_emb, doc_ids, doc_embs, k=TOP_K)
        retrieved_doc_ids = [doc_id for doc_id, _ in top_k]
        retrieved_docs = [doc_map[doc_id] for doc_id in retrieved_doc_ids]
        retrieved_scores = [round(score, 4) for _, score in top_k]

        # Direct 调用
        prompt_d = build_prompt_direct(question)
        answer_d, time_d = call_model(config, prompt_d)

        # RAG 调用
        prompt_r = build_prompt_rag(question, retrieved_docs)
        answer_r, time_r = call_model(config, prompt_r)

        direct_entry = {"answer": answer_d, "time": round(time_d, 2)}
        rag_entry = {
            "answer": answer_r, "time": round(time_r, 2),
            "retrieved_docs": retrieved_doc_ids,
            "retrieval_scores": retrieved_scores,
            "retrieved_content": [doc[:200] + "..." if len(doc) > 200 else doc for doc in retrieved_docs],
        }
        return q_id, direct_entry, rag_entry

    # 多线程处理待跑问题
    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS_PER_MODEL) as executor:
        futures = {executor.submit(process_one_question, q): q["id"] for q in pending}

        for future in as_completed(futures):
            q_id, direct_entry, rag_entry = future.result()
            with results_lock:
                if q_id not in direct_results:
                    direct_results[q_id] = {}
                if q_id not in rag_results:
                    rag_results[q_id] = {}
                direct_results[q_id][model_name] = direct_entry
                rag_results[q_id][model_name] = rag_entry

            completed += 1
            if completed % 10 == 0:
                logger.info(f"[Model:{model_name}] 进度 {completed}/{len(pending)}")

    elapsed = time.time() - model_start
    logger.info(f"[Model:{model_name}] 完成: 新跑 {completed}/{len(pending)}, 耗时 {elapsed:.2f}s")


# ============================================================
# 7. 失败重试
# ============================================================

def collect_failures(results: Dict[str, dict]) -> List[Tuple[str, str]]:
    failures = []
    for q_id, model_map in results.items():
        for model_name, entry in model_map.items():
            answer = entry.get("answer", "")
            if isinstance(answer, str) and answer.startswith("[ERROR]"):
                failures.append((q_id, model_name))
    return failures


def retry_single_entry(
    q_id: str, model_name: str, questions_map: dict,
    doc_map: dict, doc_ids: List[str], doc_embs: List[List[float]], mode: str
) -> Tuple[str, str, dict]:
    config = MODEL_CONFIGS[model_name]
    q_data = questions_map.get(q_id, {})
    question = q_data.get("question_rewrite") or q_data.get("question_original", "")

    start = time.time()
    try:
        if mode == "direct":
            prompt = build_prompt_direct(question)
            answer, elapsed = call_model(config, prompt)
            entry = {"answer": answer, "time": round(elapsed, 2)}
        else:
            query_emb = embed_cache.get_query_embedding(q_id)
            if query_emb is None:
                query_emb = [0.0] * len(doc_embs[0])
            top_k = retrieve_top_k(query_emb, doc_ids, doc_embs, k=TOP_K)
            retrieved_doc_ids = [doc_id for doc_id, _ in top_k]
            retrieved_docs = [doc_map[doc_id] for doc_id in retrieved_doc_ids]
            retrieved_scores = [round(score, 4) for _, score in top_k]

            prompt = build_prompt_rag(question, retrieved_docs)
            answer, elapsed = call_model(config, prompt)
            entry = {
                "answer": answer, "time": round(elapsed, 2),
                "retrieved_docs": retrieved_doc_ids,
                "retrieval_scores": retrieved_scores,
                "retrieved_content": [doc[:200] + "..." if len(doc) > 200 else doc for doc in retrieved_docs],
            }

        status = "✅成功" if not answer.startswith("[ERROR]") else "❌仍失败"
        logger.info(f"  [Retry] {model_name} | {q_id} | {mode} | {status} | {time.time()-start:.2f}s")
        return q_id, model_name, entry
    except Exception as e:
        logger.error(f"  [Retry] {model_name} | {q_id} | {mode} | 异常: {e}")
        error_entry = {"answer": f"[ERROR] Retry exception: {str(e)[:100]}", "time": round(time.time() - start, 2)}
        if mode == "rag":
            error_entry.update({"retrieved_docs": [], "retrieval_scores": [], "retrieved_content": []})
        return q_id, model_name, error_entry


def retry_all_failures(
    direct_results: Dict[str, dict], rag_results: Dict[str, dict],
    questions: List[dict], doc_map: dict, doc_ids: List[str], doc_embs: List[List[float]]
):
    questions_map = {q["id"]: q for q in questions}

    for retry_round in range(1, MAX_RETRY_ROUNDS + 1):
        direct_failures = collect_failures(direct_results)
        rag_failures = collect_failures(rag_results)

        if not direct_failures and not rag_failures:
            logger.info(f"[Retry] 第 {retry_round} 轮: 无失败，结束")
            break

        total_fails = len(direct_failures) + len(rag_failures)
        logger.info(f"[Retry] ===== 第 {retry_round}/{MAX_RETRY_ROUNDS} 轮 ===== ({total_fails} 个失败)")

        if RETRY_DELAY_SECONDS > 0:
            logger.info(f"[Retry] 等待 {RETRY_DELAY_SECONDS}s...")
            time.sleep(RETRY_DELAY_SECONDS)

        retry_tasks = []
        for q_id, model_name in direct_failures:
            retry_tasks.append((q_id, model_name, "direct", direct_results))
        for q_id, model_name in rag_failures:
            retry_tasks.append((q_id, model_name, "rag", rag_results))

        success_count = 0
        with ThreadPoolExecutor(max_workers=RETRY_MAX_WORKERS) as executor:
            futures = {
                executor.submit(retry_single_entry, q_id, model_name, questions_map, doc_map, doc_ids, doc_embs, mode)
                : (q_id, model_name, mode, target_dict)
                for q_id, model_name, mode, target_dict in retry_tasks
            }

            for future in as_completed(futures):
                q_id, model_name, mode, target_dict = futures[future]
                q_id_r, model_name_r, new_entry = future.result()
                if q_id_r in target_dict and model_name_r in target_dict[q_id_r]:
                    target_dict[q_id_r][model_name_r] = new_entry
                    if not new_entry["answer"].startswith("[ERROR]"):
                        success_count += 1

        still_fail = total_fails - success_count
        logger.info(f"[Retry] 第 {retry_round} 轮: ✅{success_count} 修复, ❌{still_fail} 仍失败")

    final = len(collect_failures(direct_results)) + len(collect_failures(rag_results))
    logger.info(f"[Retry] 最终失败: {final}")


# ============================================================
# 8. 主函数
# ============================================================

def main():
    total_start = time.time()

    logger.info("=" * 70)
    logger.info("RAG Experiment - 断点续跑 + 失败重试")
    logger.info("=" * 70)
    logger.info(f"嵌入模型: {EMBED_MODEL}")
    logger.info(f"Top-K: {TOP_K}")
    logger.info(f"模型数: {len(MODEL_CONFIGS)}")
    logger.info(f"每模型并发: {MAX_WORKERS_PER_MODEL}")
    logger.info(f"最大重试轮数: {MAX_RETRY_ROUNDS}")
    logger.info(f"重试间隔: {RETRY_DELAY_SECONDS}s")
    logger.info("=" * 70)

    # ---- [1/6] 加载数据 ----
    logger.info("[1/6] 加载数据...")
    if not os.path.exists(DOCUMENTS_PATH):
        logger.error(f"文档文件不存在: {DOCUMENTS_PATH}"); return
    if not os.path.exists(QUESTIONS_PATH):
        logger.error(f"问题文件不存在: {QUESTIONS_PATH}"); return

    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
        documents_raw = json.load(f)
    doc_ids = list(documents_raw.keys())
    doc_contents = [documents_raw[k] for k in doc_ids]
    doc_map = {k: documents_raw[k] for k in doc_ids}
    logger.info(f"  文档: {len(doc_ids)} 篇")

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)
    logger.info(f"  问题: {len(questions)} 个")

    # ---- [2/6] 读取已有进度 ----
    logger.info("[2/6] 读取已有结果进度...")
    direct_existing = load_existing_results(OUTPUT_DIRECT)
    rag_existing = load_existing_results(OUTPUT_RAG)

    # ---- [3/6] 预计算向量 ----
    logger.info(f"[3/6] 预计算所有文档向量 ({EMBED_MODEL})...")
    batch_size = 6
    all_doc_embs = []
    for i in range(0, len(doc_contents), batch_size):
        batch = doc_contents[i:i + batch_size]
        embs = get_embeddings_batch(batch, desc=f"文档批次 {i//batch_size + 1}")
        all_doc_embs.extend(embs)
        time.sleep(0.2)
    embed_cache.cache_doc_embeddings(doc_ids, all_doc_embs)
    logger.info(f"  文档向量: {len(all_doc_embs)} 个")

    logger.info(f"[3/6] 预计算所有问题向量 ({EMBED_MODEL})...")
    question_texts = [q.get("question_rewrite") or q.get("question_original", "") for q in questions]
    q_ids = [q["id"] for q in questions]
    all_query_embs = []
    for i in range(0, len(question_texts), batch_size):
        batch = question_texts[i:i + batch_size]
        embs = get_embeddings_batch(batch, desc=f"问题批次 {i//batch_size + 1}")
        all_query_embs.extend(embs)
        time.sleep(0.2)
    embed_cache.cache_query_embeddings(q_ids, all_query_embs)
    logger.info(f"  问题向量: {len(all_query_embs)} 个")

    # ---- [4/6] 每个模型独立开线程（只跑缺失/失败的）----
    logger.info(f"[4/6] 启动 {len(MODEL_CONFIGS)} 个模型独立线程...")
    results_lock = threading.Lock()
    direct_results: Dict[str, dict] = {}
    rag_results: Dict[str, dict] = {}

    # ---- 启动自动保存守护线程（每5分钟） ----
    def _periodic_save(lock, interval=300):
        def _assemble(q_list, result_map):
            output = []
            for q in q_list:
                q_id = q["id"]
                entry = {
                    "question_id": q_id,
                    "question": q.get("question_rewrite") or q.get("question_original", ""),
                    "gold_answer": q.get("gold_answer", ""),
                    "category": q.get("category", ""),
                    "model": result_map.get(q_id, {}),
                }
                output.append(entry)
            return output
        while True:
            time.sleep(interval)
            with lock:
                all_direct = _assemble(questions, direct_results)
                all_rag = _assemble(questions, rag_results)
            try:
                with open(OUTPUT_DIRECT, "w", encoding="utf-8") as f:
                    json.dump(all_direct, f, ensure_ascii=False, indent=2)
                with open(OUTPUT_RAG, "w", encoding="utf-8") as f:
                    json.dump(all_rag, f, ensure_ascii=False, indent=2)
                logger.info(f"[AutoSave] Saved {len(all_direct)} direct, {len(all_rag)} rag entries")
            except Exception as e:
                logger.error(f"[AutoSave] Failed: {e}")

    save_thread = threading.Thread(
        target=_periodic_save, args=(results_lock,), daemon=True, name="AutoSave"
    )
    save_thread.start()
    logger.info("  AutoSave thread started (every 5 min)")

    model_threads = []
    for model_name, config in MODEL_CONFIGS.items():
        t = threading.Thread(
            target=run_model_pipeline,
            args=(model_name, config, questions, doc_map, doc_ids, all_doc_embs,
                  results_lock, direct_results, rag_results,
                  direct_existing, rag_existing),
            name=f"Thread-{model_name}"
        )
        model_threads.append(t)
        t.start()
        logger.info(f"  启动线程: {t.name}")

    for t in model_threads:
        t.join()
        logger.info(f"  线程完成: {t.name}")

    # ---- [5/6] 失败重试 ----
    logger.info("[5/6] 检查并重试失败条目...")
    retry_all_failures(direct_results, rag_results, questions, doc_map, doc_ids, all_doc_embs)

    # ---- [6/6] 组装并保存 ----
    logger.info("[6/6] 组装结果并保存...")

    def assemble(q_list: list, result_map: dict) -> list:
        output = []
        for q in q_list:
            q_id = q["id"]
            entry = {
                "question_id": q_id,
                "question": q.get("question_rewrite") or q.get("question_original", ""),
                "gold_answer": q.get("gold_answer", ""),
                "category": q.get("category", ""),
                "model": result_map.get(q_id, {}),
            }
            output.append(entry)
        return output

    all_direct = assemble(questions, direct_results)
    all_rag = assemble(questions, rag_results)

    with open(OUTPUT_DIRECT, "w", encoding="utf-8") as f:
        json.dump(all_direct, f, ensure_ascii=False, indent=2)
    logger.info(f"  ✅ {OUTPUT_DIRECT} ({len(all_direct)} 条)")

    with open(OUTPUT_RAG, "w", encoding="utf-8") as f:
        json.dump(all_rag, f, ensure_ascii=False, indent=2)
    logger.info(f"  ✅ {OUTPUT_RAG} ({len(all_rag)} 条)")

    # 最终统计
    total_elapsed = time.time() - total_start
    final_direct_fail = len(collect_failures(direct_results))
    final_rag_fail = len(collect_failures(rag_results))
    logger.info("\n" + "=" * 70)
    logger.info("实验完成!")
    logger.info("=" * 70)
    logger.info(f"总耗时: {total_elapsed:.2f}s ({total_elapsed/60:.2f}分钟)")
    logger.info(f"问题数: {len(questions)} | 模型数: {len(MODEL_CONFIGS)}")
    logger.info(f"最终失败: Direct={final_direct_fail}, RAG={final_rag_fail}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
