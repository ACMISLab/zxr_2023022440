#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG Experiment Evaluation Script
使用 deepseek-v3.2 (阿里云百炼) 评估模型回答正确率
对比 Direct 和 RAG 两种模式的准确率
"""

import json
import os
import time
import logging
import sys
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional
from openai import OpenAI

# ============================================================
# 0. 配置区域
# ============================================================

# ---- 输入文件 ----
RESULTS_DIRECT = "repDouble/results_direct_run2.json"  # 纯模型回答结果
RESULTS_RAG = "repDouble/results_rag_run2.json"         # RAG增强回答结果

# ---- 输出文件 ----
EVAL_OUTPUT = "repDouble/evaluation_results_run2.json"   # 详细评估结果
EVAL_SUMMARY = "repDouble/evaluation_summary_run2.json"  # 准确率汇总

# ---- 评估模型配置 (阿里云百炼 deepseek-v3.2) ----
EVAL_MODEL_KEY = "REDACTED_API_KEY"
EVAL_MODEL_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EVAL_MODEL_ID = "deepseek-v3.2"

# ---- 并发配置 ----
MAX_WORKERS = 8  # 评估并发数

# ---- 日志配置 ----
LOG_LEVEL = logging.INFO
LOG_FILE = "repDouble/eval_run2.log"

# ============================================================
# 日志设置
# ============================================================


def setup_logging(log_file: str = LOG_FILE, level: int = LOG_LEVEL) -> logging.Logger:
    """配置日志：同时输出到控制台和文件"""
    logger = logging.getLogger("RAGEval")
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
# 1. 评估模型客户端
# ============================================================

logger.info("初始化评估模型客户端...")

_eval_client = OpenAI(
    base_url=EVAL_MODEL_URL,
    api_key=EVAL_MODEL_KEY,
)


# ============================================================
# 2. 评估函数
# ============================================================

def build_eval_prompt(question: str, gold_answer: str, model_answer: str) -> List[dict]:
    """
    构建评估 prompt。
    让评估模型判断 model_answer 是否包含与 gold_answer 一致的关键信息。
    """
    # 过滤掉错误回答
    if model_answer.startswith("[ERROR]"):
        return None

    system_prompt = (
        "You are an expert evaluator in astronomy. "
        "Your task is to judge whether a model's answer correctly answers the question, "
        "by comparing it against the gold (reference) answer.\n\n"
        "Rules:\n"
        "1. If the model answer contains the key information from the gold answer (or equivalent), judge as CORRECT.\n"
        "2. If the model answer is wrong, incomplete in a critical way, or contradicts the gold answer, judge as INCORRECT.\n"
        "3. Partial credit is NOT given — output only true (correct) or false (incorrect).\n"
        "4. Respond ONLY with a JSON object in the format: {\"correct\": true/false, \"reason\": \"brief explanation\"}"
    )

    user_prompt = (
        f"Question: {question}\n\n"
        f"Gold Answer (reference): {gold_answer}\n\n"
        f"Model Answer: {model_answer}\n\n"
        f"Is the Model Answer correct? Respond with JSON only."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def evaluate_answer(question: str, gold_answer: str, model_answer: str, max_retries: int = 3) -> Tuple[bool, str]:
    """
    调用 deepseek-v3.2 评估单个回答。
    返回: (is_correct: bool, reason: str)
    """
    # 如果模型调用本身报错
    if model_answer.startswith("[ERROR]"):
        logger.debug(f"  [Eval] 模型回答为错误信息，直接判为 incorrect")
        return False, f"Model generation failed: {model_answer[:100]}"

    messages = build_eval_prompt(question, gold_answer, model_answer)
    if messages is None:
        return False, "Invalid model answer (ERROR)"

    for attempt in range(max_retries):
        try:
            resp = _eval_client.chat.completions.create(
                model=EVAL_MODEL_ID,
                messages=messages,
                temperature=0.0,  # 确定性输出
            )
            raw_content = resp.choices[0].message.content or ""

            # 解析 JSON
            result = _parse_eval_json(raw_content)
            if result is not None:
                correct = bool(result.get("correct", False))
                reason = result.get("reason", "No reason provided")
                logger.debug(f"  [Eval] 评估结果: correct={correct}, reason={reason[:60]}")
                return correct, reason

            # JSON 解析失败，重试
            logger.warning(f"  [Eval] JSON 解析失败，重试 ({attempt + 1}/{max_retries}): {raw_content[:100]}")

        except Exception as e:
            logger.warning(f"  [Eval] 调用失败，重试 ({attempt + 1}/{max_retries}): {e}")
            time.sleep(1)

    # 所有重试失败，保守判为 incorrect
    logger.error(f"  [Eval] 评估调用 {max_retries} 次均失败，判为 incorrect")
    return False, "Evaluation API failed after retries"


def _parse_eval_json(raw: str) -> Optional[dict]:
    """
    从模型输出中解析 JSON。
    模型可能输出 markdown code block 或直接 JSON。
    """
    import re

    # 去掉可能的 markdown code block
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    # 尝试直接解析
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 尝试用正则提取 JSON 对象
    match = re.search(r'\{[^{}]*"correct"[^{}]*\}', cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # 尝试查找更大的 JSON 块
    match = re.search(r'\{.*"correct".*\}', cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


# ============================================================
# 3. 批量评估
# ============================================================

def evaluate_single_entry(entry: dict, mode: str) -> dict:
    """
    评估单个问题条目下的所有模型回答。
    mode: "direct" 或 "rag"
    返回: {"question_id": ..., "question": ..., "gold_answer": ..., "evaluations": {model_name: {correct, reason, answer, time}}}
    """
    q_id = entry.get("question_id", "unknown")
    question = entry.get("question", "")
    gold_answer = entry.get("gold_answer", "")
    category = entry.get("category", "")

    logger.info(f"[Eval] 评估问题: {q_id} (mode={mode})")

    evaluations = {}
    model_results = entry.get("model", {})

    # 串行评估该问题下的所有模型（避免评估API过载）
    for model_name, result in model_results.items():
        answer_key = "answer"
        if answer_key not in result:
            logger.warning(f"  [Eval] {model_name} 没有 answer 字段，跳过")
            continue

        model_answer = result[answer_key]

        # 跳过网络错误条目（不计入统计）
        if isinstance(model_answer, str) and model_answer.startswith("[ERROR]"):
            logger.info(f"  [Eval] ⏭️  {model_name}: 网络错误，跳过不计入统计 | {model_answer[:80]}")
            evaluations[model_name] = {
                "correct": None,  # None 表示跳过/不计入
                "reason": f"Skipped (network error): {model_answer[:100]}",
                "answer": model_answer[:200] if len(model_answer) > 200 else model_answer,
                "eval_time": 0,
                "skipped": True,
            }
            continue

        eval_start = time.time()

        try:
            is_correct, reason = evaluate_answer(question, gold_answer, model_answer)
            eval_time = time.time() - eval_start

            evaluations[model_name] = {
                "correct": is_correct,
                "reason": reason,
                "answer": model_answer[:200] + "..." if len(model_answer) > 200 else model_answer,
                "eval_time": round(eval_time, 2),
                "skipped": False,
            }
            status = "✅" if is_correct else "❌"
            logger.info(f"  [Eval] {status} {model_name}: {reason[:60]}")

        except Exception as e:
            logger.error(f"  [Eval] ❌ {model_name} 评估异常: {e}")
            evaluations[model_name] = {
                "correct": False,
                "reason": f"Evaluation exception: {str(e)[:100]}",
                "answer": model_answer[:200] if len(model_answer) > 200 else model_answer,
                "eval_time": -1,
                "skipped": False,
            }

    return {
        "question_id": q_id,
        "question": question,
        "gold_answer": gold_answer,
        "category": category,
        "mode": mode,
        "evaluations": evaluations,
    }


def evaluate_all(data: list, mode: str, max_workers: int = MAX_WORKERS) -> list:
    """
    批量评估所有问题。
    每个问题内部串行评估所有模型，问题之间并行。
    """
    logger.info(f"[Batch] 开始批量评估: {mode}, 问题数={len(data)}, 并发={max_workers}")

    results = []
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(evaluate_single_entry, entry, mode): i for i, entry in enumerate(data)}

        for future in as_completed(futures):
            idx = futures[future]
            try:
                result = future.result()
                results.append(result)
                completed += 1
                if completed % 10 == 0 or completed == len(data):
                    logger.info(f"[Batch] 进度: {completed}/{len(data)} 完成")
            except Exception as e:
                logger.error(f"[Batch] 问题 {idx} 评估失败: {e}")

    # 按原始顺序排序
    results.sort(key=lambda x: x["question_id"])
    logger.info(f"[Batch] {mode} 评估完成: {len(results)} 个问题")
    return results


# ============================================================
# 4. 统计准确率
# ============================================================

def compute_accuracy(eval_results: list) -> dict:
    """
    从评估结果中计算每个模型的准确率。
    网络错误条目（skipped=True, correct=None）不计入总数。
    返回: {model_name: {"correct": int, "total": int, "skipped": int, "accuracy": float}}
    """
    stats = {}

    for entry in eval_results:
        for model_name, eval_data in entry.get("evaluations", {}).items():
            # 跳过网络错误条目（不计入统计）
            if eval_data.get("skipped", False):
                if model_name not in stats:
                    stats[model_name] = {"correct": 0, "total": 0, "skipped": 0}
                stats[model_name]["skipped"] = stats[model_name].get("skipped", 0) + 1
                continue

            if model_name not in stats:
                stats[model_name] = {"correct": 0, "total": 0, "skipped": 0}
            stats[model_name]["total"] += 1
            if eval_data.get("correct", False):
                stats[model_name]["correct"] += 1

    # 计算准确率
    summary = {}
    for model_name, data in sorted(stats.items()):
        accuracy = data["correct"] / data["total"] if data["total"] > 0 else 0.0
        summary[model_name] = {
            "correct": data["correct"],
            "total": data["total"],
            "skipped": data.get("skipped", 0),
            "accuracy": round(accuracy, 4),
            "accuracy_pct": f"{accuracy * 100:.2f}%",
        }

    return summary


# ============================================================
# 5. 主函数
# ============================================================

def main():
    total_start = time.time()

    logger.info("=" * 70)
    logger.info("RAG Experiment Evaluation - 答案正确率评估")
    logger.info("=" * 70)
    logger.info(f"评估模型: {EVAL_MODEL_ID} (阿里云百炼)")
    logger.info(f"输入文件: {RESULTS_DIRECT}, {RESULTS_RAG}")
    logger.info(f"输出文件: {EVAL_OUTPUT}, {EVAL_SUMMARY}")
    logger.info(f"并发数: {MAX_WORKERS}")
    logger.info("=" * 70)

    # ---- 检查文件 ----
    if not os.path.exists(RESULTS_DIRECT):
        logger.error(f"文件不存在: {RESULTS_DIRECT}")
        return
    if not os.path.exists(RESULTS_RAG):
        logger.error(f"文件不存在: {RESULTS_RAG}")
        return

    # ---- 加载数据 ----
    logger.info("[1/4] 加载实验结果...")
    with open(RESULTS_DIRECT, "r", encoding="utf-8") as f:
        direct_data = json.load(f)
    with open(RESULTS_RAG, "r", encoding="utf-8") as f:
        rag_data = json.load(f)
    logger.info(f"[1/4] Direct结果: {len(direct_data)} 条, RAG结果: {len(rag_data)} 条")

    # ---- 评估 Direct 模式 ----
    logger.info("[2/4] 评估 Direct (纯模型) 模式...")
    eval_direct = evaluate_all(direct_data, mode="direct")

    # ---- 评估 RAG 模式 ----
    logger.info("[3/4] 评估 RAG 模式...")
    eval_rag = evaluate_all(rag_data, mode="rag")

    # ---- 合并结果 ----
    logger.info("[4/4] 统计准确率...")
    summary_direct = compute_accuracy(eval_direct)
    summary_rag = compute_accuracy(eval_rag)

    # 合并 summary
    all_models = set(list(summary_direct.keys()) + list(summary_rag.keys()))
    combined_summary = {}
    for model in sorted(all_models):
        combined_summary[model] = {
            "direct": summary_direct.get(model, {"correct": 0, "total": 0, "accuracy": 0.0, "accuracy_pct": "0.00%"}),
            "rag": summary_rag.get(model, {"correct": 0, "total": 0, "accuracy": 0.0, "accuracy_pct": "0.00%"}),
        }

    # ---- 保存详细结果 ----
    full_output = {
        "eval_model": EVAL_MODEL_ID,
        "eval_time": datetime.now().isoformat(),
        "direct": eval_direct,
        "rag": eval_rag,
    }
    with open(EVAL_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(full_output, f, ensure_ascii=False, indent=2)
    logger.info(f"[4/4] ✅ 详细评估结果: {EVAL_OUTPUT}")

    # ---- 保存汇总 ----
    summary_output = {
        "eval_model": EVAL_MODEL_ID,
        "eval_time": datetime.now().isoformat(),
        "results": combined_summary,
    }
    with open(EVAL_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary_output, f, ensure_ascii=False, indent=2)
    logger.info(f"[4/4] ✅ 准确率汇总: {EVAL_SUMMARY}")

    # ---- 打印汇总表格 ----
    total_elapsed = time.time() - total_start
    logger.info("\n" + "=" * 70)
    logger.info("评估完成!")
    logger.info("=" * 70)
    logger.info(f"总耗时: {total_elapsed:.2f}s ({total_elapsed/60:.2f}分钟)")
    logger.info("")
    logger.info("模型准确率汇总:")
    logger.info(f"{'-' * 75}")
    logger.info(f"{'Model':<18} {'Direct Acc':>10} {'RAG Acc':>10} {'Improve':>10} {'Skipped':>12}")
    logger.info(f"{'-' * 75}")

    for model, data in combined_summary.items():
        direct_acc = data["direct"]["accuracy_pct"]
        rag_acc = data["rag"]["accuracy_pct"]
        direct_num = data["direct"]["accuracy"]
        rag_num = data["rag"]["accuracy"]
        improvement = (rag_num - direct_num) * 100
        imp_str = f"+{improvement:.2f}%" if improvement > 0 else f"{improvement:.2f}%"
        # 统计该模型的 skipped 总数
        skipped_direct = data["direct"].get("skipped", 0)
        skipped_rag = data["rag"].get("skipped", 0)
        skipped_str = f"D:{skipped_direct}+R:{skipped_rag}" if (skipped_direct or skipped_rag) else "-"
        logger.info(f"{model:<18} {direct_acc:>10} {rag_acc:>10} {imp_str:>10} {skipped_str:>12}")

    logger.info(f"{'-' * 75}")
    logger.info("注: Skipped = 网络错误条目，不计入准确率统计")
    logger.info("")
    logger.info("文件输出:")
    logger.info(f"  详细评估: {EVAL_OUTPUT}")
    logger.info(f"  准确率汇总: {EVAL_SUMMARY}")
    logger.info(f"  日志文件: {LOG_FILE}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
