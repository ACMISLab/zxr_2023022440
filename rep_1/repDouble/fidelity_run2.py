#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG Fidelity & Recall Evaluation Script
推理保真度 (RFS) + 证据召回率 (Recall) 评估
使用单个模型的 RAG 结果进行评估

评估模型: deepseek-v3.2 (阿里云百炼)
"""

import json
import os
import sys
import time
import logging
import re
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional, Set
from openai import OpenAI

# ============================================================
# 0. 配置区域
# ============================================================

# ---- 输入文件 ----
RESULTS_RAG = "repDouble/results_rag_run2.json"      # RAG实验结果（需包含retrieved_docs）
QUESTIONS_PATH = "astroRAG600.json"  # 原始问答数据（含evidence）

# ---- 输出文件 ----
OUTPUT_FIDELITY_RECALL = "repDouble/evaluation_fidelity_recall_run2.json"
OUTPUT_SUMMARY = "repDouble/fidelity_recall_summary_run2.json"

# ---- 评估模型配置 (deepseek-v3.2 阿里云百炼) ----
EVAL_CLIENT = OpenAI(
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="REDACTED_API_KEY",
)
EVAL_MODEL_ID = "deepseek-v3.2"

# ---- 目标模型 ----
# 从RAG结果中选取哪个模型进行评估，可选值与实验脚本中的MODEL_CONFIGS键名一致
TARGET_MODEL = "deepseek-v3.1"  # 修改此处以切换评估目标模型

# ---- 并发配置 ----
MAX_WORKERS = 2  # 推理保真度评估并发数（与正确率评估同时跑，降低避免限流）

# ---- 日志配置 ----
LOG_LEVEL = logging.INFO
LOG_FILE = "repDouble/eval_fidelity_run2.log"

# ============================================================
# 日志设置
# ============================================================


def setup_logging(log_file: str = LOG_FILE, level: int = LOG_LEVEL) -> logging.Logger:
    logger = logging.getLogger("FidelityEval")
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
# 1. 证据召回率 (Evidence Recall) 计算
# ============================================================

def extract_gold_evidence_set(evidence: dict) -> Set[str]:
    """
    从标准证据中提取黄金证据集合 Gi。
    兼容字段缺失的情况：有些问题可能没有 retrieved_params / reasoning_chain。
    但所有问题都有 evidence 字段。
    """
    gold_set = set()

    # 防御：如果 evidence 不是 dict，返回空集
    if not isinstance(evidence, dict):
        logger.warning("  [Recall] evidence 不是字典，返回空证据集")
        return gold_set

    # 1. 提取 retrieved_params 中的参数值（可能不存在）
    retrieved_params = evidence.get("retrieved_params")
    if isinstance(retrieved_params, dict) and retrieved_params:
        for key, value in retrieved_params.items():
            gold_set.add(str(key).lower().strip())
            val_str = str(value).lower().strip()
            gold_set.add(val_str)
            # 对复合值进行拆分
            if " " in val_str:
                for part in val_str.split():
                    gold_set.add(part.strip())
    else:
        logger.debug("  [Recall] 该问题无 retrieved_params")

    # 2. 提取 reasoning_chain 中的关键实体（可能不存在）
    reasoning_chain = evidence.get("reasoning_chain")
    if isinstance(reasoning_chain, list) and reasoning_chain:
        for step in reasoning_chain:
            step_str = str(step).lower().strip()
            if "->" in step_str:
                parts = step_str.split("->")
                for part in parts:
                    gold_set.add(part.strip())
    else:
        logger.debug("  [Recall] 该问题无 reasoning_chain")

    # 过滤空字符串
    gold_set = {g for g in gold_set if g and len(g) > 0}
    return gold_set


def compute_evidence_recall(gold_set: Set[str], retrieved_docs: List[str]) -> float:
    """
    计算证据召回率 Recall = |Gi ∩ Ri| / |Gi|
    Ri: 检索到的文档内容中是否包含 Gi 中的关键信息
    """
    if not gold_set:
        return 0.0

    # 将所有检索文档合并为一个长文本，统一小写
    retrieved_text = " ".join(retrieved_docs).lower()

    hit_count = 0
    hit_details = {}
    for gold_item in gold_set:
        # 检查 gold_item 是否出现在检索文档中
        if gold_item in retrieved_text:
            hit_count += 1
            hit_details[gold_item] = True
        else:
            hit_details[gold_item] = False

    recall = hit_count / len(gold_set) if gold_set else 0.0
    return recall, hit_details


# ============================================================
# 2. 推理保真度 (Reasoning Fidelity Score) 评估
# ============================================================


def build_fidelity_prompt(
    question: str,
    evidence: dict,
    model_answer: str
) -> List[dict]:
    """
    构建推理保真度评估的 prompt。
    严格遵循用户提供的评分提示词模板。
    兼容字段缺失：retrieved_params / calculation_formula / reasoning_chain 可能不全。
    """
    # 防御：如果 evidence 不是 dict，用空值填充
    if not isinstance(evidence, dict):
        evidence = {}
        logger.debug("  [Fidelity] evidence 不是字典，使用空值")

    # 提取证据信息（兼容缺失字段）
    params = evidence.get("retrieved_params") or {}
    formula = evidence.get("calculation_formula") or "N/A"
    reasoning_steps = evidence.get("reasoning_chain") or []

    # 将推理步骤格式化为编号列表
    if reasoning_steps:
        steps_str = "\n".join([f"   {i+1}. {step}" for i, step in enumerate(reasoning_steps)])
    else:
        steps_str = "   (No standard reasoning steps provided for this question)"

    params_json = json.dumps(params, ensure_ascii=False)

    system_prompt = (
        "You are an expert logic evaluator for astronomical and knowledge-based QA. "
        "Your task is to compare the [Model Answer] with the [Gold Evidence Chain] to evaluate the reasoning process."
    )

    user_prompt = f"""Input Data:
----------------
[Question]: {question}
[Gold Evidence Chain]:
1. Retrieved Params (Ground Truth): {params_json}
2. Calculation Formula: {formula}
3. Reasoning Steps: 
{steps_str}
[Model Answer]: 
{model_answer}
----------------
Evaluation Criteria:
1. Grounding (0 or 1): Did the model explicitly use retrieved values or specific entities mentioned in the Gold Params? (Score 0 if it hallucinated values or used internal memory when retrieval was needed). If no params are provided, score 1 if the factual answer is correct based on general knowledge.
2. Logic (0 or 1): Is the reasoning path consistent with the Gold Steps? Did it follow the correct derivation order? If no steps are provided, score 1 if the reasoning is logically sound.
3. Calculation (0 or 1): If a formula is involved, is it applied correctly? If no calculation is needed (formula is "N/A"), score 1 if the factual derivation is correct.
Task:
Evaluate the reasoning fidelity.
Return ONLY a JSON object in the following format (do not output markdown code blocks if possible, just the raw JSON):
{{
"grounding_score": 0 or 1,
"logic_score": 0 or 1,
"calculation_score": 0 or 1,
"final_fidelity_score": <float between 0 and 1, e.g., 0.33, 0.66, 1.0>,
"reason": "<Short explanation of the scoring>"
}}"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _parse_fidelity_json(raw: str) -> Optional[dict]:
    """解析推理保真度的JSON输出"""
    cleaned = raw.strip()

    # 去掉 markdown code block
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    # 尝试直接解析
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # 正则提取JSON对象
    match = re.search(r'\{[^{}]*(?:"grounding_score"|"logic_score"|"calculation_score")[^{}]*\}', cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # 尝试匹配更大的JSON块
    match = re.search(r'\{.*"grounding_score".*\}', cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return None


def evaluate_fidelity(
    question: str,
    evidence: dict,
    model_answer: str,
    max_retries: int = 3
) -> Tuple[float, dict, bool]:
    """
    调用 deepseek-v3.2 评估推理保真度。
    返回: (final_fidelity_score, detail_dict, skipped)
    skipped=True 表示网络错误，不计入统计。
    """
    # 过滤错误回答（网络错误不计入统计）
    if model_answer.startswith("[ERROR]"):
        logger.info(f"  [Fidelity] ⏭️  网络错误，跳过不计入统计 | {model_answer[:80]}")
        return 0.0, {
            "grounding_score": 0,
            "logic_score": 0,
            "calculation_score": 0,
            "final_fidelity_score": 0.0,
            "reason": f"Skipped (network error): {model_answer[:100]}",
        }, True

    messages = build_fidelity_prompt(question, evidence, model_answer)

    for attempt in range(max_retries):
        try:
            resp = EVAL_CLIENT.chat.completions.create(
                model=EVAL_MODEL_ID,
                messages=messages,
                temperature=0.0,
            )
            raw_content = resp.choices[0].message.content or ""

            result = _parse_fidelity_json(raw_content)
            if result is not None:
                # 提取三个维度的分数
                gs = int(result.get("grounding_score", 0))
                ls = int(result.get("logic_score", 0))
                cs = int(result.get("calculation_score", 0))
                ffs = float(result.get("final_fidelity_score", 0.0))
                reason = result.get("reason", "No reason")

                detail = {
                    "grounding_score": gs,
                    "logic_score": ls,
                    "calculation_score": cs,
                    "final_fidelity_score": ffs,
                    "reason": reason,
                }
                logger.debug(
                    f"  [Fidelity] G={gs} L={ls} C={cs} FFS={ffs:.2f} | {reason[:50]}"
                )
                return ffs, detail, False

            logger.warning(
                f"  [Fidelity] JSON解析失败，重试 ({attempt+1}/{max_retries}): {raw_content[:80]}"
            )

        except Exception as e:
            logger.warning(f"  [Fidelity] 调用失败，重试 ({attempt+1}/{max_retries}): {e}")
            time.sleep(1)

    logger.error("  [Fidelity] 评估调用多次失败，返回0")
    return 0.0, {
        "grounding_score": 0,
        "logic_score": 0,
        "calculation_score": 0,
        "final_fidelity_score": 0.0,
        "reason": "Evaluation API failed after retries",
    }, False


# ============================================================
# 3. 单个问题评估
# ============================================================

def evaluate_single_question(
    q_data: dict,
    rag_entry: dict,
    target_model: str
) -> dict:
    """
    对单个问题评估 Recall 和 Fidelity。
    """
    q_id = q_data.get("id", "unknown")
    question = q_data.get("question_rewrite") or q_data.get("question_original", "")
    evidence = q_data.get("evidence", {})

    logger.info(f"{'='*50}")
    logger.info(f"[Eval] 评估问题: {q_id}")

    # ---- 1. 先获取目标模型的结果（包含检索到的文档内容） ----
    model_result = rag_entry.get("model", {}).get(target_model, {})
    model_answer = model_result.get("answer", "")

    # 获取该模型检索到的文档内容（在 model.{target_model} 子字段中）
    retrieved_contents = model_result.get("retrieved_content", [])
    retrieved_doc_ids = model_result.get("retrieved_docs", [])

    # ---- 2. 证据召回率 ----
    # 防御：如果 evidence 为空，Recall 直接为 0
    if not evidence or not isinstance(evidence, dict):
        logger.warning(f"  [Recall] 问题 {q_id} 的 evidence 为空，Recall=0")
        recall_score = 0.0
        hit_details = {}
        gold_set = set()
    else:
        gold_set = extract_gold_evidence_set(evidence)
        logger.info(f"  [Recall] 黄金证据集 Gi ({len(gold_set)} 项): {gold_set if len(gold_set) <= 10 else list(gold_set)[:10]}")

        if not gold_set:
            logger.warning(f"  [Recall] 黄金证据集为空（该问题无 params/steps），Recall=0")
            recall_score = 0.0
            hit_details = {}
        else:
            # 使用目标模型检索到的文档内容
            if not retrieved_contents:
                logger.warning(f"  [Recall] 无预存文档内容，检索文档ID: {retrieved_doc_ids}")

            recall_score, hit_details = compute_evidence_recall(gold_set, retrieved_contents)
            hits = sum(hit_details.values())
            logger.info(f"  [Recall] 召回率: {recall_score:.4f} ({hits}/{len(gold_set)})")

    # ---- 3. 推理保真度 ----

    skipped = False
    if not model_answer:
        logger.warning(f"  [Fidelity] 模型 {target_model} 无回答，跳过")
        fidelity_score = 0.0
        fidelity_detail = {
            "grounding_score": 0,
            "logic_score": 0,
            "calculation_score": 0,
            "final_fidelity_score": 0.0,
            "reason": "No model answer",
        }
    else:
        logger.info(f"  [Fidelity] 调用 {EVAL_MODEL_ID} 评估推理保真度...")
        fidelity_start = time.time()
        fidelity_score, fidelity_detail, skipped = evaluate_fidelity(
            question, evidence, model_answer
        )
        status = "⏭️ 跳过" if skipped else "评估完成"
        logger.info(
            f"  [Fidelity] {status}，耗时: {time.time()-fidelity_start:.2f}s | "
            f"FFS={fidelity_score:.2f} (G={fidelity_detail['grounding_score']} "
            f"L={fidelity_detail['logic_score']} C={fidelity_detail['calculation_score']})"
        )

    return {
        "question_id": q_id,
        "question": question,
        "target_model": target_model,
        "gold_answer": q_data.get("gold_answer", ""),
        "category": q_data.get("category", ""),
        # Recall
        "recall_score": recall_score,
        "gold_evidence_set": list(gold_set),
        "recall_hit_details": hit_details,
        # Fidelity
        "fidelity_score": fidelity_score,
        "fidelity_detail": fidelity_detail,
        "skipped": skipped,  # True = 网络错误，不计入统计
        "model_answer": model_answer[:300] + "..." if len(model_answer) > 300 else model_answer,
    }


# ============================================================
# 4. 主函数
# ============================================================

def main():
    total_start = time.time()

    logger.info("=" * 70)
    logger.info("RAG 推理保真度 & 证据召回率 评估")
    logger.info("=" * 70)
    logger.info(f"目标模型: {TARGET_MODEL}")
    logger.info(f"评估模型: {EVAL_MODEL_ID}")
    logger.info(f"RAG结果文件: {RESULTS_RAG}")
    logger.info(f"问题文件: {QUESTIONS_PATH}")
    logger.info("=" * 70)

    # ---- 加载数据 ----
    logger.info("[1/3] 加载数据...")

    if not os.path.exists(RESULTS_RAG):
        logger.error(f"文件不存在: {RESULTS_RAG}")
        return
    if not os.path.exists(QUESTIONS_PATH):
        logger.error(f"文件不存在: {QUESTIONS_PATH}")
        return

    with open(RESULTS_RAG, "r", encoding="utf-8") as f:
        rag_results = json.load(f)
    logger.info(f"[1/3] RAG结果加载: {len(rag_results)} 条")

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)
    logger.info(f"[1/3] 问答数据加载: {len(questions)} 条")

    # 检查目标模型是否存在
    sample_models = rag_results[0].get("model", {}).keys() if rag_results else set()
    if TARGET_MODEL not in sample_models:
        logger.error(
            f"目标模型 '{TARGET_MODEL}' 不在RAG结果中。可用模型: {list(sample_models)}"
        )
        return
    logger.info(f"[1/3] 目标模型 '{TARGET_MODEL}' 确认存在")

    # ---- 批量评估 ----
    logger.info(f"[2/3] 开始评估 Recall + Fidelity (并发={MAX_WORKERS})...")

    all_evaluations = []
    completed = 0

    # 构建 question_id -> rag_entry 映射
    rag_map = {entry.get("question_id", f"idx_{i}"): entry for i, entry in enumerate(rag_results)}

    def eval_task(q_data: dict):
        q_id = q_data.get("id", "")
        rag_entry = rag_map.get(q_id, {})
        if not rag_entry:
            logger.warning(f"[Eval] 问题 {q_id} 在RAG结果中未找到")
            return None
        return evaluate_single_question(q_data, rag_entry, TARGET_MODEL)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(eval_task, q): i for i, q in enumerate(questions)}

        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                all_evaluations.append(result)
            completed += 1
            if completed % 10 == 0 or completed == len(questions):
                logger.info(f"[2/3] 进度: {completed}/{len(questions)}")

    # 按question_id排序
    all_evaluations.sort(key=lambda x: x["question_id"])
    logger.info(f"[2/3] 评估完成: {len(all_evaluations)} 个问题")

    # ---- 统计汇总 ----
    logger.info("[3/3] 统计汇总...")

    # 过滤掉网络错误条目（skipped=True 不计入统计）
    valid_evaluations = [e for e in all_evaluations if not e.get("skipped", False)]
    skipped_count = len(all_evaluations) - len(valid_evaluations)
    logger.info(f"  有效条目: {len(valid_evaluations)}，跳过(网络错误): {skipped_count}")

    if valid_evaluations:
        avg_recall = sum(e["recall_score"] for e in valid_evaluations) / len(valid_evaluations)
        avg_fidelity = sum(e["fidelity_score"] for e in valid_evaluations) / len(valid_evaluations)
        avg_grounding = sum(e["fidelity_detail"]["grounding_score"] for e in valid_evaluations) / len(valid_evaluations)
        avg_logic = sum(e["fidelity_detail"]["logic_score"] for e in valid_evaluations) / len(valid_evaluations)
        avg_calc = sum(e["fidelity_detail"]["calculation_score"] for e in valid_evaluations) / len(valid_evaluations)

        # 计算加权综合得分（Recall和Fidelity的调和平均或简单平均）
        combined_scores = [
            (r + f) / 2 for r, f in zip(
                [e["recall_score"] for e in valid_evaluations],
                [e["fidelity_score"] for e in valid_evaluations]
            )
        ]
        avg_combined = sum(combined_scores) / len(combined_scores)
    else:
        avg_recall = avg_fidelity = avg_grounding = avg_logic = avg_calc = avg_combined = 0.0

    summary = {
        "target_model": TARGET_MODEL,
        "eval_model": EVAL_MODEL_ID,
        "eval_time": datetime.now().isoformat(),
        "total_questions": len(all_evaluations),
        "valid_questions": len(valid_evaluations),
        "skipped_questions": skipped_count,
        "recall": {
            "avg_recall": round(avg_recall, 4),
            "avg_recall_pct": f"{avg_recall*100:.2f}%",
        },
        "fidelity": {
            "avg_fidelity_score": round(avg_fidelity, 4),
            "avg_grounding": round(avg_grounding, 4),
            "avg_logic": round(avg_logic, 4),
            "avg_calculation": round(avg_calc, 4),
            "avg_fidelity_pct": f"{avg_fidelity*100:.2f}%",
        },
        "combined": {
            "avg_combined_score": round(avg_combined, 4),
            "avg_combined_pct": f"{avg_combined*100:.2f}%",
            "formula": "(Recall + Fidelity) / 2",
        },
    }

    # ---- 保存详细结果 ----
    full_output = {
        "target_model": TARGET_MODEL,
        "eval_model": EVAL_MODEL_ID,
        "eval_time": datetime.now().isoformat(),
        "evaluations": all_evaluations,
    }
    with open(OUTPUT_FIDELITY_RECALL, "w", encoding="utf-8") as f:
        json.dump(full_output, f, ensure_ascii=False, indent=2)
    logger.info(f"[3/3] ✅ 详细评估结果: {OUTPUT_FIDELITY_RECALL}")

    # ---- 保存汇总 ----
    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"[3/3] ✅ 评估汇总: {OUTPUT_SUMMARY}")

    # ---- 控制台输出汇总 ----
    total_elapsed = time.time() - total_start
    logger.info("\n" + "=" * 70)
    logger.info("评估完成!")
    logger.info("=" * 70)
    logger.info(f"总耗时: {total_elapsed:.2f}s ({total_elapsed/60:.2f}分钟)")
    logger.info(f"评估问题数: {len(all_evaluations)}")
    logger.info(f"目标模型: {TARGET_MODEL}")
    logger.info(f"评估模型: {EVAL_MODEL_ID}")
    logger.info("")
    logger.info("评估结果汇总:")
    logger.info(f"{'-'*50}")
    logger.info(f"  评估问题数: {summary['total_questions']}")
    logger.info(f"  有效统计:   {summary['valid_questions']} (跳过网络错误: {summary['skipped_questions']})")
    logger.info(f"")
    logger.info(f"  证据召回率 (Recall):")
    logger.info(f"    平均 Recall: {summary['recall']['avg_recall_pct']}")
    logger.info(f"")
    logger.info(f"  推理保真度 (Fidelity):")
    logger.info(f"    平均 FFS:     {summary['fidelity']['avg_fidelity_pct']}")
    logger.info(f"    平均 Grounding:   {avg_grounding:.4f}")
    logger.info(f"    平均 Logic:       {avg_logic:.4f}")
    logger.info(f"    平均 Calculation: {avg_calc:.4f}")
    logger.info(f"")
    logger.info(f"  综合得分:")
    logger.info(f"    平均 Combined: {summary['combined']['avg_combined_pct']}")
    logger.info(f"    计算公式: (Recall + Fidelity) / 2")
    logger.info(f"{'-'*50}")
    if skipped_count > 0:
        logger.info(f"  ⚠️  {skipped_count} 个网络错误条目已跳过，不计入统计")
    logger.info("")
    logger.info("文件输出:")
    logger.info(f"  详细评估: {OUTPUT_FIDELITY_RECALL}")
    logger.info(f"  汇总结果: {OUTPUT_SUMMARY}")
    logger.info(f"  日志文件: {LOG_FILE}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()