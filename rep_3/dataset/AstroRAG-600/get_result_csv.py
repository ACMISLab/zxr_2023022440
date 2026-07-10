import json
import re
import csv
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any
from openai import OpenAI

# ==================== 1. 配置与初始化 ====================

CONFIG = {
    "api_key": "REDACTED_API_KEY",
    "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
    "judge_model": "deepseek-v3.2",  # 或者是 deepseek-v3, 根据实际可用模型填写
    "max_workers": 10,  # 并发线程数
    "input_jsonl": r"C:\Users\Administrator\Desktop\TreeQA\result\astroRAG_3.5turbo_re.jsonl",
    "source_json": r"C:\Users\Administrator\Desktop\TreeQA\dataset\AstroRAG-600\test.json",
    "output_csv": "qa_judge_wiki_astroWeaver_treeQA_3.5turbo.csv"
}


# ==================== 2. 基础工具函数 ====================

def normalize_text(s: str) -> str:
    """极简归一化：仅去除首尾空格、转小写、去除末尾标点"""
    if not s: return ""
    s = str(s).lower().strip()
    # 去除末尾的句号
    if s.endswith("."):
        s = s[:-1]
    return s.strip()


def strict_exact_match(pred: str, gold: str) -> bool:
    """
    极严格的完全匹配。
    只有当预测结果和标准答案在归一化后完全一样时才返回 True。
    这可以节省 API 调用，同时避免“部分匹配”带来的二选一误判 BUG。
    """
    return 0


# ==================== 3. LLM 裁判逻辑 ====================

def llm_judge(question: str, gold: str, prediction: str) -> tuple:
    """
    调用 LLM 判断 prediction 是否正确。
    Returns: (is_correct (1/0), reason, tokens_used)
    """
#     client = OpenAI(api_key=CONFIG["api_key"], base_url=CONFIG["base_url"])
#
#     # 专门针对“提及即命中”BUG的强化 Prompt
#     prompt = f"""
# You are an objective evaluator.
#
# Question: {question}
#
# Standard Answer: {gold}
#
# Model Prediction: {prediction}
#
# Task: Determine if the Model Prediction is correct based on the Standard Answer.
#
# Criteria:
# 1. **Factual Consistency**: The prediction must match the facts in the standard answer.
# 2. **Numerical Tolerance**: If the answer involves a numerical value, allow a deviation of up to ±5%. (e.g., if Standard is 100, 95 to 105 is Correct).
# 3. **Format**: Ignore minor formatting differences (e.g., "K2V" vs "Type K2V").
# Notice: Russian and Soviet Union is considered as one country.
# Output:
# Return ONLY a JSON object:
# {{
#     "is_correct": true/false,
#     "reason": "short explanation"
# }}
# """



    return 0, 0, 0



# ==================== 4. 业务处理逻辑 ====================

# 全局统计与锁
stats = {
    "total_tokens": 0,
    "processed": 0,
    "correct": 0
}
csv_lock = threading.Lock()
stats_lock = threading.Lock()


def process_item(line, source_db, writer):
    if not line.strip(): return
    try:
        data = json.loads(line)
    except:
        return

    item_id = data.get("id")

    # 1. 匹配标准答案 (Gold)
    source_item = source_db.get(item_id)
    if not source_item:
        # 尝试模糊匹配 ID (防止 ID 只有部分匹配)
        for k in source_db.keys():
            if k in item_id or item_id in k:
                source_item = source_db[k]
                break

    if not source_item:
        print(f"Warning: ID {item_id} not found in source dataset.")
        return

    # 2. 准备数据
    question = data.get("question", source_item.get("question_rewrite", ""))
    gold = str(source_item.get("gold_answer", ""))
    prediction = data.get("final_answer", "")  # 直接使用 final_answer

    # 获取并序列化检索内容
    raw_context = data.get("processed_answer", "")
    if isinstance(raw_context, (dict, list)):
        retrieved_context = json.dumps(raw_context, ensure_ascii=False)
    else:
        retrieved_context = str(raw_context)

    # 3. 判分 (严格匹配 -> LLM 裁判)
    tokens_cost = 0
    judge_reason = ""

    # A. 极严格的完全匹配 (仅为了省钱，如果不确定，可以直接把所有数据丢给 LLM)
    if strict_exact_match(prediction, gold):
        is_correct = 1
        judge_reason = "Strict Exact Match"
    else:
        # B. 否则一律走 LLM 裁判 (避免部分匹配的 BUG)
        is_correct, judge_reason, tokens_cost = llm_judge(question, gold, prediction)

    # 4. 写入 CSV
    row = {
        "id": item_id,
        "model": "ds3.1_treeqa_full",
        "question": question,
        "gold": gold,
        "prediction": prediction,
        "correct": is_correct,
        "judge_reason": judge_reason,
        "retrieved_context": retrieved_context,  # 保存检索内容
        "type": source_item.get("type", ""),
        "category": source_item.get("category", ""),
        "difficulty": source_item.get("difficulty", "")
    }

    with csv_lock:
        writer.writerow(row)

    with stats_lock:
        stats["total_tokens"] += tokens_cost
        stats["processed"] += 1
        if is_correct:
            stats["correct"] += 1

        if stats["processed"] % 10 == 0:
            acc = stats["correct"] / stats["processed"]
            print(f"Progress: {stats['processed']} | Acc: {acc:.2%} | Tokens: {stats['total_tokens']}")


# ==================== 5. 主程序 ====================

def main():
    # 1. 加载源数据 (Gold Answer)
    print("Loading source dataset...")
    try:
        with open(CONFIG["source_json"], 'r', encoding='utf-8') as f:
            source_data = json.load(f)
            # 建立 ID -> Item 的映射
            source_db = {item['id']: item for item in source_data}
    except Exception as e:
        print(f"Error loading source json: {e}")
        return

    # 2. 准备 CSV 输出
    fields = [
        "id", "model", "question", "gold", "prediction", "correct",
        "judge_reason", "retrieved_context", "type", "category", "difficulty"
    ]

    print(f"Starting processing with {CONFIG['max_workers']} workers...")

    with open(CONFIG["input_jsonl"], 'r', encoding='utf-8') as f_in:
        lines = f_in.readlines()

    with open(CONFIG["output_csv"], 'w', encoding='utf-8-sig', newline='') as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fields)
        writer.writeheader()

        # 3. 多线程执行
        with ThreadPoolExecutor(max_workers=CONFIG["max_workers"]) as executor:
            futures = [
                executor.submit(process_item, line, source_db, writer)
                for line in lines
            ]

            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"Thread Error: {e}")

    # 4. 结束统计
    final_acc = stats["correct"] / stats["processed"] if stats["processed"] else 0
    print("\n" + "=" * 40)
    print(f"Processing Complete!")
    print(f"Total Items: {stats['processed']}")
    print(f"Accuracy: {final_acc:.2%}")
    print(f"Total Tokens: {stats['total_tokens']}")
    print(f"Saved to: {CONFIG['output_csv']}")
    print("=" * 40)


if __name__ == "__main__":
    main()