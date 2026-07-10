import json
import pandas as pd
from tqdm import tqdm
import concurrent.futures


# 假设您的模型调用函数位于此
# from LLMs.models import getModelResponse

# ==============================================================================
# 模拟您的模型接口 (用于测试，请确保您有自己的 LLMs.models.getModelResponse)
# ==============================================================================
def mock_model_api(prompt, query):
    import time
    import random
    # 模拟网络延迟
    time.sleep(random.uniform(0.1, 0.3))
    # 如果B是占位符，直接返回“否”
    if "No relevant information retrieved" in query:
        return "否"
    # 模拟随机返回结果
    return random.choice(["是", "是", "否"])  # 提高“是”的概率以模拟真实场景


def getModelResponse(prompt, query, model_name="mock_model"):
    return mock_model_api(prompt, query)


# ==============================================================================
# 步骤1: 数据提取函数 (保持不变)
# ==============================================================================

def extract_data_from_json(json_file_path):
    """从json文件中提取问题和rationale段落。"""
    extracted_data = []
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
        for item in data:
            qas_id = item.get("qas_id")
            question = item.get("question")
            rationale = item.get("rationale", [])
            paragraph = " ".join([entry.get("sentence", "") for entry in rationale])
            extracted_data.append({
                "id": qas_id,
                "question": question,
                "A_paragraph": paragraph
            })
    return extracted_data


def extract_data_from_jsonl(jsonl_file_path):
    """从jsonl文件中提取wikipedia和wikidata的内容并拼接成段落。"""
    extracted_data = []
    with open(jsonl_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                item_id = data.get("id")
                processed_answer_str = data.get("processed_answer", "{}")
                processed_answer = json.loads(processed_answer_str)

                references = []

                def recurse_and_extract(node):
                    if isinstance(node, dict):
                        if "ref" in node:
                            ref = node["ref"]
                            if "wikipedia" in ref:
                                references.extend(ref["wikipedia"])
                            if "wikidata" in ref:
                                references.extend(ref["wikidata"])
                        for value in node.values():
                            recurse_and_extract(value)
                    elif isinstance(node, list):
                        for item in node:
                            recurse_and_extract(item)

                recurse_and_extract(processed_answer.get("logic_tree", {}))
                paragraph = " ".join(references)
                extracted_data.append({
                    "id": item_id,
                    "B_paragraph": paragraph
                })
            except (json.JSONDecodeError, TypeError):
                continue
    return extracted_data


# ==============================================================================
# 步骤2: 定义工作函数 (保持不变)
# ==============================================================================

def process_row(row_data):
    """
    处理单行数据，调用大模型并返回结果。
    返回 'contained', 'not_contained', 或 'error'。
    """
    index, row, prompt = row_data
    question = row['question']
    paragraph_A = row['A_paragraph']
    paragraph_B = row['B_paragraph']

    query = f"""
    Question (Q): {question}
    ---
    Factual Evidence (A): {paragraph_A}
    ---
    Text to Check (B): {paragraph_B}
    ---
    你的判断:
    """

    try:
        response = getModelResponse(prompt, query)
        clean_response = response.strip()
        if "是" in clean_response:
            return "contained"
        else:
            return "not_contained"
    except Exception as e:
        print(f"\n处理ID {row['id']} 时发生错误: {e}")
        return "error"


# ==============================================================================
# 步骤3: 主逻辑 - 使用多线程和新的数据处理逻辑
# ==============================================================================

def main():
    # --- 配置 ---
    json_file = r"C:\Users\Administrator\Desktop\TreeQA\dataset\advhotpot\hotpotadv_dev.json"
    jsonl_file = r"C:\Users\Administrator\Desktop\TreeQA\result\adv_hot_parallel_111.jsonl"
    MAX_WORKERS = 30
    PLACEHOLDER_TEXT = "No relevant information retrieved"

    # --- 加载并合并数据 ---
    print("正在加载和准备数据...")
    data_A = extract_data_from_json(json_file)
    data_B = extract_data_from_jsonl(jsonl_file)
    df_A = pd.DataFrame(data_A)
    df_B = pd.DataFrame(data_B)

    # *** MODIFICATION START ***
    # 1. 使用左连接(left join)来保留df_A中的所有行（即json文件中的所有100条数据）
    print(f"原始数据: A有 {len(df_A)} 条, B有 {len(df_B)} 条。")
    merged_df = pd.merge(df_A, df_B, on="id", how="left")

    # 2. 填充在B中没有对应或内容为空的条目
    # 首先，将因左连接产生的NaN值填充为空字符串
    merged_df['B_paragraph'].fillna('', inplace=True)
    # 然后，将所有内容为空或仅有空格的'B_paragraph'替换为占位符文本
    is_empty_B = merged_df['B_paragraph'].str.strip() == ''
    merged_df.loc[is_empty_B, 'B_paragraph'] = PLACEHOLDER_TEXT
    # *** MODIFICATION END ***

    total_items = len(merged_df)
    if total_items == 0:
        print("没有可处理的数据。")
        return
    print(f"数据准备完成，将处理全部 {total_items} 条数据。")

    # --- 定义Prompt (保持不变) ---
    prompt = """
    你是一个事实核查助手。你的任务是判断文本B是否包含了回答问题Q所需的、源自文本A的关键事实。
    规则:
    1.  仔细阅读问题Q，理解需要哪些信息才能回答它。
    2.  阅读文本A，它提供了回答Q的直接事实依据。
    3.  阅读文本B，检查B中是否能找到A中的这些关键事实。格式可能不同，但B中必须包含所有A中回答问题的核心信息。如果B是'No relevant information retrieved'，则事实必然不包含。
    4.  你的回答只能是 "是" 或 "否"，不要有任何其他解释。
    这是一个例子:
    Q: Who is younger Kirk Humphreys or Tom Coburn
    A: Kirk Humphreys (born September 13, 1950) is an American politician who served as Mayor of Oklahoma City from April 9, 1998 to November 3, 2003. Thomas Allen "Tom" Coburn (born March 14, 1948) is an American politician and medical doctor.
    B: Kirk Humphreys-date of birth-1950-09-13T00:00:00Z Tom Coburn-date of birth-1948-03-14T00:00:00Z
    你的判断: 是
    """

    # --- 多线程处理 (保持不变) ---
    print(f"开始调用大模型进行判断（使用 {MAX_WORKERS} 个线程）...")
    tasks = [(index, row, prompt) for index, row in merged_df.iterrows()]

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        results = list(tqdm(executor.map(process_row, tasks), total=total_items, desc="处理中"))

    # --- 统计结果 (保持不变) ---
    contained_count = results.count("contained")
    not_contained_count = results.count("not_contained") + results.count("error")

    total_count = contained_count + not_contained_count
    if total_count == 0:
        print("\n处理完成，但没有有效结果。")
        return

    containment_percentage = (contained_count / total_count) * 100

    print("\n========================================")
    print("           统计结果")
    print("========================================")
    print(f"总计处理条目: {total_count}")
    print(f"事实包含 (是): {contained_count}")
    print(f"事实不包含 (否或错误): {not_contained_count}")
    print(f"包含百分比: {containment_percentage:.2f}%")
    print("========================================")


if __name__ == "__main__":
    main()