import concurrent
import json

from tqdm import tqdm

from LLMs.models import getModelResponse


# 假设 model_functions 和 model_name 已经定义好了
# 例如:
# from your_model_library import model_functions
# model_name = "your_chosen_model"


def evaluate_single_item(data):
    """
    处理单个数据项，调用大模型进行评估。

    Args:
        data (dict): 从JSONL文件行解析出的字典。

    Returns:
        bool: 如果大模型判断答案正确，则返回 True，否则返回 False。
    """
    try:
        question = data.get("question")
        original_answer = data.get("original_answer")
        final_answer = data.get("final_answer")

        # 如果关键字段缺失，则认为处理失败
        if not (question and original_answer and final_answer):
            return False

        # 构建用于判断的Prompt，要求模型给出简洁的回答以便于程序解析
        prompt = (
            "你是一个答案评估专家。\n"
            "你的任务是判断'模型生成的答案'的核心意思是否和'标准答案'一致。\n"
            "请仔细比对以下信息，然后只回答'答案正确'或'答案错误'，不要包含任何其他解释或理由。\n"
        )

        # 构建发送给模型的查询
        query = (
            f"问题: {question}\n"
            f"标准答案: {original_answer}\n"
            f"模型生成的答案: {final_answer}\n"
        )

        # 调用大模型进行判断
        judgment = getModelResponse(prompt, query)

        # 检查返回结果是否包含“答案正确”
        if judgment and "答案正确" in judgment:
            return True
        else:
            return False

    except Exception as e:
        # 如果在处理单个项目时发生任何错误，打印错误并将其计为不正确
        print(f"处理项目时发生错误 (ID: {data.get('id', 'N/A')}): {e}")
        return False


def evaluate_answers_multithreaded(file_path, max_workers=10):
    """
    使用多线程读取并评估JSONL文件中的答案，并统计最终的正确率。

    Args:
        file_path (str): JSONL文件的路径。
        max_workers (int): 使用的最大线程数。
    """
    tasks = []
    try:
        print(f"正在从 {file_path} 读取数据...")
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    tasks.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"警告: 无法解析行，已跳过: {line.strip()}")
        print(f"数据读取完成，共 {len(tasks)} 条。")
    except FileNotFoundError:
        print(f"错误: 文件未找到 - {file_path}")
        return

    if not tasks:
        print("文件中没有找到可处理的数据。")
        return

    correct_count = 0
    total_count = len(tasks)

    print(f"开始使用 {max_workers} 个线程进行评估...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 使用 executor.map 来并行处理所有任务，并使用tqdm显示进度条
        results = list(tqdm(executor.map(evaluate_single_item, tasks), total=total_count, desc="评估进度"))

    # 统计结果 (True计为1, False计为0)
    correct_count = sum(results)

    # 计算并打印最终的统计数据
    if total_count > 0:
        accuracy = (correct_count / total_count) * 100
        print("\n--- 评估完成 ---")
        print(f"总问题数: {total_count}")
        print(f"回答正确数: {correct_count}")
        print(f"正确率: {accuracy:.2f}%")
    else:
        print("没有可评估的有效数据。")


# --- 主程序 ---
if __name__ == "__main__":
    # 请将文件路径替换为您的实际文件路径
    file_path = r"C:\Users\Administrator\Desktop\TreeQA\result\ds3_adv_graph_only.jsonl"

    # 您可以根据您的API速率限制和机器性能调整线程数
    # 对于网络请求等I/O密集型任务，可以设置稍高的线程数
    evaluate_answers_multithreaded(file_path, max_workers=30)
