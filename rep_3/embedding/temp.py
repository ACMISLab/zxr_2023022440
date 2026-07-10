import os
import time
import random
import string

from embedding.embeddingModel import getOpenAIEmbeddings, getNVEmbeddings
from treeQA_Config import proxies

# 导入你提供的函数
# 假设你的代码保存在一个名为 embedding_functions.py 的文件中
# 如果不是，请修改这里的导入路径
proxies = {
    "http": "http://127.0.0.1:7890",
    "https": "http://127.0.0.1:7890",
}
os.environ["http_proxy"]=proxies["http"]


def generate_sample_texts(num_texts, text_length=100):
    """生成用于测试的样本文本列表。"""
    sample_texts = []
    for _ in range(num_texts):
        # 生成随机的字母和数字字符串
        text = ''.join(random.choices(string.ascii_letters + string.digits + ' ', k=text_length))
        sample_texts.append(text)
    return sample_texts


def run_speed_test(func, text_list, num_runs=5):
    """
    运行速度测试的核心函数。

    Args:
        func (function): 要测试的 embedding 函数。
        text_list (list): 输入的文本列表。
        num_runs (int): 测试运行的次数。

    Returns:
        float: 平均执行时间（秒）。
    """
    total_time = 0
    print(f"\n--- Testing function: {func.__name__} ---")
    print(f"Batch size: {len(text_list)} texts")
    print(f"Number of runs: {num_runs}")

    for i in range(num_runs):
        start_time = time.time()
        try:
            embeddings = func(text_list)
            end_time = time.time()

            if embeddings is None or len(embeddings) != len(text_list):
                print(f"Run {i + 1}/{num_runs}: Failed to get embeddings. Skipping this run.")
                continue

            run_time = end_time - start_time
            total_time += run_time
            print(f"Run {i + 1}/{num_runs}: {run_time:.4f} seconds")
        except Exception as e:
            print(f"Run {i + 1}/{num_runs}: An error occurred: {e}. Skipping this run.")

    if total_time > 0:
        avg_time = total_time / num_runs
        return avg_time
    else:
        return float('inf')  # 如果所有运行都失败，返回无穷大


if __name__ == "__main__":
    # --- 测试参数配置 ---
    BATCH_SIZE = 50  # 每次调用API时发送的文本数量
    NUM_RUNS = 3  # 每个函数测试的轮次
    TEXT_LENGTH = 150  # 每个样本文本的平均长度

    print("Generating sample texts for the test...")
    sample_texts = generate_sample_texts(BATCH_SIZE, TEXT_LENGTH)
    print(f"Generated {len(sample_texts)} sample texts.")

    # --- 运行测试 ---
    # 测试 OpenAI Embeddings
    openai_avg_time = run_speed_test(getOpenAIEmbeddings, sample_texts, NUM_RUNS)

    # 测试 NVIDIA Embeddings
    # 注意：确保你的 nv_embed_v2_url 是可访问的
    nv_avg_time = run_speed_test(getNVEmbeddings, sample_texts, NUM_RUNS)

    # --- 打印最终结果 ---
    print("\n=============== SPEED TEST RESULTS ===============")
    print(f"Test Parameters:")
    print(f"  - Batch Size: {BATCH_SIZE} texts")
    print(f"  - Number of Runs per Function: {NUM_RUNS}")
    print("-" * 50)
    print(f"OpenAI (text-embedding-3-small):")
    print(f"  - Average Time per Batch: {openai_avg_time:.4f} seconds")
    if openai_avg_time > 0 and openai_avg_time != float('inf'):
        print(f"  - Average Throughput: {BATCH_SIZE / openai_avg_time:.2f} texts/second")

    print("-" * 50)
    print(f"NVIDIA (nv-embed-v2):")
    print(f"  - Average Time per Batch: {nv_avg_time:.4f} seconds")
    if nv_avg_time > 0 and nv_avg_time != float('inf'):
        print(f"  - Average Throughput: {BATCH_SIZE / nv_avg_time:.2f} texts/second")

    print("=" * 50)

    # --- 结论 ---
    if openai_avg_time < nv_avg_time:
        winner = "OpenAI (text-embedding-3-small)"
        loser = "NVIDIA (nv-embed-v2)"
        speed_diff = (nv_avg_time / openai_avg_time) if openai_avg_time > 0 else float('inf')
        print(f"\nConclusion: {winner} is approximately {speed_diff:.2f} times faster than {loser}.")
    elif nv_avg_time < openai_avg_time:
        winner = "NVIDIA (nv-embed-v2)"
        loser = "OpenAI (text-embedding-3-small)"
        speed_diff = (openai_avg_time / nv_avg_time) if nv_avg_time > 0 else float('inf')
        print(f"\nConclusion: {winner} is approximately {speed_diff:.2f} times faster than {loser}.")
    else:
        print("\nConclusion: Both functions have similar performance.")