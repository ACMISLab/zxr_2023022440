import json
import time
import os
from openai import OpenAI

# --- 1. 配置区域 ---

# !!! 警告：请将 'YOUR_ALI_API_KEY' 替换为您的真实 API Key !!!
# 建议使用环境变量来管理 API Key，以避免泄露
# aliApiKey = os.environ.get("DASHSCOPE_API_KEY", "YOUR_ALI_API_KEY")


# 数据集文件路径 (请确保路径正确)
# 使用 r'' 来处理 Windows 路径，避免反斜杠问题
DATASET_PATH = r'C:\Users\Administrator\Desktop\TreeQA\dataset\2wikiMultihopQA\dev_sampled.json'

# CoT (Chain-of-Thought) 提示词
COT_PROMPT = """Given a multi-hop question, break it down step by step, explicitly stating intermediate
reasoning before arriving at the final answer. Use the following format:

Example 1:
Q: What state is home to the university that is represented in sports by George Washington
Colonials men’s basketball?
A:First, the university represented by George Washington Colonials men’s basketball is
George Washington University.
Second, George Washington University is located in Washington, D.C..
The answer is {Washington, D.C.}.

Example 2:
Q: Who lists Pramatha Chaudhuri as an influence and wrote Jana Gana Mana?
A:First, Rabindranath Tagore wrote Jana Gana Mana.
Second, Rabindranath Tagore lists Pramatha Chaudhuri as an influence.
The answer is {Rabindranath Tagore}.

Example 3:
Q: Who was the artist nominated for an award for You Drive Me Crazy?
A:First, the artist associated with You Drive Me Crazy is Britney Spears.
Second, Britney Spears was nominated for an award for this song.
The answer is {Britney Spears}.

Example 4:
Q: What person born in Siegen influenced the work of Vincent Van Gogh?
A:First, Peter Paul Rubens, Claude Monet, and others influenced Vincent Van Gogh.
Second, Peter Paul Rubens was born in Siegen.
The answer is {Peter Paul Rubens}.

Example 5:
Q: What is the country close to Russia where Mikheil Saakashvili holds a government
position?
A:First, countries close to Russia include China, Norway, Finland, Estonia, and Georgia.
Second, Mikheil Saakashvili held a government position in Georgia.
The answer is {Georgia}.

Example 6:
Q: What drug did the actor who portrayed the character Urethane Wheels Guy overdose on?
A:First, Mitch Hedberg portrayed the character Urethane Wheels Guy.
Second, Mitch Hedberg overdosed on heroin.
The answer is {Heroin}.
"""


# --- 2. API 调用函数 (根据您的要求) ---

def get_deepseekV3(prompt, query):
    """
    调用阿里云百炼的 DeepSeek-V3 模型。

    Args:
        prompt (str): 系统提示词。
        query (str): 用户问题。

    Returns:
        tuple: (模型的回答内容, 本次调用消耗的 token 数)
    """

    client = OpenAI(
        api_key="REDACTED_API_KEY",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    completion = client.chat.completions.create(
        model="deepseek-v3",  # 您可以按需更换为 deepseek-v3 或其他模型
        messages=[
            {'role': 'system', 'content': prompt},
            {'role': 'user', 'content': query}
        ],
        max_tokens=4096
    )

    # 计算当前查询的 token 数量
    currentTokenCount = completion.usage.total_tokens

    return completion.choices[0].message.content, currentTokenCount


# --- 3. 主执行逻辑 ---

def main():
    """
    主函数，用于加载数据、运行测试并报告结果。
    """
    # 加载数据集
    try:
        with open(DATASET_PATH, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        print(f"成功加载数据集，共 {len(dataset)} 条问题。")
    except FileNotFoundError:
        print(f"错误：找不到数据集文件，请检查路径：{DATASET_PATH}")
        return
    except json.JSONDecodeError:
        print(f"错误：无法解析 JSON 文件，请检查文件格式是否正确。")
        return

    # 用于存储每次调用的结果
    inference_times = []
    token_counts = []

    total_questions = len(dataset)

    # 遍历数据集中的每个问题
    for i, item in enumerate(dataset):
        question = item.get("question")
        if not question:
            print(f"警告：第 {i + 1} 项数据没有 'question' 字段，已跳过。")
            continue

        print(f"\n--- 正在处理问题 {i + 1}/{total_questions} ---")
        print(f"Q: {question}")

        try:
            # 记录开始时间
            start_time = time.time()

            # 调用大模型
            response, tokens_used = get_deepseekV3(COT_PROMPT, question)

            # 记录结束时间
            end_time = time.time()

            # 计算耗时
            duration = end_time - start_time

            # 保存本次结果
            inference_times.append(duration)
            token_counts.append(tokens_used)

            # 打印本次调用的详细信息
            print(f"A: {response}")
            print(f"  -> 推理耗时: {duration:.2f} 秒")
            print(f"  -> Token 消耗: {tokens_used}")

        except Exception as e:
            print(f"处理问题 '{question}' 时发生错误: {e}")
            print("  -> 已跳过此问题。")
            continue

    # --- 4. 计算并打印最终结果 ---

    print("\n========================================")
    print("           测试完成 - 结果摘要          ")
    print("========================================")

    if not inference_times:
        print("没有成功处理任何问题，无法计算平均值。")
        return

    num_processed = len(inference_times)

    # 计算平均值
    avg_time = sum(inference_times) / num_processed
    avg_tokens = sum(token_counts) / num_processed
    total_tokens = sum(token_counts)

    print(f"成功处理的问题数量: {num_processed} / {total_questions}")
    print(f"总计 Token 消耗: {total_tokens}")
    print("----------------------------------------")
    print(f"平均推理时间: {avg_time:.4f} 秒/问题")
    print(f"平均 Token 消耗: {avg_tokens:.2f} tokens/问题")
    print("========================================")


if __name__ == "__main__":
    main()