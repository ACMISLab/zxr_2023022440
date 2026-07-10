import json
import os
import random
import concurrent.futures
import re

from tqdm import tqdm
from openai import OpenAI
import numpy as np

# ================= 配置区域 =================
# 1. 文件路径
TRIPLES_FILE = r"C:\Users\Administrator\Desktop\astroWeaver\eval\openIE\openie_triples.jsonl"
SOURCE_MAP_FILE = "source_map_oneke.json"
OUTPUT_REPORT = "quality_eval_openie_100.json"

# 2. 模型配置
API_KEY = "REDACTED_API_KEY"
BASE_URL = "https://api.openai-proxy.org/v1"
MODEL_NAME = "gemini-3-pro-preview"  # 建议使用能力较强的模型

# 3. 采样数量
SAMPLE_SIZE = 100
MAX_WORKERS = 8
# ===========================================

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


def _format_triple(item):
    return {
        "subject": item.get("subject"),
        "predicate": item.get("predicate"),
        "object": item.get("object")
    }


def build_eval_messages(source_text: str, item: dict) -> list:
    """构建评估 Prompt"""
    role_prompt = (
        "你是一位资深的天文学家和知识图谱质量评估专家。你的任务是评估从天文学文献中抽取的知识三元组的质量。"
    )

    dims = (
        "# Evaluation Dimensions & Criteria\n\n"
        "1. 准确性 (Accuracy)\n"
        "- 问题： 该三元组陈述的事实是否客观真实，且无幻觉？\n"
        "- 评估标准：\n"
        "  - 2分 (完全正确)： 与权威来源（如SIMBAD、NASA、顶级期刊）及原文上下文完全一致，是客观存在的科学事实。\n"
        "  - 1分 (部分正确/有瑕疵)： 核心事实正确，但存在属性值偏差、关系词模糊或轻微的各种拼写错误。\n"
        "  - 0分 (完全错误/幻觉)： 纯属捏造，原文未提及，或严重违背天文学基本常识（如将恒星误判为行星）。\n\n"

        "2. 粒度 (Granularity)\n"
        "- 问题： 抽取的实体和关系的概念层级是否适合构建专业图谱？\n"
        "- 评估标准：\n"
        "  - 2分 (粒度恰当)： 实体具体且明确，符合天文学术语规范。例如抽取 (广域行星相机3号, 安装于, 哈勃望远镜)。\n"
        "  - 1分 (粒度过粗)： 丢失了重要细节，过于笼统。例如将“哈勃的主镜片”直接抽取为“哈勃望远镜”，导致语义模糊。\n"
        "  - 0分 (粒度过细/错误切分)： 将专有名词错误拆分，或提取了无意义的片段。例如将“红超巨星”拆分为“红”和“超巨星”。\n\n"

        "3. 上下文独立性 (Contextual Independence)\n"
        "- 问题： 该三元组脱离原文后，是否依然具备独立、无歧义的语义？\n"
        "- 评估标准：\n"
        "  - 2分 (语义自洽)： 三元组自身包含完整信息，完成了指代消解（如将“它”还原为“哈勃望远镜”），且保留了必要的时空或假设条件。\n"
        "  - 1分 (信息缺失)： 丢失了关键的限定条件（如丢失了“在理论上”、“在演化末期”等前提），导致事实从“可能”变成了“绝对”，或者存在轻微的指代不明。\n"
        "  - 0分 (语义残缺/指代不清)： 包含未消解的代词（如 (它, 位于, 猎户座)）或缺乏核心成分，脱离原文后完全无法理解。\n\n"

        "4. 领域相关性 (Relevancy)\n"
        "- 问题： 该三元组包含的信息对天文学领域是否有价值？\n"
        "- 评估标准：\n"
        "  - 2分 (高价值)： 包含具体的天文实体、物理参数、发现历史、观测数据等核心知识。\n"
        "  - 1分 (一般/常识)： 属于通用常识或过于泛泛的陈述（如 (天文学家, 使用, 望远镜)），虽然正确但信息量低。\n"
        "  - 0分 (噪音/无价值)： 毫无信息量的废话，或与天文学无关的元数据（如 (本文, 作者, 张三)，(研究, 显示, 结果)）。\n"
    )

    triple = _format_triple(item)

    user_prompt = (
        "# Task\n"
        "我将提供【原始文本】和【三元组】。请按上述四个维度为该三元组评分（0-2分），并给出简短中文理由。\n\n"
        f"【原始文本】: {source_text}\n"
        f"【待评估三元组】: {json.dumps(triple, ensure_ascii=False)}\n\n"
        "# Output Format\n"
        "严格返回一个JSON对象，不要使用代码块或额外解释：\n"
        "{\n"
        "  \"reasoning\": \"简要分析...\",\n"
        "  \"scores\": {\n"
        "    \"accuracy\": <int>,\n"
        "    \"granularity\": <int>,\n"
        "    \"independence\": <int>,\n"
        "    \"relevancy\": <int>\n"
        "  },\n"
        "  \"total_score\": <int>\n"
        "}\n"
    )

    return [
        {"role": "system", "content": role_prompt + "\n\n" + dims},
        {"role": "user", "content": user_prompt},
    ]


def load_and_sample_data():
    print("正在加载数据...")
    try:
        with open(SOURCE_MAP_FILE, 'r', encoding='utf-8') as f:
            source_maps = json.load(f)
        text_map = {str(item['source_id']): item['text'] for item in source_maps}
    except Exception as e:
        print(f"❌ 加载原文映射失败: {e}")
        return []

    all_triples = []
    missing_count = 0
    try:
        with open(TRIPLES_FILE, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    sid = str(t.get('source_id', ''))
                    if sid in text_map:
                        t['source_text'] = text_map[sid]
                        all_triples.append(t)
                    else:
                        missing_count += 1
    except Exception as e:
        print(f"❌ 加载三元组文件失败: {e}")
        return []

    print(f"📊 数据完整性: 匹配 {len(all_triples)} 条，缺失 {missing_count} 条。")

    if not all_triples: return []

    if len(all_triples) > SAMPLE_SIZE:
        return random.sample(all_triples, SAMPLE_SIZE)
    return all_triples


def evaluate_single_item(item):
    source_text = item['source_text']
    messages = build_eval_messages(source_text, item)

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=0.0
        )

        # --- 核心修复逻辑 ---
        message = response.choices[0].message

        # 1. 检查 content 是否为 None
        if message.content is None:
            print("error no content!")
            return {
                "triple": _format_triple(item),
                "error": "LLM returned None content",
                "status": "error"
            }

        content = message.content.strip()

        # 2. 正则提取 JSON (最稳健的方法)
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            try:
                result = json.loads(json_str)
                return {
                    "triple": _format_triple(item),
                    "eval_result": result,
                    "status": "success"
                }
            except:
                print("error")
                return {
                    "triple": _format_triple(item),
                    "error": f"JSON Decode Failed: {json_str}",
                    "status": "error"
                }
        else:
            print("error")
            return {
                "triple": _format_triple(item),
                "error": f"No JSON found. Raw: {content[:50]}...",
                "status": "error"
            }

    except Exception as e:
        print("error")
        return {
            "triple": _format_triple(item),
            "error": str(e),
            "status": "error"
        }


def main():
    sampled_data = load_and_sample_data()
    if not sampled_data: return

    results = []
    print(f"🚀 开始评估 (模型: {MODEL_NAME}, 线程: {MAX_WORKERS})...")

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(evaluate_single_item, item) for item in sampled_data]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            results.append(future.result())

    # --- 统计 ---
    valid_results = [r for r in results if r['status'] == 'success']

    if not valid_results:
        print("\n❌ 所有请求均失败！请检查 OUTPUT 文件中的 error 字段。")
        with open(OUTPUT_REPORT, 'w', encoding='utf-8') as f:
            json.dump({"details": results}, f, indent=2)
        return

    metrics = {"accuracy": [], "granularity": [], "independence": [], "relevancy": [], "total_score": []}

    for r in valid_results:
        scores = r['eval_result']['scores']
        metrics['accuracy'].append(scores.get('accuracy', 0))
        metrics['granularity'].append(scores.get('granularity', 0))
        metrics['independence'].append(scores.get('independence', 0))
        metrics['relevancy'].append(scores.get('relevancy', 0))
        metrics['total_score'].append(r['eval_result'].get('total_score', 0))

    print("\n🏆 评估报告 (平均分/满分2分):")
    print("-" * 40)
    print(f"✅ 准确性: {np.mean(metrics['accuracy']):.2f}")
    print(f"🔍 粒度:   {np.mean(metrics['granularity']):.2f}")
    print(f"🔗 独立性: {np.mean(metrics['independence']):.2f}")
    print(f"🔭 相关性: {np.mean(metrics['relevancy']):.2f}")
    print("-" * 40)
    print(f"📊 总分:   {np.mean(metrics['total_score']):.2f}")

    with open(OUTPUT_REPORT, 'w', encoding='utf-8') as f:
        json.dump({"summary": {k: float(np.mean(v)) for k, v in metrics.items()}, "details": results}, f, indent=2,
                  ensure_ascii=False)
    print(f"\n📂 结果已保存: {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()