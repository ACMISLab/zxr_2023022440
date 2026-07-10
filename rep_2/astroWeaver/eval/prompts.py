def _format_triple(item: dict, item_type: str) -> dict:
    if item_type == "attributes":
        return {
            "subject": str(item.get("entity", "")),
            "predicate": str(item.get("attribute", "has_attribute")),
            "object": str(item.get("value", "")),
        }
    if item_type == "relations":
        return {
            "subject": str(item.get("subject", "")),
            "predicate": str(item.get("predicate", "")),
            "object": str(item.get("object", "")),
        }
    if item_type == "events":
        args = item.get("arguments", [])
        arg_texts = []
        for a in args:
            role = str(a.get("role", ""))
            val = str(a.get("value", ""))
            if role or val:
                arg_texts.append(f"{role}:{val}")
        return {
            "subject": str(item.get("anchor_entity", "")),
            "predicate": str(item.get("event_type", "")),
            "object": "; ".join(arg_texts),
        }
    return {"subject": "", "predicate": "", "object": ""}


def build_eval_messages(source_text: str, item: dict, item_type: str) -> list:
    role_prompt = (
        "你是一位资深的天文学家和知识图谱质量评估专家。你的任务是评估从天文学文献中抽取的知识三元组的质量。"
    )

    dims = (
        "# Evaluation Dimensions & Criteria\n\n"
        "1. 准确性 (Accuracy)\n"
        "- 2分: 完全正确，无幻觉。\n"
        "- 1分: 部分正确，有轻微瑕疵。\n"
        "- 0分: 严重错误或捏造事实。\n\n"
        "2. 上下文独立性 (Contextual Independence)\n"
        "- 2分: 语义自洽，指代明确，条件完整。\n"
        "- 1分: 丢失关键限定条件或存在轻微指代不明。\n"
        "- 0分: 未消解代词或语义残缺无法理解。\n\n"
        "3. 粒度 (Granularity)\n"
        "- 2分: 粒度恰当，符合专业图谱标准。\n"
        "- 1分: 粒度过粗，丢失细节。\n"
        "- 0分: 粒度过细或错误拆分专有名词。\n\n"
        "4. 领域相关性 (Relevancy)\n"
        "- 2分: 高价值的天文核心知识。\n"
        "- 1分: 正确但通用、信息密度低。\n"
        "- 0分: 噪音/与领域无关。\n"
    )

    triple = _format_triple(item, item_type)

    user_prompt = (
        "# Task\n"
        "我将提供【原始文本】和【三元组】。请按上述四个维度为该三元组评分（0-2分），并给出简短中文理由。\n\n"
        f"【原始文本】: {source_text}\n"
        f"【待评估三元组】: {json.dumps(triple, ensure_ascii=False)}\n\n"
        "# Output Format\n"
        "严格返回一个JSON对象，不要使用代码块或额外解释：\n"
        "{\n"
        "  \"reasoning\": \"简要分析三元组在四个维度上的表现...\",\n"
        "  \"scores\": {\n"
        "    \"accuracy\": <int>,\n"
        "    \"independence\": <int>,\n"
        "    \"granularity\": <int>,\n"
        "    \"relevancy\": <int>\n"
        "  },\n"
        "  \"total_score\": <int>\n"
        "}\n"
        "所有分数必须是0-2的整数；不要输出除该JSON以外的任何文本。"
    )

    system = role_prompt + "\n\n" + dims

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]
import json