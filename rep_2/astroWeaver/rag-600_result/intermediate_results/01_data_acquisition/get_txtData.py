


import json
import os

# ================= 配置区域 =================
# ================= 配置区域 =================
# 请在这里修改你的文件名
INPUT_JSON  = r'C:\Users\Administrator\Desktop\astroWeaver\rag-600_result\intermediate_results\01_data_acquisition\structured_data.json'  # 你的json文件名
INPUT_JSONL  = r'C:\Users\Administrator\Desktop\astroWeaver\rag-600_result\intermediate_results\01_data_acquisition\documents.jsonl'  # 你的jsonl文件名
OUTPUT_FILE  = 'astorag_600_source.json'  # 输出的txt文件名

# 过滤配置
MIN_TEXT_LENGTH_JSONL = 120  # JSONL 文本的最短长度（过滤掉像标题这样的短句）
MIN_TEXT_LENGTH_DATA = 1  # JSON 属性值的最短长度（保留短数据，如 "Type: A"）


# ===========================================

def is_valid_content(value, min_length=1):
    """
    通用内容检查函数：
    1. 不为 None
    2. 去除首尾空格后不为空
    3. 不包含 '~' 符号
    4. 长度大于等于 min_length
    """
    if value is None:
        return False

    s_value = str(value).strip()

    # 检查是否为空
    if not s_value:
        return False

    # 检查是否包含无效符号
    if "~" in s_value:
        return False

    # 检查长度（过滤短内容）
    if len(s_value) < min_length:
        return False

    return True


def flatten_json_data(data, prefix=""):
    """
    递归将嵌套的JSON字典/列表扁平化为文本行列表。
    """
    lines = []

    if isinstance(data, dict):
        for key, value in data.items():
            # 优化前缀显示：如果key是value，直接忽略key
            if key == "value":
                new_prefix = prefix
            else:
                new_prefix = f"{prefix} {key}" if prefix else key

            lines.extend(flatten_json_data(value, new_prefix))

    elif isinstance(data, list):
        # 处理列表
        valid_items = [str(item) for item in data if is_valid_content(item, MIN_TEXT_LENGTH_DATA)]
        if valid_items:
            content = ", ".join(valid_items)
            lines.append(f"{prefix}: {content}")

    else:
        # 处理基本类型 (字符串, 数字)
        # 这里使用较短的长度限制，因为属性值通常很短但很重要
        if is_valid_content(data, MIN_TEXT_LENGTH_DATA):
            lines.append(f"{prefix}: {data}")

    return lines


def process_to_json_array(json_path, jsonl_path, output_path):
    result_array = []

    # --- 1. 处理 JSON 文件 (结构化数据) ---
    print(f"正在读取 JSON 文件: {json_path} ...")
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)

                # 统一转为列表处理
                if isinstance(json_data, dict):
                    json_data = [json_data]

                if isinstance(json_data, list):
                    for item in json_data:
                        lines = flatten_json_data(item)
                        if lines:
                            # 将多行属性合并为一个长字符串
                            full_text = "\n".join(lines)
                            result_array.append(full_text)
        except json.JSONDecodeError:
            print(f"错误: {json_path} JSON 格式错误")
    else:
        print(f"提示: 文件 {json_path} 不存在，跳过。")

    # --- 2. 处理 JSONL 文件 (文本段落) ---
    print(f"正在读取 JSONL 文件: {jsonl_path} ...")
    if os.path.exists(jsonl_path):
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    # 提取 text 字段
                    if "text" in obj:
                        text_content = obj["text"]
                        # 【关键点】这里使用较严格的长度限制 (MIN_TEXT_LENGTH_JSONL)
                        # 专门过滤掉 "Former classification of planets" (32字符) 这种短标题
                        if is_valid_content(text_content, min_length=MIN_TEXT_LENGTH_JSONL):
                            result_array.append(text_content)
                except json.JSONDecodeError:
                    continue
    else:
        print(f"提示: 文件 {jsonl_path} 不存在，跳过。")

    # --- 3. 输出结果 ---
    print(f"正在保存 {len(result_array)} 条数据到: {output_path} ...")
    with open(output_path, 'w', encoding='utf-8') as f_out:
        # ensure_ascii=False 确保中文正常显示
        json.dump(result_array, f_out, ensure_ascii=False, indent=4)

    print("处理完成！")


if __name__ == "__main__":
    # 自动生成测试数据（如果文件不存在）
    if not os.path.exists(INPUT_JSON):
        sample_json = [{
            "Tau Ceti_simbad": {
                "name": "* tau Cet",
                "ICRS": {"value": "01 44 04.08", "notes": "(Opt ) A"},
                "Bad Field": {"value": "~", "notes": "~"}  # 应该被删除
            }
        }]
        with open(INPUT_JSON, 'w', encoding='utf-8') as f:
            json.dump(sample_json, f, indent=2)

    if not os.path.exists(INPUT_JSONL):
        with open(INPUT_JSONL, 'w', encoding='utf-8') as f:
            # 这条应该保留 (长文本)
            long_text = "The following is a partial list of minor planets, running from minor-planet number 11001 through 12000."
            f.write(json.dumps({"text": long_text}) + "\n")
            # 这条应该被删除 (短标题，32字符，小于设定的40)
            short_text = "Former classification of planets"
            f.write(json.dumps({"text": short_text}) + "\n")

    # 运行处理
    process_to_json_array(INPUT_JSON, INPUT_JSONL, OUTPUT_FILE)