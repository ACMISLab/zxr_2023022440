import json
import os


def load_mapping(mapping_path):
    """加载ID映射文件"""
    print(f"正在加载映射文件: {mapping_path} ...")
    try:
        with open(mapping_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        print("错误: 找不到映射文件，请检查路径。")
        return {}


def get_mapped_id(original_id, mapping_dict):
    """获取映射后的ID，如果找不到则返回原ID"""
    return mapping_dict.get(original_id, original_id)


def transform_record(record, mapping_dict):
    """
    根据不同的字段特征，自动识别数据类型并转换为统一格式
    """
    original_source_id = record.get("source_id", "")
    new_source_id = get_mapped_id(original_source_id, mapping_dict)

    # -------------------------------------------------
    # 情况 1: 事件类型 (Event Extraction)
    # 特征: 包含 'event_type' 和 'arguments'
    # -------------------------------------------------
    if "event_type" in record:
        subject = record.get("anchor_entity", "Unknown")
        predicate = record.get("event_type", "Unknown_Event")

        # 处理 arguments，将其格式化为字符串以保留所有信息
        # 格式示例: "participant: Babylonians; time_frame: ancient times"
        args = record.get("arguments", [])
        arg_strings = []
        for arg in args:
            role = arg.get("role", "unknown_role")
            val = arg.get("value", "")
            arg_strings.append(f"{role}: {val}")

        object_str = "; ".join(arg_strings)

        return {
            "subject": subject,
            "predicate": predicate,
            "object": object_str,
            "source_id": new_source_id
        }

    # -------------------------------------------------
    # 情况 2: 实体-属性类型 (Entity-Attribute-Value)
    # 特征: 包含 'entity', 'attribute', 'value'
    # -------------------------------------------------
    elif "entity" in record and "attribute" in record:
        return {
            "subject": record.get("entity"),
            "predicate": record.get("attribute"),
            "object": record.get("value"),
            "source_id": new_source_id
        }

    # -------------------------------------------------
    # 情况 3: 标准三元组 + 属性 (SPO + Attributes)
    # 特征: 包含 'subject', 'predicate', 'object' (可能包含 attributes)
    # -------------------------------------------------
    elif "subject" in record and "predicate" in record:
        obj = record.get("object")

        # 如果存在 attributes，将其附加到 object 中以防信息丢失
        # 格式示例: "Solar System | {context: ...}"
        attrs = record.get("attributes")
        if attrs:
            # 将字典转为紧凑的字符串
            attr_str = json.dumps(attrs, ensure_ascii=False)
            # 拼接
            obj = f"{obj} | Attributes: {attr_str}"

        return {
            "subject": record.get("subject"),
            "predicate": record.get("predicate"),
            "object": obj,
            "source_id": new_source_id
        }

    else:
        # 无法识别的格式，返回 None 或记录错误
        print(f"警告: 无法识别的数据格式 -> {record}")
        return None


def process_files(input_files, mapping_file, output_file):
    # 1. 加载映射
    mapping = load_mapping(mapping_file)
    if not mapping:
        return

    print("开始处理数据...")
    count = 0

    with open(output_file, 'w', encoding='utf-8') as f_out:
        # 2. 遍历所有输入文件
        for file_path in input_files:
            print(f"正在读取: {file_path}")
            try:
                with open(file_path, 'r', encoding='utf-8') as f_in:
                    for line in f_in:
                        line = line.strip()
                        if not line:
                            continue

                        try:
                            record = json.loads(line)
                            # 3. 转换格式
                            unified_record = transform_record(record, mapping)

                            if unified_record:
                                # 4. 写入结果
                                f_out.write(json.dumps(unified_record, ensure_ascii=False) + "\n")
                                count += 1

                        except json.JSONDecodeError:
                            print(f"跳过无效的 JSON 行: {line[:50]}...")

            except FileNotFoundError:
                print(f"错误: 找不到文件 {file_path}")

    print("-" * 30)
    print(f"处理完成！")
    print(f"共生成 {count} 条统一格式的数据。")
    print(f"结果已保存至: {output_file}")


# ==========================================
# 配置区域
# ==========================================
if __name__ == "__main__":
    # 你的三个输入文件路径 (可以是同一个文件重复三次，或者不同的文件名)
    # 假设你的文件名为 data1.jsonl, data2.jsonl, data3.jsonl
    input_file_list = [
        'extracted_attributes.jsonl',
        'extracted_events.jsonl',
        'extracted_relations.jsonl'
    ]

    # 上一步生成的映射文件
    mapping_json = 'result_mapping.json'

    # 最终输出文件
    output_jsonl = 'unified_triples.jsonl'

    process_files(input_file_list, mapping_json, output_jsonl)