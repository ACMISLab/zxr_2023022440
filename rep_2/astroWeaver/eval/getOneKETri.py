import json
import os


def flatten_json(y):
    """
    辅助函数：将嵌套的 JSON 展平为单层字典
    例如: {"phys": {"mass": 10}} -> {"phys mass": 10}
    """
    out = {}

    def flatten(x, name=''):
        if type(x) is dict:
            for a in x:
                flatten(x[a], name + a + ' ')
        elif type(x) is list:
            # 如果是列表，保留列表结构，但在 key 上不做特殊处理，留给后续处理
            out[name[:-1]] = x
        else:
            out[name[:-1]] = x

    flatten(y)
    return out


def generate_triples_universal(data):
    """
    通用三元组提取：不依赖特定字段名，提取所有信息
    """
    triples = []
    source_id = str(data.get("id", ""))

    kg = data.get("knowledge_graph", {})

    # 1. 找到实体列表
    # 尝试获取 celestial_objects，如果没有，就遍历 kg 中所有的列表
    entities = []
    if isinstance(kg, dict):
        if "celestial_objects" in kg:
            entities = kg["celestial_objects"]
        else:
            # 备用方案：把 kg 中所有是 list 的 value 都当作实体列表合并
            for key, val in kg.items():
                if isinstance(val, list):
                    entities.extend(val)
    elif isinstance(kg, list):
        entities = kg

    # 确保 entities 是列表
    if not isinstance(entities, list):
        return []

    # 2. 遍历每个实体
    for obj in entities:
        if not isinstance(obj, dict):
            continue

        # 尝试寻找实体的名字作为 Subject
        subject = obj.get("name") or obj.get("Name") or obj.get("title") or obj.get("entity")

        # 如果找不到名字，尝试用 id 或跳过
        if not subject:
            continue

        # 3. 遍历实体内的所有属性 (通用提取)
        for key, value in obj.items():
            # 跳过名字本身，不生成 (Name, name, Name) 这种三元组
            if key.lower() in ["name", "title", "entity"]:
                continue

            if value is None or value == "":
                continue

            predicate = key.replace("_", " ").strip()

            # 情况 A: 值是简单的字符串/数字
            if isinstance(value, (str, int, float, bool)):
                triples.append({
                    "subject": subject,
                    "predicate": predicate,
                    "object": str(value),
                    "source_id": source_id
                })

            # 情况 B: 值是列表 (例如别名列表)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, (str, int, float)):
                        triples.append({
                            "subject": subject,
                            "predicate": predicate,
                            "object": str(item),
                            "source_id": source_id
                        })
                    # 如果列表里还是字典，可能需要进一步递归，这里简化处理转字符串
                    elif isinstance(item, dict):
                        triples.append({
                            "subject": subject,
                            "predicate": predicate,
                            "object": json.dumps(item, ensure_ascii=False),
                            "source_id": source_id
                        })

            # 情况 C: 值是字典 (嵌套属性，如 discovery_info)
            elif isinstance(value, dict):
                # 递归展平字典
                flat_dict = flatten_json(value)
                for sub_key, sub_val in flat_dict.items():
                    # 组合谓语，例如 "discovery info date"
                    combined_predicate = f"{predicate} {sub_key}".strip()

                    # 处理展平后的值（可能是列表或单值）
                    if isinstance(sub_val, list):
                        for v in sub_val:
                            triples.append({
                                "subject": subject,
                                "predicate": combined_predicate,
                                "object": str(v),
                                "source_id": source_id
                            })
                    else:
                        triples.append({
                            "subject": subject,
                            "predicate": combined_predicate,
                            "object": str(sub_val),
                            "source_id": source_id
                        })

    return triples


def load_data_smart(filepath):
    """
    智能加载数据：兼容 JSONL 和 标准 JSON 列表
    """
    data_list = []
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            first_char = f.read(1)
            f.seek(0)  # 回到文件头

            if first_char == '[':
                # 这是一个标准的 JSON 列表文件
                print("检测到标准 JSON 列表格式...")
                data_list = json.load(f)
            else:
                # 这是一个 JSONL 文件 (每行一个 JSON)
                print("检测到 JSONL 格式...")
                for line in f:
                    if line.strip():
                        try:
                            data_list.append(json.loads(line))
                        except:
                            pass
    except Exception as e:
        print(f"读取文件失败: {e}")
    return data_list


def process_file(input_filepath, triples_filepath, map_filepath):
    print(f"正在读取文件: {input_filepath}")
    all_data = load_data_smart(input_filepath)

    if not all_data:
        print("❌ 未读取到任何数据，请检查输入文件路径或格式。")
        return

    print(f"✅ 成功加载 {len(all_data)} 条数据，开始提取三元组...")

    source_maps = []
    total_triples = 0

    with open(triples_filepath, 'w', encoding='utf-8') as triples_out:
        for data in all_data:
            source_id = str(data.get("id", ""))

            # 1. 记录文本映射
            source_maps.append({
                "source_id": source_id,
                "text": data.get("source_text", "")
            })

            # 2. 提取三元组 (使用通用方法)
            triples = generate_triples_universal(data)

            for triple in triples:
                triples_out.write(json.dumps(triple, ensure_ascii=False) + '\n')

            total_triples += len(triples)

    # 3. 写入文本映射文件
    with open(map_filepath, 'w', encoding='utf-8') as map_out:
        json.dump(source_maps, map_out, ensure_ascii=False, indent=2)

    print(f"🎉 处理完成！")
    print(f"📊 共提取出 {total_triples} 个三元组")
    print(f"📂 三元组已保存至: {triples_filepath}")


if __name__ == "__main__":
    # 配置文件路径
    INPUT_FILE = r"C:\Users\Administrator\Desktop\astroWeaver\eval\oneKE\OneKE\frontend\output_results.json"  # 或者是 .jsonl
    TRIPLES_FILE = "oneke_triples.jsonl"
    MAP_FILE = "source_map_oneke.json"

    process_file(INPUT_FILE, TRIPLES_FILE, MAP_FILE)