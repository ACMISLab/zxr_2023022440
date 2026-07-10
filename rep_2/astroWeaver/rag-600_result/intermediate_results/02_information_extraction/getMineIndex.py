import json


def create_id_mapping(file_a_path, file_b_path, output_path):
    print("正在读取文件...")

    # 1. 读取映射A (字典格式)
    try:
        with open(file_a_path, 'r', encoding='utf-8') as f:
            data_a = json.load(f)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_a_path}")
        return

    # 2. 读取映射B (列表格式)
    try:
        with open(file_b_path, 'r', encoding='utf-8') as f:
            data_b = json.load(f)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_b_path}")
        return

    print("正在构建查找索引...")

    # 3. 构建映射B的查找表 (Lookup Table) 以提高速度
    # Key = text的前100个字符, Value = source_id
    b_lookup = {}
    for item in data_b:
        text = item.get('text', '')
        # 提取前100个字符作为指纹
        text_fingerprint = text[:100]
        b_lookup[text_fingerprint] = item.get('source_id')

    print("正在进行匹配...")

    # 4. 生成最终结果
    final_mapping = {}

    # 统计匹配情况
    match_count = 0
    miss_count = 0

    for key_a, text_a in data_a.items():
        # 同样提取A中text的前100个字符
        search_key = text_a[:100]

        # 在B的查找表中寻找
        if search_key in b_lookup:
            # 找到了：映射为 B 的 source_id
            final_mapping[key_a] = b_lookup[search_key]
            match_count += 1
        else:
            # 没找到：保持不变，映射为 A 自己的 key
            final_mapping[key_a] = key_a
            miss_count += 1

    # 5. 导出结果
    print(f"正在保存结果到 {output_path} ...")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_mapping, f, indent=4, ensure_ascii=False)

    print("-" * 30)
    print(f"处理完成！")
    print(f"成功匹配: {match_count} 条")
    print(f"未匹配到 (保持原样): {miss_count} 条")
    print(f"总计: {len(final_mapping)} 条")


# ==========================================
# 在这里配置你的文件名
# ==========================================
if __name__ == "__main__":
    # 假设你的文件名为 mapping_a.json 和 mapping_b.json
    # 结果将保存为 result_mapping.json
    create_id_mapping(
        file_a_path='source_texts.json',
        file_b_path=r'C:\Users\Administrator\Desktop\astroWeaver\eval\source_map_oneke.json',
        output_path='result_mapping.json'
    )