import json
import os
import pandas as pd
import math

def count_lines(filepath):
    """计算文件行数"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return sum(1 for _ in f)

def process_data(jsonl_file_paths, source_mapping_path, output_excel_path, total_sample_size=100, extract_all=False):
    """
    Args:
        jsonl_file_paths (list): 包含三个jsonl文件路径的列表
        source_mapping_path (str): 包含source_id对应文本的json文件路径
        output_excel_path (str): 输出excel的路径
        total_sample_size (int): 需要抽取的总条数 (默认100)
        extract_all (bool): 是否抽取全部数据 (如果为True，忽略total_sample_size)
    """
    
    # 1. 加载 source_id 到 文本 的映射数据
    print(f"正在加载文本映射文件: {source_mapping_path} ...")
    try:
        with open(source_mapping_path, 'r', encoding='utf-8') as f:
            text_mapping = json.load(f)
    except Exception as e:
        print(f"读取映射文件失败: {e}")
        return

    # 2. 计算每个文件的行数以确定抽取比例
    file_counts = []
    for path in jsonl_file_paths:
        if os.path.exists(path):
            count = count_lines(path)
            file_counts.append(count)
        else:
            print(f"错误: 文件不存在 - {path}")
            return

    total_lines = sum(file_counts)
    if total_lines == 0:
        print("所有文件为空，无法处理。")
        return

    print(f"文件行数统计: {file_counts}, 总行数: {total_lines}")

    # 3. 计算每个文件需要抽取的数量 (配额)
    quotas = []
    if extract_all:
        quotas = file_counts # 如果抽取全部，配额即为文件总行数
    else:
        # 根据比例分配 100 条数据
        current_sum = 0
        for i, count in enumerate(file_counts):
            # 最后一个文件拿剩余的所有配额，确保总数加起来等于 total_sample_size
            if i == len(file_counts) - 1:
                quota = total_sample_size - current_sum
            else:
                quota = math.floor((count / total_lines) * total_sample_size)
                current_sum += quota
            quotas.append(quota)
    
    print(f"各文件计划抽取数量: {quotas}")

    # 4. 开始抽取并匹配数据
    all_extracted_data = []

    for idx, filepath in enumerate(jsonl_file_paths):
        target_count = quotas[idx]
        current_count = 0
        
        print(f"正在处理文件 ({current_count}/{target_count}): {filepath}")
        
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if current_count >= target_count:
                    break
                
                try:
                    # 解析 jsonl 的每一行
                    row_data = json.loads(line.strip())
                    
                    # 获取 source_id
                    s_id = row_data.get("source_id")
                    
                    # 从映射文件中获取对应的文本
                    # 注意：如果映射文件中找不到该ID，text字段将显示 "Text Not Found"
                    matched_text = text_mapping.get(s_id, "Text Not Found")
                    
                    # 构建最终的数据字典
                    # 将 text 和 source_id 放在最前面，然后合并原始数据的其他字段
                    final_row = {
                        "source_id": s_id,
                        "text": matched_text
                    }
                    # 合并结构化数据 (subject, predicate, object, confidence, etc.)
                    final_row.update(row_data)
                    
                    all_extracted_data.append(final_row)
                    current_count += 1
                    
                except json.JSONDecodeError:
                    print(f"跳过无效的 JSON 行: {line[:50]}...")
                    continue

    # 5. 保存为 Excel
    if all_extracted_data:
        df = pd.DataFrame(all_extracted_data)
        
        # 调整列顺序，确保 source_id 和 text 在前 (可选优化)
        cols = list(df.columns)
        if "source_id" in cols and "text" in cols:
            cols.insert(0, cols.pop(cols.index("source_id")))
            cols.insert(1, cols.pop(cols.index("text")))
            df = df[cols]
            
        df.to_excel(output_excel_path, index=False)
        print(f"处理完成！成功抽取 {len(df)} 条数据，已保存至: {output_excel_path}")
    else:
        print("未抽取到任何数据。")

# ==========================================
# 配置区域：请在此处修改你的文件路径
# ==========================================

if __name__ == "__main__":
    # 输入三个 jsonl 文件的路径
    input_jsonl_files = [
        r"C:\path\to\your\data_part1.jsonl",
        r"C:\path\to\your\data_part2.jsonl",
        r"C:\path\to\your\data_part3.jsonl"
    ]

    # 输入包含 source_id 对应文本的 json 文件路径
    input_mapping_file = r"C:\path\to\your\source_text_mapping.json"

    # 输出 Excel 文件路径
    output_file = r"C:\path\to\your\output_result.xlsx"

    # 执行任务
    # extract_all=False 表示抽取100条并保持分布一致
    # extract_all=True 表示抽取所有数据
    process_data(
        jsonl_file_paths=input_jsonl_files, 
        source_mapping_path=input_mapping_file, 
        output_excel_path=output_file, 
        total_sample_size=100, 
        extract_all=False
    )