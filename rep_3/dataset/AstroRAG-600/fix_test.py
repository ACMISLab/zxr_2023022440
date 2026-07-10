import json
import os


def fix_gold_answers(file_a_path, file_b_path, output_path):
    # 1. 读取文件 A
    print(f"正在读取文件 A: {file_a_path} ...")
    try:
        with open(file_a_path, 'r', encoding='utf-8') as f:
            data_a = json.load(f)
    except Exception as e:
        print(f"读取文件 A 失败: {e}")
        return

    # 2. 读取文件 B
    print(f"正在读取文件 B: {file_b_path} ...")
    try:
        with open(file_b_path, 'r', encoding='utf-8') as f:
            data_b = json.load(f)
    except Exception as e:
        print(f"读取文件 B 失败: {e}")
        return

    # 3. 构建 A 的查找字典 (Key: question_logic, Value: gold_answer)
    # 使用 strip() 去除可能存在的首尾空格，提高匹配率
    lookup_map = {}
    for item in data_a:
        if 'question_logic' in item and 'gold_answer' in item:
            q = item['question_logic'].strip()
            lookup_map[q] = item['gold_answer']

    print(f"文件 A 索引构建完成，共包含 {len(lookup_map)} 条基准数据。")

    # 4. 遍历 B 并进行替换
    update_count = 0
    match_count = 0

    for item in data_b:
        # 获取 B 中的问题
        q_b = item.get('question_original', '').strip()

        # 检查是否存在于 A 中
        if q_b in lookup_map:
            match_count += 1
            answer_a = lookup_map[q_b]
            answer_b = item.get('gold_answer')

            # 比较答案是否一致 (转为字符串比较以防类型差异)
            if str(answer_a) != str(answer_b):
                print(f"发现不一致 ID: {item.get('id', 'Unknown')}")
                print(f"  问题: {q_b}")
                print(f"  原答案 (B): {answer_b}")
                print(f"  新答案 (A): {answer_a}")
                print("-" * 30)

                # 执行替换
                item['gold_answer'] = answer_a
                update_count += 1

    # 5. 保存结果
    print(f"处理完成。")
    print(f"共匹配到 {match_count} 条相同问题。")
    print(f"共修正了 {update_count} 条不一致的答案。")

    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data_b, f, ensure_ascii=False, indent=4)
        print(f"修正后的文件已保存至: {output_path}")
    except Exception as e:
        print(f"保存文件失败: {e}")


# ================= 配置区域 =================
# 请将此处替换为你实际的文件路径
file_a_filename = r'C:\Users\Administrator\Desktop\astroQuery\astroRAGBench\raw_data\dataset_part1_simbad_fixed.json'  # 你的 A 文件 (基准文件)
file_b_filename = 'test.json'  # 你的 B 文件 (待修正文件)
output_filename = 'test_corrected.json'  # 输出的新文件

if __name__ == '__main__':
    # 简单的文件存在性检查
    if os.path.exists(file_a_filename) and os.path.exists(file_b_filename):
        fix_gold_answers(file_a_filename, file_b_filename, output_filename)
    else:
        print("错误：找不到输入文件，请检查文件名配置。")