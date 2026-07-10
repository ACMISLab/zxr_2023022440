import csv
import json
import os


def create_error_subset(csv_file, json_file, output_file):
    error_ids = set()

    print(f"正在读取 CSV: {csv_file} ...")

    # ================= 修改点 =================
    # 尝试使用 gb18030 编码读取（兼容 GBK 和中文 Windows 环境）
    # 如果还是报错，可以尝试 encoding='latin-1'
    try:
        with open(csv_file, mode='r', encoding='gb18030') as f:
            reader = csv.DictReader(f)
            for row in reader:
                # 获取 correct 字段
                is_correct_str = row.get('correct', '').strip().lower()

                # 判断错误逻辑
                if is_correct_str in ['false', '0', 'no', 'wrong']:
                    # 获取 ID
                    if 'id' in row:
                        error_ids.add(row['question'].strip())

        print(f"CSV 读取完毕，共找到 {len(error_ids)} 个错误样本 ID。")

    except UnicodeDecodeError:
        print("错误：文件编码依然无法识别。请尝试将 CSV 另存为 'CSV UTF-8' 格式，或者尝试 encoding='latin-1'")
        return
    except Exception as e:
        print(f"读取 CSV 出错: {e}")
        return
    # =========================================

    # 2. 读取原始 JSON 文件 (JSON 通常是 UTF-8，保持不变)
    print(f"正在读取 JSON: {json_file} ...")
    try:
        with open(json_file, mode='r', encoding='utf-8') as f:
            original_data = json.load(f)
    except Exception as e:
        print(f"读取 JSON 出错: {e}")
        return

    # 3. 筛选数据
    error_data = []
    match_count = 0

    for item in original_data:
        if 'question_rewrite' in item:
            # 确保 ID 格式一致（转字符串并去空格）
            current_id = str(item['question_rewrite']).strip()

            if current_id in error_ids:
                error_data.append(item)
                match_count += 1

    print(f"筛选完毕，从 JSON 中匹配到了 {match_count} 条数据。")

    # 4. 写入新的 JSON 文件
    print(f"正在写入文件: {output_file} ...")
    try:
        with open(output_file, mode='w', encoding='utf-8') as f:
            json.dump(error_data, f, ensure_ascii=False, indent=4)
        print(f"成功！文件已保存至: {output_file}")

    except Exception as e:
        print(f"写入文件出错: {e}")


# 配置你的文件名
csv_filename = 'qa_judge_wiki_astroWeaver_treeQA.csv'  # 你的文件名
json_filename = 'test.json'
output_filename = 'error_test.json'

if __name__ == '__main__':
    if os.path.exists(csv_filename) and os.path.exists(json_filename):
        create_error_subset(csv_filename, json_filename, output_filename)
    else:
        print(f"错误：找不到文件，请检查文件名是否正确。")