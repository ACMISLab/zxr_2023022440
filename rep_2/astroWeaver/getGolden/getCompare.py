import json
import pandas as pd

def process_data(extracted_attributes_path, extracted_events_path, extracted_relations_path, extracted_results_path, output_excel_path):
    """
    处理JSONL和JSON文件，将数据提取并存储到XLSX文件中。

    Args:
        extracted_attributes_path (str): extracted_attributes.jsonl 文件路径。
        extracted_events_path (str): extracted_events.jsonl 文件路径。
        extracted_relations_path (str): extracted_relations.jsonl 文件路径。
        extracted_results_path (str): extracted_results.json 文件路径。
        output_excel_path (str): 输出的XLSX文件路径。
    """

    # 1. 读取 extracted_results.json 文件
    with open(extracted_results_path, 'r', encoding='utf-8') as f:
        extracted_results_data = json.load(f)

    # 准备一个字典来存储最终的数据，以text_id为键
    processed_data = {}
    for item in extracted_results_data:
        text_id = item['text_id']
        processed_data[text_id] = {
            'text_id': text_id,
            'source_text': item.get('source_text', ''),
            'golden_attributes': item.get('extracted_attributes', []),
            'golden_relations': item.get('extracted_relations', []),
            'golden_events': item.get('extracted_events', []),
            'LLM_attributes': [],
            'LLM_relations': [],
            'LLM_events': []
        }

    # 2. 读取 extracted_attributes.jsonl
    with open(extracted_attributes_path, 'r', encoding='utf-8') as f:
        for line in f:
            attr_data = json.loads(line)
            text_id = attr_data.get('source_id')
            if text_id in processed_data:
                # 移除 confidence 和 text_id, source_id 字段，保持格式一致性
                attr_to_store = {k: v for k, v in attr_data.items() if k not in ['confidence', 'text_id', 'source_id']}
                processed_data[text_id]['LLM_attributes'].append(attr_to_store)

    # 3. 读取 extracted_events.jsonl
    with open(extracted_events_path, 'r', encoding='utf-8') as f:
        for line in f:
            event_data = json.loads(line)
            text_id = event_data.get('source_id')
            if text_id in processed_data:
                # 移除 confidence 和 text_id, source_id 字段
                event_to_store = {k: v for k, v in event_data.items() if k not in ['confidence', 'text_id', 'source_id']}
                processed_data[text_id]['LLM_events'].append(event_to_store)

    # 4. 读取 extracted_relations.jsonl
    with open(extracted_relations_path, 'r', encoding='utf-8') as f:
        for line in f:
            rel_data = json.loads(line)
            text_id = rel_data.get('source_id')
            if text_id in processed_data:
                # 移除 confidence 和 text_id, source_id 字段
                rel_to_store = {k: v for k, v in rel_data.items() if k not in ['confidence', 'text_id', 'source_id']}
                processed_data[text_id]['LLM_relations'].append(rel_to_store)

    # 将字典的值转换为列表，以便创建DataFrame
    df = pd.DataFrame(list(processed_data.values()))

    # 5. 存储到XLSX文件
    df.to_excel(output_excel_path, index=False, engine='openpyxl')
    print(f"数据已成功提取并存储到 {output_excel_path}")

# 示例用法：
if __name__ == "__main__":
    extracted_attributes_file = r'C:\Users\Administrator\Desktop\astroWeaver\data\output\result_output\intermediate_results\02_information_extraction\extracted_attributes.jsonl'
    extracted_events_file = r'C:\Users\Administrator\Desktop\astroWeaver\data\output\result_output\intermediate_results\02_information_extraction\extracted_events.jsonl'
    extracted_relations_file = r'C:\Users\Administrator\Desktop\astroWeaver\data\output\result_output\intermediate_results\02_information_extraction\extracted_relations.jsonl'
    extracted_results_file = r'C:\Users\Administrator\Desktop\astroWeaver\getGolden\extracted_results_filtered_deepseek.json'
    output_excel_file = r'C:\Users\Administrator\Desktop\astroWeaver\getGolden\extracted_data.xlsx'



    process_data(extracted_attributes_file, extracted_events_file, extracted_relations_file, extracted_results_file, output_excel_file)

    # 你可以打开生成的 extracted_data.xlsx 文件查看结果
    print(f"请检查文件：{output_excel_file}")