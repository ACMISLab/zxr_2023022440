import ijson
import json
import os
from decimal import Decimal

# 1. 定义一个自定义的 JSON 编码器，用于处理 Decimal 类型
class DecimalEncoder(json.JSONEncoder):
    def default(self, obj):
        # 如果遇到 Decimal 类型，将其转换为 float
        if isinstance(obj, Decimal):
            return float(obj)
        return super(DecimalEncoder, self).default(obj)

def split_large_json(input_file):
    tasks = {
        "relations": "extracted_relations.jsonl",
        "events": "extracted_events.jsonl",
        "attributes": "extracted_attributes.jsonl"
    }

    base_dir = os.path.dirname(os.path.abspath(input_file))

    for key, output_filename in tasks.items():
        output_path = os.path.join(base_dir, output_filename)
        print(f"正在处理: {key} -> {output_filename} ...")
        
        try:
            with open(input_file, 'rb') as f_in:
                with open(output_path, 'w', encoding='utf-8') as f_out:
                    # 使用 ijson 流式读取
                    objects = ijson.items(f_in, f'{key}.item')
                    
                    count = 0
                    for obj in objects:
                        # 2. 修改此处：加入 cls=DecimalEncoder 参数
                        line = json.dumps(obj, ensure_ascii=False, cls=DecimalEncoder)
                        f_out.write(line + '\n')
                        count += 1
                        
                    print(f"  - 完成。共提取 {count} 条数据。")
                    
        except FileNotFoundError:
            print(f"错误: 找不到文件 {input_file}")
            return
        except Exception as e:
            print(f"处理 {key} 时发生错误: {e}")
            # 打印出具体的错误对象以便调试（如果还有问题的话）
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    # 请将此处修改为你实际的文件名
    source_file = r"C:\Users\Administrator\Desktop\astroWeaver\new_result\intermediate_results\02_information_extraction\information_extraction_result.json"
    
    # 如果文件就在当前目录下，直接运行即可
    if os.path.exists(source_file):
        split_large_json(source_file)
    else:
        print(f"请确认文件名是否正确，当前目录下未找到: {source_file}")