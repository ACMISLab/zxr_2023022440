import json
import os
import sys
import re
from tqdm import tqdm

# ================= 配置区域 =================

# 1. 输入输出文件路径
INPUT_FILE = "astorag_600_source.json"      # 你的输入JSON文件路径
OUTPUT_FILE = "output_results.json" # 结果保存路径

# 2. 模型配置 (请根据实际情况修改)
MODEL_NAME = "deepseek-v3.1"
API_KEY = "REDACTED_API_KEY"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 3. 任务配置
TASK_TYPE = "Base"
MODE = "standard"

# 4. 通用提示词 (已添加防幻觉约束)
INSTRUCTION = """
请分析提供的文本，提取其中的关键实体、属性以及实体之间的关系，构建天文知识图谱数据。

"""

# ===========================================

# 尝试加载 OneKE 环境配置
try:
    # 尝试从当前目录的 config 文件夹加载
    sys.path.append(os.getcwd())
    from config.settings import ONEKE_CONFIG
    oneke_path = ONEKE_CONFIG["source_path"]
    if oneke_path.exists():
        sys.path.insert(0, str(oneke_path))
    else:
        sys.path.insert(0, os.path.abspath("./OneKE"))
        sys.path.insert(0, os.path.abspath("./src"))
except ImportError:
    # 备用路径加载
    sys.path.insert(0, os.path.abspath("."))
    sys.path.insert(0, os.path.abspath("./OneKE"))

# 导入 OneKE 核心模块
try:
    from models import *
    from pipeline import Pipeline
except ImportError as e:
    print(f"❌ 无法导入 OneKE 模块。请确保脚本放在项目根目录下，且已安装依赖。\n错误信息: {e}")
    sys.exit(1)

# 模型分类逻辑 (保持与 app.py 一致)
def get_model_category(model_name_or_path):
    if model_name_or_path in ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o", "o3-mini"]:
        return ChatGPT
    elif model_name_or_path in ["deepseek-chat", "deepseek-reasoner"]:
        return DeepSeek
    elif model_name_or_path in ["qwen-max", "qwen-plus", "qwen-turbo", "qwen-long", "deepseek-v3.1"]:
        return Aliyun
    elif re.search(r'(?i)llama', model_name_or_path):
        return LLaMA
    elif re.search(r'(?i)qwen', model_name_or_path):
        return Qwen
    elif re.search(r'(?i)minicpm', model_name_or_path):
        return MiniCPM
    elif re.search(r'(?i)chatglm', model_name_or_path):
        return ChatGLM
    else:
        return BaseEngine

def load_input_data(filepath):
    """读取并验证输入JSON文件"""
    if not os.path.exists(filepath):
        print(f"❌ 错误：找不到输入文件 {filepath}")
        return []
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        if not isinstance(data, list):
            print("❌ 错误：输入JSON必须是一个列表 (List)。")
            return []
            
        print(f"✅ 成功加载 {len(data)} 条数据")
        return data
    except json.JSONDecodeError:
        print(f"❌ 错误：文件 {filepath} 不是有效的 JSON 格式。")
        return []
    except Exception as e:
        print(f"❌ 读取文件出错: {e}")
        return []

def main():
    # 1. 加载数据
    input_data = load_input_data(INPUT_FILE)
    if not input_data:
        return

    print(f"🤖 初始化模型: {MODEL_NAME}")
    
    # 2. 初始化 Pipeline
    try:
        ModelClass = get_model_category(MODEL_NAME)
        kwargs = {"model_name_or_path": MODEL_NAME}
        if API_KEY: kwargs["api_key"] = API_KEY
        if BASE_URL and BASE_URL != "Default": kwargs["base_url"] = BASE_URL
            
        pipeline = Pipeline(ModelClass(**kwargs))
    except Exception as e:
        print(f"❌ Pipeline 初始化失败: {e}")
        return

    final_results = []

    # 3. 批量处理
    print("🚀 开始提取任务...")
    for idx, item in enumerate(tqdm(input_data, desc="Processing")):
        # 处理输入数据格式：可能是纯字符串，也可能是包含 'text' 字段的字典
        if isinstance(item, str):
            text_content = item
        elif isinstance(item, dict) and "text" in item:
            text_content = item["text"]
        else:
            text_content = str(item) # 强制转换

        try:
            # 执行提取
            _, _, generated_schema, extraction_result = pipeline.get_extract_result(
                task=TASK_TYPE,
                text=text_content,
                use_file=False,
                file_path=None,
                instruction=INSTRUCTION, # 使用新的通用防幻觉提示词
                constraint="",
                mode=MODE,
                three_agents={},
                isgui=False,
                update_case=False,
                truth="",
                output_schema="",
                show_trajectory=False,
            )
            
            # 尝试解析结果字符串为JSON对象，以便保存时格式更整洁
            try:
                if isinstance(generated_schema, str):
                    # 简单的清理，防止markdown代码块符号干扰
                    clean_schema = generated_schema.replace("```json", "").replace("```", "")
                    schema_json = json.loads(clean_schema)
                else:
                    schema_json = generated_schema
            except:
                schema_json = generated_schema

            # 组装结果
            record = {
                "id": idx + 1,
                "input_text_preview": text_content[:100] + "...",
                "schema": schema_json,
                "knowledge_graph": extraction_result
            }
            final_results.append(record)
            
        except Exception as e:
            print(f"\n⚠️ 第 {idx+1} 条数据处理失败: {e}")
            final_results.append({
                "id": idx + 1,
                "error": str(e),
                "raw_text": text_content
            })

    # 4. 保存结果
    try:
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(final_results, f, ensure_ascii=False, indent=4)
        print(f"\n🎉 全部完成！结果已保存至: {os.path.abspath(OUTPUT_FILE)}")
    except Exception as e:
        print(f"❌ 保存结果文件失败: {e}")

if __name__ == "__main__":
    main()