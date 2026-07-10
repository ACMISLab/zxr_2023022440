import json
import os
import sys
import re
import time
import threading
import concurrent.futures
from tqdm import tqdm

# ================= 配置区域 =================
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

INPUT_FILE = "astorag_600_source.json"
OUTPUT_FILE = "output_results.json"
TEMP_FILE = "output_results.jsonl"  # 临时文件，防止中断丢失

MODEL_NAME = "deepseek-v3.1"
API_KEY = "REDACTED_API_KEY"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

TASK_TYPE = "Base"
MODE = "standard"

# 建议 Docker 环境下不要设置太高，5-8 比较合适
MAX_WORKERS = 1
# 批量写入的数量
BATCH_SIZE = 5

INSTRUCTION = """
请分析提供的文本，提取其中的关键实体、属性以及实体之间的关系，构建天文知识图谱数据。
请确保提取的信息准确无误，并以结构化的JSON格式输出。
"""
# ===========================================

# 导入 OneKE 逻辑 (保持不变)
try:
    sys.path.append(os.getcwd())
    from config.settings import ONEKE_CONFIG

    oneke_path = ONEKE_CONFIG["source_path"]
    if oneke_path.exists():
        sys.path.insert(0, str(oneke_path))
    else:
        sys.path.insert(0, os.path.abspath("./OneKE"))
        sys.path.insert(0, os.path.abspath("./src"))
except ImportError:
    sys.path.insert(0, os.path.abspath("."))
    sys.path.insert(0, os.path.abspath("./OneKE"))

try:
    from models import *
    from pipeline import Pipeline
except ImportError as e:
    print(f"❌ 无法导入 OneKE 模块: {e}")
    sys.exit(1)

# --- 全局变量 ---
# 线程本地存储：用于存放每个线程独立的 Pipeline 实例
thread_local_storage = threading.local()

# 结果缓冲区和锁
result_buffer = []
write_lock = threading.Lock()


def get_model_category(model_name_or_path):
    if model_name_or_path in ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o", "o3-mini"]:
        return ChatGPT
    elif model_name_or_path in ["deepseek-chat", "deepseek-reasoner"]:
        return DeepSeek
    elif model_name_or_path in ["qwen-max", "qwen-plus", "qwen-turbo", "qwen-long", "deepseek-v3", "deepseek-v3.1"]:
        return Aliyun
    elif re.search(r'(?i)llama', model_name_or_path):
        return LLaMA
    elif re.search(r'(?i)qwen', model_name_or_path):
        return Qwen
    else:
        return BaseEngine


def get_thread_pipeline():
    """
    获取当前线程的 Pipeline 实例。
    如果当前线程还没有实例，就创建一个并存入 thread_local_storage。
    这样可以避免重复创建对象，解决内存泄漏和速度变慢的问题。
    """
    if not hasattr(thread_local_storage, "pipeline"):
        # print(f"🔧 线程 {threading.current_thread().name} 初始化 Pipeline...")
        ModelClass = get_model_category(MODEL_NAME)
        kwargs = {"model_name_or_path": MODEL_NAME}
        if API_KEY: kwargs["api_key"] = API_KEY
        if BASE_URL and BASE_URL != "Default": kwargs["base_url"] = BASE_URL
        thread_local_storage.pipeline = Pipeline(ModelClass(**kwargs))

    return thread_local_storage.pipeline


def flush_buffer(force=False):
    """
    将缓冲区的数据写入文件
    """
    global result_buffer
    with write_lock:
        if not result_buffer:
            return

        # 如果强制写入，或者缓冲区达到 BATCH_SIZE
        if force or len(result_buffer) >= BATCH_SIZE:
            try:
                with open(TEMP_FILE, "a", encoding="utf-8") as f:
                    for item in result_buffer:
                        f.write(json.dumps(item, ensure_ascii=False) + "\n")
                # print(f"💾 已保存 {len(result_buffer)} 条数据")
                result_buffer = []  # 清空缓冲区
            except Exception as e:
                print(f"❌ 写入文件失败: {e}")


def process_single_item(args):
    idx, item = args
    text_content = ""
    record_id = idx + 1

    if isinstance(item, str):
        text_content = item
    elif isinstance(item, dict):
        text_content = item.get("text", str(item))
        if "id" in item:
            record_id = item["id"]
    else:
        text_content = str(item)

    try:
        # ✅ 获取复用的 Pipeline 实例
        pipeline = get_thread_pipeline()

        _, _, generated_schema, extraction_result = pipeline.get_extract_result(
            task=TASK_TYPE,
            text=text_content,
            use_file=False,
            file_path=None,
            instruction=INSTRUCTION,
            constraint="",
            mode=MODE,
            three_agents={},
            isgui=False,
            update_case=False,
            truth="",
            output_schema="",
            show_trajectory=False,
        )

        # Schema 清洗逻辑
        try:
            if isinstance(generated_schema, str):
                clean_schema = generated_schema.replace("```json", "").replace("```", "")
                try:
                    schema_json = json.loads(clean_schema)
                except:
                    schema_json = clean_schema
            else:
                schema_json = generated_schema
        except:
            schema_json = generated_schema

        result = {
            "id": record_id,
            "source_text": text_content,
            "status": "success",
            "schema": schema_json,
            "knowledge_graph": extraction_result
        }

    except Exception as e:
        result = {
            "id": record_id,
            "source_text": text_content,
            "status": "error",
            "error_message": str(e)
        }

    # ✅ 添加到缓冲区
    with write_lock:
        result_buffer.append(result)

    # ✅ 检查是否需要写入 (在锁外调用 flush 以减少阻塞，flush 内部有锁)
    flush_buffer(force=False)

    return result


def main():
    # 1. 加载数据
    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到文件: {INPUT_FILE}")
        return
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        input_data = json.load(f)

    # 2. 清理旧的临时文件
    if os.path.exists(TEMP_FILE):
        print(f"⚠️ 发现旧的临时文件 {TEMP_FILE}，正在删除...")
        os.remove(TEMP_FILE)

    print(f"🚀 开始处理 {len(input_data)} 条数据 | 线程数: {MAX_WORKERS} | 每 {BATCH_SIZE} 条写入一次")

    tasks = [(idx, item) for idx, item in enumerate(input_data)]

    # 3. 执行并发任务
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(process_single_item, task) for task in tasks]

        # 使用 tqdm 显示进度
        for _ in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Processing"):
            pass

    # 4. 循环结束后，强制写入缓冲区剩余的数据
    flush_buffer(force=True)

    # 5. 将 JSONL (临时文件) 转换为 最终 JSON 文件
    print("🔄 正在合并结果文件...")
    final_data = []
    if os.path.exists(TEMP_FILE):
        with open(TEMP_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    final_data.append(json.loads(line))

    # 排序
    try:
        final_data.sort(
            key=lambda x: int(x['id']) if isinstance(x['id'], int) or str(x['id']).isdigit() else str(x['id']))
    except:
        pass

    # 保存最终文件
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(final_data, f, ensure_ascii=False, indent=4)

    # 删除临时文件
    if os.path.exists(TEMP_FILE):
        os.remove(TEMP_FILE)

    print(f"🎉 完成！结果已保存至 {OUTPUT_FILE}")
    print(f"📊 成功率: {sum(1 for x in final_data if x['status'] == 'success')} / {len(final_data)}")


if __name__ == "__main__":
    main()