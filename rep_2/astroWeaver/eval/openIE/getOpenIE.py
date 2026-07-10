import json
import os
from stanfordcorenlp import StanfordCoreNLP
from tqdm import tqdm

# ================= 配置区域 =================
# 1. Stanford CoreNLP 解压后的文件夹路径
CORENLP_PATH = r"C:\Users\14029\Desktop\rep_2\openIE\stanford-corenlp-4.5.10\stanford-corenlp-4.5.10"

# 2. 输入输出文件
INPUT_FILE = r"C:\Users\Administrator\Desktop\astroWeaver\eval\source_map_oneke.json"
OUTPUT_FILE = "openie_triples.jsonl"


# ===========================================

def extract_openie_triples():
    # --- 1. 环境检查 ---
    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到输入文件: {INPUT_FILE}")
        return

    if not os.path.exists(CORENLP_PATH):
        print(f"❌ 找不到 CoreNLP 路径: {CORENLP_PATH}")
        return

    print("⏳ 正在启动 Stanford CoreNLP Server (请确保已安装 Java)...")

    nlp = None
    try:
        # 优化点：增加 timeout (毫秒)，设为 30秒 或 60秒，防止长句解析超时
        # quiet=True 可以减少 Java 后台的日志输出
        nlp = StanfordCoreNLP(CORENLP_PATH, memory='4g', lang='en', timeout=30000, quiet=False)
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        print("提示: 请检查 Java 是否安装，或端口 9000 是否被占用。")
        return

    print("✅ CoreNLP 启动成功！开始提取...")

    # --- 2. 加载数据 ---
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
            # 检查数据格式是否为列表
            if not isinstance(data_list, list):
                print("❌ 输入 JSON 格式错误：根节点应该是列表 [...]")
                nlp.close()
                return
    except json.JSONDecodeError:
        print("❌ 输入文件不是有效的 JSON 格式")
        nlp.close()
        return

    # --- 3. 定义属性 ---
    # 显式指定 pipeline，确保稳定性
    props = {
        'annotators': 'tokenize,ssplit,pos,depparse,natlog,openie',
        'pipelineLanguage': 'en',
        'outputFormat': 'json',
        # 'openie.resolve_coref': 'true' # 如果需要共指消解（如把 He 替换为 Mike），取消注释，但速度会变慢
    }

    # --- 4. 逐条处理 ---
    success_count = 0
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out:
        for item in tqdm(data_list, desc="Extracting"):
            # 优化点：使用 .get 防止报错
            source_id = item.get('source_id', 'unknown_id')
            text = item.get('text', '')

            if not isinstance(text, str) or not text.strip():
                continue

            try:
                # 调用 CoreNLP
                output = nlp.annotate(text, properties=props)

                # 某些情况下 output 可能是字符串形式的报错信息，尝试解析
                if isinstance(output, str):
                    try:
                        output_json = json.loads(output)
                    except json.JSONDecodeError:
                        # 如果返回的不是 JSON，说明 CoreNLP 内部报错了
                        continue
                else:
                    output_json = output

                # 解析结果
                if 'sentences' in output_json:
                    for sentence in output_json['sentences']:
                        # 检查是否有 openie 结果
                        if 'openie' in sentence:
                            for triple in sentence['openie']:
                                record = {
                                    "source_id": source_id,
                                    "subject": triple['subject'],
                                    "predicate": triple['relation'],
                                    "object": triple['object'],
                                    "confidence": triple.get('confidence', 0.0),
                                    # 可选：保留原始句子以便核对
                                    # "sentence": " ".join([t['word'] for t in sentence['tokens']])
                                }
                                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                                success_count += 1

            except Exception as e:
                # 捕获单条数据的异常，不影响整体运行
                # print(f"⚠️ ID {source_id} 处理出错: {e}")
                pass

    # --- 5. 关闭连接 ---
    nlp.close()
    print(f"\n🎉 提取完成！共生成 {success_count} 个三元组。")
    print(f"结果已保存至: {OUTPUT_FILE}")


if __name__ == "__main__":
    extract_openie_triples()