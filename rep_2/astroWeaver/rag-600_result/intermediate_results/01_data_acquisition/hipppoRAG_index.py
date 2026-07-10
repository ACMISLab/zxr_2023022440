import json
import os

# 输入和输出文件
INPUT_FILE = 'astorag_600_source.json'  # 你之前生成的数组文件
OUTPUT_CORPUS = 'my_corpus.jsonl'  # HippoRAG 需要的格式


def prepare_corpus_for_hipporag():
    print(f"正在读取 {INPUT_FILE}...")
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data_list = json.load(f)

    print(f"正在转换格式...")
    with open(OUTPUT_CORPUS, 'w', encoding='utf-8') as f_out:
        for idx, text in enumerate(data_list):
            # HippoRAG 需要 idx, title, text
            # 由于我们没有标题，截取前50个字符作为伪标题，或者直接叫 "Doc_N"
            title = text.split('\n')[0][:50] if '\n' in text else text[:50]

            entry = {
                "idx": idx,
                "title": f"Doc_{idx}",  # 或者使用 title 变量
                "text": text
            }
            # 写入一行 JSONL
            f_out.write(json.dumps(entry, ensure_ascii=False) + "\n")

    print(f"转换完成！已生成 {OUTPUT_CORPUS}，共 {len(data_list)} 条文档。")
    print("请将此文件移动到 HippoRAG 项目的 data 目录下（例如 data/my_dataset/corpus.jsonl）")


if __name__ == "__main__":
    prepare_corpus_for_hipporag()