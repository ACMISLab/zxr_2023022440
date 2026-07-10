import json
import logging
from typing import Dict, List

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def complete_source_texts_no_extra_cleaning(
        source_texts_path: str,
        documents_jsonl_path: str,
        output_completed_path: str
) -> None:
    """
    尝试将 source_texts.json 中的不完整文本替换为 documents.jsonl 中匹配的完整文本。
    此版本不进行额外的文本清理，只处理首尾空格。

    Args:
        source_texts_path (str): source_texts.json 文件的路径。
        documents_jsonl_path (str): documents.jsonl 文件的路径。
        output_completed_path (str): 补充完整后保存的新 source_texts.json 文件的路径。
    """
    # 1. 加载 source_texts.json (包含不完整文本)
    source_texts_data: Dict[str, str] = {}
    try:
        with open(source_texts_path, 'r', encoding='utf-8') as f:
            source_texts_data = json.load(f)
        logger.info(f"Loaded {len(source_texts_data)} entries from '{source_texts_path}'.")
    except FileNotFoundError:
        logger.error(f"Source texts file not found: '{source_texts_path}'")
        return
    except json.JSONDecodeError:
        logger.error(f"Error decoding JSON from source texts file: '{source_texts_path}'")
        return
    except Exception as e:
        logger.error(f"An unexpected error occurred while loading source texts: {e}")
        return

    # 2. 加载 documents.jsonl (包含完整文本)
    documents_full_texts: List[str] = []
    try:
        with open(documents_jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    data = json.loads(s)
                    if isinstance(data, str):
                        documents_full_texts.append(data)
                    elif isinstance(data, dict):
                        if 'text' in data and isinstance(data['text'], str):
                            documents_full_texts.append(data['text'])
                        elif 'content' in data and isinstance(data['content'], str):
                            documents_full_texts.append(data['content'])
                        else:
                            documents_full_texts.append(s)
                    else:
                        documents_full_texts.append(s)
                except json.JSONDecodeError:
                    documents_full_texts.append(s)
        logger.info(f"Loaded {len(documents_full_texts)} full texts from '{documents_jsonl_path}'.")
    except FileNotFoundError:
        logger.error(f"Documents JSONL file not found: '{documents_jsonl_path}'")
        return
    except Exception as e:
        logger.error(f"An unexpected error occurred while loading documents JSONL: {e}")
        return

    # 3. 尝试补充完整 source_texts
    completed_source_texts = {}
    matched_count = 0

    # 预处理 source_texts 中的不完整文本，只进行 strip()
    cleaned_incomplete_texts: Dict[str, str] = {}
    for text_id, incomplete_text in source_texts_data.items():
        if incomplete_text and isinstance(incomplete_text, str):
            cleaned_incomplete_texts[text_id] = incomplete_text.strip()
        else:
            cleaned_incomplete_texts[text_id] = ""  # 处理空值或非字符串情况

    for text_id, cleaned_incomplete_text in cleaned_incomplete_texts.items():
        if not cleaned_incomplete_text:
            logger.warning(f"Skipping ID '{text_id}' due to empty or invalid incomplete text after stripping.")
            completed_source_texts[text_id] = source_texts_data.get(text_id, "")  # 保留原始值或空
            continue

        found_match = False
        for full_text in documents_full_texts:
            # 检查完整文本是否以清理后的不完整文本开头
            if full_text.startswith(cleaned_incomplete_text):
                completed_source_texts[text_id] = full_text
                matched_count += 1
                found_match = True
                logger.debug(
                    f"Matched ID '{text_id}' with full text starting with: '{cleaned_incomplete_text[:50]}...'")
                break  # 找到一个匹配就停止，假设一个ID只对应一个完整文本

        if not found_match:
            # 如果没有找到匹配，则保留原始的不完整文本
            completed_source_texts[text_id] = source_texts_data.get(text_id, "")
            logger.warning(
                f"Could not find a full text in '{documents_jsonl_path}' starting with incomplete text for ID: '{text_id}' (incomplete text: '{cleaned_incomplete_text[:100]}...')")

    logger.info(f"Successfully matched and completed {matched_count} out of {len(source_texts_data)} entries.")

    # 4. 保存补充完整后的 source_texts
    try:
        with open(output_completed_path, 'w', encoding='utf-8') as outfile:
            json.dump(completed_source_texts, outfile, ensure_ascii=False, indent=4)
        logger.info(f"Completed source texts saved to '{output_completed_path}'")
    except Exception as e:
        logger.error(f"Error saving completed source texts to file: {e}")


if __name__ == '__main__':
    # 请替换为您的实际文件路径
    source_texts_input_file = r"C:\Users\Administrator\Desktop\astroWeaver\data\output\result_output\intermediate_results\02_information_extraction\source_texts.json"
    documents_jsonl_input_file = r"C:\Users\Administrator\Desktop\astroWeaver\data\output\result_output\intermediate_results\01_data_acquisition\documents.jsonl"
    output_completed_source_texts_file = r"C:\Users\Administrator\Desktop\astroWeaver\getGolden\source_texts_completed_no_cleaning.json"  # 新的输出文件名

    complete_source_texts_no_extra_cleaning(
        source_texts_path=source_texts_input_file,
        documents_jsonl_path=documents_jsonl_input_file,
        output_completed_path=output_completed_source_texts_file
    )

    print(f"\n请检查 '{output_completed_source_texts_file}' 文件，它现在应该包含补充完整的文本。")
    print("然后，您可以在主程序中使用这个新的文件作为 source_texts_id_path。")
