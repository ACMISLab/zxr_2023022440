import json
import re
import time
import asyncio
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

# 添加父目录到路径，以便导入项目模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 使用项目中的模块
from LLMs.models import getModelResponse
from entitylinking.ELModels import relikEntityLinking
from treeQA_Config import proxies

# 全局搜索缓存
_search_cache = {}
_search_cache_file = 'wikidata_search_cache.json'
_search_cache_lock = threading.Lock()


def _load_search_cache():
    global _search_cache
    if os.path.exists(_search_cache_file):
        try:
            with open(_search_cache_file, 'r', encoding='utf-8') as f:
                _search_cache = json.load(f)
        except Exception:
            _search_cache = {}


def _save_search_cache():
    with _search_cache_lock:
        with open(_search_cache_file, 'w', encoding='utf-8') as f:
            json.dump(_search_cache, f, ensure_ascii=False)


_load_search_cache()

# 完全复制 component_test/entityLinking.py 的 safe_request
def safe_request(url, params, my_proxies, max_retries=5):
    headers = {"User-Agent": "TreeQA-Experiment/1.0"}
    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, proxies=my_proxies, headers=headers)
            if response.status_code == 429:
                wait_time = 2 ** attempt
                print(f"Rate limited (429), waiting {wait_time}s...")
                time.sleep(wait_time)
                if attempt == max_retries - 1:
                    raise requests.exceptions.HTTPError("429 Too Many Requests after all retries")
                continue
            response.raise_for_status()
            return response.json()
        except (requests.exceptions.ProxyError, requests.exceptions.ConnectionError) as e:
            if attempt < (max_retries - 1):
                print(f"Request failed: {e}. Retrying ({attempt + 1}/{max_retries})...")
                time.sleep(2 ** attempt)
            else:
                raise
    return None


# 全局锁，限制 Wikidata API 调用速率（最大 2 RPS）
_wikidata_lock = threading.Lock()

# 完全复制 component_test/entityLinking.py 的 searchWikiID（添加本地缓存）
def searchWikiID(query, language='en', limit=1):
    cache_key = f"{query}|{language}|{limit}"
    with _search_cache_lock:
        if cache_key in _search_cache:
            return _search_cache[cache_key]

    url = "https://www.wikidata.org/w/api.php"
    params = {
        'action': 'wbsearchentities',
        'format': 'json',
        'search': query,
        'language': language,
        'type': 'item',
        'limit': limit
    }
    re_json = safe_request(url, params, proxies)
    result = re_json["search"]

    with _search_cache_lock:
        _search_cache[cache_key] = result
    _save_search_cache()
    return result


# 完全复制 component_test/entityLinking.py 的 getWikidataEntity
def getWikidataEntity(entityLabels):
    results = {}
    for item in entityLabels:
        jsonData = searchWikiID(item)
        if jsonData:
            data = jsonData
            for tempItem in data:
                id = tempItem.get('id')
                label = tempItem.get('label')
                description = tempItem.get('description')
                if label and description:
                    results[id] = {'text': label, 'wikidata': id, 'definition': description}
    return results


# 完全复制 component_test/entityLinking.py 的 llmForEntityExtract（提示词完全一致）
def llmForEntityExtract(query, top_k):
    prompt = f""" I need you to help me understand the user's request and identify the entities involved in the user's query. Your task is simple: recognize the user's request and generate the parameters accordingly. Please note that when extracting, only the noun form is required! No plural forms or other forms of nouns, etc.
    Here's an example:
    Input: I want to know how long the Earth's diameter is in the Solar System.
    Output: "the Solar System", "Earth"
    Now please just output no more than {top_k} entities, and put the main entity in the first position. the user input is: 
    """
    try:
        item_string, _ = getModelResponse(prompt, query)
        # 使用正则表达式来匹配被双引号包围的内容，包括空字符串
        pattern = r'"(.*?)"'
        matches = re.findall(pattern, item_string)
        print(matches)
        return matches
    except Exception as e:
        print(f"LLM extract error: {e}")
        return []


# 用 Relik 替代 Azure EL（Azure 在此网络环境下不可用）
def extract_entities_with_proxy(query):
    try:
        result_json = relikEntityLinking(query)
        return json.loads(result_json)
    except Exception as e:
        print(f"Relik error: {e}")
        return []


# 完全复制 component_test/entityLinking.py 的 getEntityResult
def getEntityResult(query, top_k):
    EL_IDs = []
    res = extract_entities_with_proxy(query)
    for item in res:
        EL_IDs.append(item["wikidata"])

    LLM_IDs = []
    entityLabels = llmForEntityExtract(query, top_k)
    result = getWikidataEntity(entityLabels)
    for item in result:
        LLM_IDs.append(item)

    return EL_IDs, LLM_IDs


# 加载 SimpleQuestion 数据（适配 TSV 格式）
def load_data(filepath, max_samples=None):
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 4:
                continue
            subject, relation, obj, question = parts[0], parts[1], parts[2], parts[3]
            if relation.startswith('R'):
                continue
            data.append({
                'GoldenEntity': subject,
                'Relation': relation,
                'Question': question
            })
            if max_samples and len(data) >= max_samples:
                break
    return data


# 完全复制 component_test/test_result/getELScore.py 的 evaluate_metrics
def evaluate_metrics(data, combine=False):
    metrics = {
        'EL': {'top1': 0, 'top3': 0, 'top5': 0},
        'LLM': {'top1': 0, 'top3': 0, 'top5': 0}
    }
    combined_counts = {'top1': 0, 'top3': 0, 'top5': 0}
    total_cases = len(data)

    for entry in data:
        golden_entity = entry['GoldenEntity']
        el_entities = entry.get('EL_Entities', [])
        llm_entities = entry.get('LLM_Entities', [])

        el_top = {
            'top1': el_entities[:1],
            'top3': el_entities[:3],
            'top5': el_entities[:5]
        }
        llm_top = {
            'top1': llm_entities[:1],
            'top3': llm_entities[:3],
            'top5': llm_entities[:5]
        }

        for level in ['top1', 'top3', 'top5']:
            if golden_entity in el_top[level]:
                metrics['EL'][level] += 1
            if golden_entity in llm_top[level]:
                metrics['LLM'][level] += 1

            if combine:
                combined = list(set(el_top[level] + llm_top[level]))
                if golden_entity in combined:
                    combined_counts[level] += 1

    for method in metrics:
        for level in metrics[method]:
            metrics[method][level] = (metrics[method][level] / total_cases) * 100

    combined_recall = {}
    if combine:
        for level in combined_counts:
            combined_recall[level] = (combined_counts[level] / total_cases) * 100

    return metrics, combined_recall if combine else None


def main():
    input_file = '../dataset/SimpleQuestion/annotated_wd_data_test.txt'
    output_file = 'experiment_results/el.json'
    max_samples = 3000  # None 表示跑全部，可改为 3000 或 1000

    os.makedirs('experiment_results', exist_ok=True)

    print("Loading data...")
    data = load_data(input_file, max_samples=max_samples)
    print(f"Loaded {len(data)} samples")

    output_data = []

    def process_row(index, row):
        time.sleep(0.6)  # Rate limit to avoid 429
        EL_IDs, LLM_IDs = getEntityResult(row['Question'], 5)
        result = {
            'GoldenEntity': row['GoldenEntity'],
            'Relation': row['Relation'],
            'EL_Entities': EL_IDs,
            'LLM_Entities': LLM_IDs
        }
        with open(output_file, 'a', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)
            f.write('\n')
        return result

    # Load existing results for resume
    processed_indices = set()
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                existing_count = 0
                for line in f:
                    line = line.strip()
                    if line:
                        existing_count += 1
            processed_indices = set(range(existing_count))
            print(f"Resuming from {existing_count} existing results")
        except Exception as e:
            print(f"Failed to load existing results: {e}")

    data_to_process = [(idx, row) for idx, row in enumerate(data) if idx not in processed_indices]
    print(f"Remaining samples to process: {len(data_to_process)}")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(process_row, idx, row): idx for idx, row in data_to_process}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            try:
                output_data.append(future.result())
            except Exception as exc:
                print(f'Generated an exception: {exc}')

    print("Processing completed.")

    # 评估
    results, combined = evaluate_metrics(output_data, combine=True)
    print("\n层级化召回率评估:")
    for method in results:
        print(f"\n{method}:")
        for level, score in results[method].items():
            print(f"  {level}: {score:.2f}%")

    if combined:
        print("\n组合策略表现:")
        for level, score in combined.items():
            print(f"  {level}: {score:.2f}%")


if __name__ == '__main__':
    main()
