import asyncio
import json
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from EL.relik import entityLinking
from LLMs.models import get_deepseek_v32 as getDeepSeekResponse

proxies = {
    "http": "http://127.0.0.1:7897",
    "https": "http://127.0.0.1:7897",
}

_search_cache = {}
_search_cache_file = 'wikidata_search_cache.json'
_search_cache_lock = threading.Lock()
_rate_limit_lock = threading.Lock()
_last_request_time = 0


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


def safe_request(url, params, my_proxies, max_retries=5):
    headers = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(max_retries):
        try:
            response = requests.get(url, headers=headers, params=params, proxies=my_proxies)
            if response.status_code == 429:
                wait = 2 ** attempt
                print(f"429 Too Many Requests, waiting {wait}s...")
                time.sleep(wait)
                if attempt < max_retries - 1:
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


def searchWikiID(query, language='en', limit=1):
    cache_key = f"{query}|{language}|{limit}"
    with _search_cache_lock:
        if cache_key in _search_cache:
            return _search_cache[cache_key]

    global _last_request_time
    with _rate_limit_lock:
        elapsed = time.time() - _last_request_time
        if elapsed < 0.4:
            time.sleep(0.4 - elapsed)
        _last_request_time = time.time()

    url = "https://www.wikidata.org/w/api.php"
    params = {
        'action': 'wbsearchentities',
        'format': 'json',
        'search': query,
        'language': language,
        'type': 'item',
        'limit': limit
    }
    try:
        re_json = safe_request(url, params, proxies)
        result = re_json["search"]
    except Exception as e:
        print(f"searchWikiID error: {e}")
        result = []

    with _search_cache_lock:
        _search_cache[cache_key] = result
    _save_search_cache()
    return result


def getWikidataEntity(entityLabels):
    results = {}
    for item in entityLabels:
        jsonData = searchWikiID(item)
        if jsonData:
            for tempItem in jsonData:
                id = tempItem.get('id')
                label = tempItem.get('label')
                description = tempItem.get('description')
                if label and description:
                    results[id] = {'text': label, 'wikidata': id, 'definition': description}
    return results


def llmForEntityExtract(query, top_k):
    prompt = f""" I need you to help me understand the user's request and identify the entities involved in the user's query. Your task is simple: recognize the user's request and generate the parameters accordingly. Please note that when extracting, only the noun form is required! No plural forms or other forms of nouns, etc.
    Here's an example:
    Input: I want to know how long the Earth's diameter is in the Solar System.
    Output: "the Solar System", "Earth"
    Now please just output no more than {top_k} entities, and put the main entity in the first position. the user input is:
    """
    item_string, _ = getDeepSeekResponse(prompt, query)
    pattern = r'"(.*?)"'
    matches = re.findall(pattern, item_string)
    print(matches)
    return matches


from concurrent.futures import ThreadPoolExecutor

def _getRelikIDs(query):
    res_json = entityLinking(query)
    res = json.loads(res_json)
    return [item["wikidata"] for item in res]

def _getLLMIDs(query, top_k):
    entityLabels = llmForEntityExtract(query, top_k)
    result = getWikidataEntity(entityLabels)
    return list(result.keys())

def getEntityResult(query, top_k):
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_relik = executor.submit(_getRelikIDs, query)
        future_llm = executor.submit(_getLLMIDs, query, top_k)
        EL_IDs = future_relik.result()
        LLM_IDs = future_llm.result()
    return EL_IDs, LLM_IDs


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
                'Entity': subject,
                'Relation': relation,
                'Question': question
            })
            if max_samples and len(data) >= max_samples:
                break
    return data


if __name__ == '__main__':
    input_file = '../dataset/SimpleQuestion/annotated_wd_data_test.txt'
    output_file = './test_result/el_relik.json'
    max_samples = 3000

    os.makedirs('./test_result', exist_ok=True)
    data = load_data(input_file, max_samples=max_samples)
    print(f"Loaded {len(data)} samples")

    output_data = []

    def process_row(index, row):
        time.sleep(0.3)
        EL_IDs, LLM_IDs = getEntityResult(row['Question'], 5)
        result = {
            'GoldenEntity': row['Entity'],
            'Relation': row['Relation'],
            'EL_Entities': EL_IDs,
            'LLM_Entities': LLM_IDs
        }
        with open(output_file, 'a', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)
            f.write('\n')
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(process_row, idx, row): idx for idx, row in enumerate(data)}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            try:
                output_data.append(future.result())
            except Exception as exc:
                print(f'Generated an exception: {exc}')

    print("Processing completed.")

    # Evaluate
    metrics = {'EL': {'top1': 0, 'top3': 0, 'top5': 0}, 'LLM': {'top1': 0, 'top3': 0, 'top5': 0}}
    combined_counts = {'top1': 0, 'top3': 0, 'top5': 0}
    total = len(output_data)

    for entry in output_data:
        golden = entry['GoldenEntity']
        el = entry.get('EL_Entities', [])
        llm = entry.get('LLM_Entities', [])
        for level in ['top1', 'top3', 'top5']:
            n = int(level[3:])
            el_top = el[:n]
            llm_top = llm[:n]
            if golden in el_top:
                metrics['EL'][level] += 1
            if golden in llm_top:
                metrics['LLM'][level] += 1
            combined = list(set(el_top + llm_top))
            if golden in combined:
                combined_counts[level] += 1

    print("\n=== Entity Linking Evaluation ===")
    for method in metrics:
        print(f"\n{method}:")
        for level, score in metrics[method].items():
            print(f"  {level}: {score / total * 100:.2f}%")
    print("\nCombined:")
    for level, score in combined_counts.items():
        print(f"  {level}: {score / total * 100:.2f}%")
