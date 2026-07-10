import json
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from LLMs.models import getModelResponse
from treeQA_Config import proxies

_search_cache = {}
_search_cache_file = 'wikidata_search_cache_v31.json'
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


def safe_request(url, params, my_proxies, max_retries=5):
    headers = {"User-Agent": "TreeQA-Experiment/1.0"}
    for attempt in range(max_retries):
        try:
            import requests
            response = requests.get(url, params=params, proxies=my_proxies, headers=headers)
            if response.status_code == 429:
                wait_time = 2 ** attempt
                print(f"Rate limited (429), waiting {wait_time}s...")
                time.sleep(wait_time)
                if attempt == max_retries - 1:
                    raise Exception("429 Too Many Requests after all retries")
                continue
            response.raise_for_status()
            return response.json()
        except Exception as e:
            if attempt < max_retries - 1:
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
    try:
        item_string, _ = getModelResponse(prompt, query, model_name="deepseek-v3.2")
        pattern = r'"(.*?)"'
        matches = re.findall(pattern, item_string)
        return matches
    except Exception as e:
        print(f"LLM extract error: {e}")
        return []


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


def main():
    # Load original EL results
    with open('experiment_results/el_array.json', 'r', encoding='utf-8') as f:
        el_data = json.load(f)

    # Build lookup by index (el_array.json preserves original order)
    el_lookup = {}
    for idx, item in enumerate(el_data):
        el_lookup[idx] = item

    # Load full dataset with Questions
    raw_data = load_data('../dataset/SimpleQuestion/annotated_wd_data_test.txt', max_samples=3000)

    print(f"EL results: {len(el_data)}, Raw data: {len(raw_data)}")

    output_data = []

    def process_row(idx):
        time.sleep(0.6)
        row = raw_data[idx]
        query = row['Question']
        entityLabels = llmForEntityExtract(query, 5)
        result = getWikidataEntity(entityLabels)
        LLM_IDs = list(result.keys())

        if idx in el_lookup:
            el_item = el_lookup[idx]
            out = {
                'GoldenEntity': el_item['GoldenEntity'],
                'Relation': el_item['Relation'],
                'EL_Entities': el_item['EL_Entities'],
                'LLM_Entities': LLM_IDs,
                'Question': query
            }
        else:
            out = {
                'GoldenEntity': row['GoldenEntity'],
                'Relation': row['Relation'],
                'EL_Entities': [],
                'LLM_Entities': LLM_IDs,
                'Question': query
            }
        output_data.append((idx, out))
        return idx

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(process_row, idx): idx for idx in range(len(raw_data))}
        for future in tqdm(as_completed(futures), total=len(futures), desc="LLM Re-run"):
            try:
                future.result()
            except Exception as exc:
                print(f'Exception: {exc}')

    # Sort by index and save
    output_data.sort(key=lambda x: x[0])
    final = [item[1] for item in output_data]

    with open('experiment_results/el_v31.json', 'w', encoding='utf-8') as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    # Evaluate
    metrics = {'EL': {'top1': 0, 'top3': 0, 'top5': 0}, 'LLM': {'top1': 0, 'top3': 0, 'top5': 0}}
    combined_counts = {'top1': 0, 'top3': 0, 'top5': 0}
    total = len(final)

    for entry in final:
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

    print('\n=== Evaluation (deepseek-v3.1) ===')
    for method in metrics:
        print(f'{method}:')
        for level in ['top1', 'top3', 'top5']:
            print(f'  {level}: {metrics[method][level]/total*100:.2f}%')
    print('Combined:')
    for level in ['top1', 'top3', 'top5']:
        print(f'  {level}: {combined_counts[level]/total*100:.2f}%')


if __name__ == '__main__':
    main()
