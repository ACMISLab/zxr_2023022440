import json
import os
import sys
import re
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from LLMs.models import getModelResponse
from treeQA_Config import proxies

# 加载关系缓存
def load_relation_cache():
    cache_file = 'relation_cache.json'
    if os.path.exists(cache_file):
        with open(cache_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


_relation_cache = load_relation_cache()


# 完全复制 component_test/relationLinking.py 的 process_row_llm
def process_row_llm(jsonitem, output_file):
    Entity_id = jsonitem['GoldenEntity']
    retrieve_relation_List = set()
    if not Entity_id:
        print(f"QId为空{Entity_id}")
        return None
    relaJson = _relation_cache.get(Entity_id, {})
    if not relaJson:
        print(f"QId {Entity_id} not in cache")
        return None

    if relaJson != {}:
        prompt_get_top6_entities = f"""
        现在请根据问题，从两个后续列表中分别选出3个最可能的关系，并且最相关的关系排在最前面。
            Question:{jsonitem['Question']}
            list1:{relaJson["pointing_relations"]}
            list2:{relaJson["pointed_relations"]}
        请注意你只需输出关系的id即可，请不要输出其他内容。
        参考输出json格式为：
        ["P400", "P1441", "P178", "P156", "P155", "P123"]
        """
        try:
            top6_entities, _ = getModelResponse(prompt_get_top6_entities, "现在请开始输出：")
        except Exception as e:
            print(f"LLM error: {e}")
            return None

        top6_entities = top6_entities.replace("```json", "").replace("```", "")
        try:
            json_data = json.loads(top6_entities)
        except json.JSONDecodeError:
            print("JSON格式错误")
            return None
        for item in json_data:
            retrieve_relation_List.add(item)
        result = {
            'GoldenEntity': jsonitem['GoldenEntity'],
            'Relation': jsonitem['Relation'],
            'RetrieveRelations': list(retrieve_relation_List)
        }
        # 实时写入结果
        with open(output_file, 'a', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)
            f.write('\n')
        return result
    else:
        return None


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


def evaluate_metrics(data):
    total = len(data)
    top1 = 0
    top3 = 0
    top6 = 0
    for entry in data:
        gt = entry['Relation']
        preds = entry.get('RetrieveRelations', [])
        if gt in preds[:1]:
            top1 += 1
        if gt in preds[:3]:
            top3 += 1
        if gt in preds[:6]:
            top6 += 1
    return {
        'top1': (top1 / total) * 100,
        'top3': (top3 / total) * 100,
        'top6': (top6 / total) * 100
    }


def main():
    input_file = '../dataset/SimpleQuestion/annotated_wd_data_test.txt'
    output_file = 'experiment_results/rl_llm.json'
    max_samples = 3000

    os.makedirs('experiment_results', exist_ok=True)

    print("Loading data...")
    data = load_data(input_file, max_samples=max_samples)
    print(f"Loaded {len(data)} samples")

    output_data = []

    def process_row(index, row):
        time.sleep(0.3)
        result = process_row_llm(row, output_file)
        return result

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(process_row, idx, row): idx for idx, row in enumerate(data)}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            try:
                result = future.result()
                if result:
                    output_data.append(result)
            except Exception as exc:
                print(f'Generated an exception: {exc}')

    print("Processing completed.")

    if output_data:
        metrics = evaluate_metrics(output_data)
        print(f"\nLLM Relation Linking Results:")
        print(f"  top1: {metrics['top1']:.2f}%")
        print(f"  top3: {metrics['top3']:.2f}%")
        print(f"  top6: {metrics['top6']:.2f}%")


if __name__ == '__main__':
    main()
