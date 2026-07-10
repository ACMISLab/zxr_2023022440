import json
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from treeQA.wikidataUtills import getAllRelationOfQID, load_property_data
from treeQA_Config import proxies

props_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "treeQA", "wikidata_props.json")
property_data = load_property_data(props_path)

_wikidata_lock = threading.Lock()

def getAllRelationOfQID_locked(QID, property_data):
    return getAllRelationOfQID(QID, property_data)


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


def save_cache(cache, cache_file):
    with open(cache_file, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False)


def main():
    input_file = '../dataset/SimpleQuestion/annotated_wd_data_test.txt'
    cache_file = 'relation_cache.json'
    max_samples = 3000
    save_every = 100

    data = load_data(input_file, max_samples=max_samples)
    unique_qids = list(set(d['GoldenEntity'] for d in data))
    print(f"Samples: {len(data)}, Unique QIDs: {len(unique_qids)}")

    cache = {}
    if os.path.exists(cache_file):
        with open(cache_file, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        print(f"Loaded existing cache: {len(cache)} entries")

    missing = [qid for qid in unique_qids if qid not in cache]
    print(f"Missing QIDs to fetch: {len(missing)}")

    if not missing:
        print("Cache is complete!")
        return

    for i, qid in enumerate(tqdm(missing, desc="Building cache")):
        try:
            result = getAllRelationOfQID_locked(qid, property_data)
            cache[qid] = result
        except Exception as e:
            print(f"Error fetching {qid}: {e}")
            cache[qid] = {"pointing_relations": {}, "pointed_relations": {}}
        if (i + 1) % save_every == 0:
            save_cache(cache, cache_file)
            print(f"  Checkpoint saved: {len(cache)} entries")

    save_cache(cache, cache_file)
    print(f"Cache saved: {len(cache)} entries")


if __name__ == '__main__':
    main()
