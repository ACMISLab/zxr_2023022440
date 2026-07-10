import json

def calculate_hits(jsonl_file_path):
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_6 = 0
    total_queries = 0

    with open(jsonl_file_path, 'r', encoding='utf-8') as file:
        for line in file:
            try:
                data = json.loads(line)
                golden_relation = data.get('Relation')
                retrieved_relations = data.get('RetrieveRelations')

                if golden_relation is None or retrieved_relations is None:
                    continue  # Skip lines without the necessary data

                total_queries += 1

                if golden_relation == retrieved_relations[0]:
                    hits_at_1 += 1
                    hits_at_3 += 1
                    hits_at_6 += 1
                elif golden_relation in retrieved_relations[:3]:
                    hits_at_3 += 1
                    hits_at_6 += 1
                elif golden_relation in retrieved_relations[:6]:
                    hits_at_6 += 1
            except Exception as e:
                print(e)
                continue
    hit_rate_1 = hits_at_1 / total_queries if total_queries > 0 else 0
    hit_rate_3 = hits_at_3 / total_queries if total_queries > 0 else 0
    hit_rate_6 = hits_at_6 / total_queries if total_queries > 0 else 0

    return {
        "hit@1": hit_rate_1,
        "hit@3": hit_rate_3,
        "hit@6": hit_rate_6,
        "total_queries": total_queries
    }

# 假设您的jsonl文件路径为 'data.jsonl'
results = calculate_hits(r'C:\Users\Administrator\Desktop\astroQuery\wikiQA\component_test\test_result\el_new_llm_combine.jsonl')
print(f"Hit rates: {results}")