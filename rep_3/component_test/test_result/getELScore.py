import json

def evaluate_metrics(data, combine=False):
    # 初始化多层级指标结构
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

        # 截取各层级的预测结果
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

        # 独立评估每个层级
        for level in ['top1', 'top3', 'top5']:
            if golden_entity in el_top[level]:
                metrics['EL'][level] += 1
            if golden_entity in llm_top[level]:
                metrics['LLM'][level] += 1

            # 组合策略：合并两个方法对应层级的预测结果
            if combine:
                combined = list(set(el_top[level] + llm_top[level]))
                if golden_entity in combined:
                    combined_counts[level] += 1

    # 计算百分比
    for method in metrics:
        for level in metrics[method]:
            metrics[method][level] = (metrics[method][level] / total_cases) * 100

    # 组合结果处理
    combined_recall = {}
    if combine:
        for level in combined_counts:
            combined_recall[level] = (combined_counts[level] / total_cases) * 100

    return metrics, combined_recall if combine else None

# 使用示例
json_file_path = r"C:\Users\Administrator\Desktop\astroQuery\wikiQA\component_test\test_result\el.json"
with open(json_file_path, "r", encoding="utf-8") as f:
    json_data = json.load(f)

results, combined = evaluate_metrics(json_data, combine=True)

# 格式化输出
print("层级化召回率评估:")
for method in results:
    print(f"\n{method}:")
    for level, score in results[method].items():
        print(f"  {level}: {score:.2f}%")

if combined:
    print("\n组合策略表现:")
    for level, score in combined.items():
        print(f"  {level}: {score:.2f}%")