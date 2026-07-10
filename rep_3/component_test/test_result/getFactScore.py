import json

data = json.load(open(r"C:\Users\Administrator\Desktop\astroQuery\wikiQA\component_test\test_result\fact_results_ds3.json", "r", encoding="utf-8"))
# 初始化计数器
consistent_count = 0
total_count = len(data)

# 遍历数据
for item in data:
    if item["fact_label"] == item["isTrue"]:
        consistent_count += 1
    else:
        # 打印Wrong的条目
        print("Wrong item:", json.dumps(item, indent=4))

# 计算比例
consistency_ratio = (consistent_count / total_count) * 100

# 输出结果
print(f"Right Count: {consistent_count}")
print(f"Total Count: {total_count}")
print(f"Acc: {consistency_ratio:.2f}%")