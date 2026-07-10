
import json
import requests
import networkx as nx
import numpy as np
import torch
from sentence_transformers import util
import time

# ================= 配置区域 (请修改这里) =================

# 1. 你的 Embedding API 配置 (保持和你原来的一样)
NV_EMBED_URL = "http://210.40.16.205:31909/embeddings"

import json

# 1. 配置文件路径 (请替换为你实际生成的四个结果文件路径)
RESULT_FILES = {
    "astroWeaver": r"C:\Users\Administrator\Desktop\astroWeaver\eval\mine1\mine1_final_astroWeaver_result.json",
    "oneKE": r"C:\Users\Administrator\Desktop\astroWeaver\eval\mine1\mine1_final_OneKE_result.json",
    "OPENIE": r"C:\Users\Administrator\Desktop\astroWeaver\eval\mine1\mine1_final_openie_result.json",
    "KGGEN": r"C:\Users\Administrator\Desktop\astroWeaver\eval\mine1\mine1_final_kggen_result.json"
}

# 3. 三元组源文件路径 (为了重新检索 context，必须读取原始三元组)
# 请确保这些文件是 .jsonl 格式，且包含 source_id
TRIPLE_FILES = {
    "astroWeaver": r"C:\Users\Administrator\Desktop\astroWeaver\rag-600_result\intermediate_results\02_information_extraction\astroWeaver_triples.jsonl",
    "oneKE": r"C:\Users\Administrator\Desktop\astroWeaver\eval\oneke_triples.jsonl",
    "OPENIE": r"C:\Users\Administrator\Desktop\astroWeaver\eval\openIE\openie_triples.jsonl",
    "KGGEN": r"C:\Users\Administrator\Desktop\astroWeaver\eval\kggen_output_triplets.jsonl"
}

# 4. 检索参数
TOP_K_NODES = 3
HOP_RADIUS = 2


# =======================================================

def getNVEmbeddings(textList, max_retries=3):
    """复用你的 Embedding 函数"""
    if not textList: return []
    url = NV_EMBED_URL
    data = {
        "text_list": textList,
        "instruction": "retrieve passages that answer the question",
        "max_length": 32768
    }
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(url, json=data)
            if response.status_code == 200:
                return response.json()['embeddings']
            time.sleep(1)
        except:
            time.sleep(1)
    return None


def build_graph(triples):
    G = nx.Graph()
    for t in triples:
        G.add_edge(t['subject'], t['object'], relation=t['predicate'])
    return G


def get_context_reproduction(triples, fact):
    """重新执行检索逻辑"""
    if not triples:
        return "No Triples Found"

    G = build_graph(triples)
    nodes = list(G.nodes())

    # 获取 Embedding
    all_texts = [fact] + nodes
    embeddings = getNVEmbeddings(all_texts)

    if not embeddings:
        return "Embedding API Error"

    all_embs_tensor = torch.tensor(embeddings)
    fact_emb = all_embs_tensor[0]
    node_embs = all_embs_tensor[1:]

    # 计算相似度
    if len(nodes) < 15:
        return "\n".join([f"({u}, {d.get('relation')}, {v})" for u, v, d in G.edges(data=True)])

    scores = util.cos_sim(fact_emb, node_embs)[0]
    k = min(TOP_K_NODES, len(nodes))
    top_indices = np.argpartition(-scores.cpu().numpy(), range(k))[:k]

    subgraph_nodes = set()
    for idx in top_indices:
        try:
            ego = nx.ego_graph(G, nodes[idx], radius=HOP_RADIUS)
            subgraph_nodes.update(ego.nodes())
        except:
            pass

    subgraph = G.subgraph(subgraph_nodes)
    return "\n".join([f"({u}, {d.get('relation')}, {v})" for u, v, d in subgraph.edges(data=True)])


def load_data_map(filepath):
    """读取结果文件，生成 (id, fact) -> item 的映射"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # 兼容两种格式：直接是 list 或在 details 字段里
            items = data.get('details', data) if isinstance(data, dict) else data
            return {(str(item['id']), item['fact']): item for item in items}
    except Exception as e:
        print(f"❌ 读取结果文件失败: {filepath}, {e}")
        return {}


def load_triples_for_id(filepath, target_id):
    """只读取特定 ID 的三元组 (避免读取整个大文件到内存)"""
    triples = []
    target_id = str(target_id)
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                t = json.loads(line)
                if str(t.get('source_id', '')) == target_id:
                    triples.append(t)
    except Exception as e:
        print(f"⚠️ 读取三元组文件出错: {filepath}")
    return triples


def main():
    print("1. 正在加载评分结果...")
    results = {name: load_data_map(path) for name, path in RESULT_FILES.items()}

    # 以 astroWeaver 为基准寻找候选
    candidates = []
    aw_data = results["astroWeaver"]

    print("2. 正在筛选 'astroWeaver完胜' 的案例...")
    for key, aw_item in aw_data.items():
        sid, fact = key

        # 检查其他三个方法是否存在该 key
        if not all(key in results[name] for name in ["oneKE", "OPENIE", "KGGEN"]):
            continue

        # 筛选条件：astroWeaver=1, 其他=0
        if (aw_item['score'] == 1 and
                results["oneKE"][key]['score'] == 0 and
                results["OPENIE"][key]['score'] == 0 and
                results["KGGEN"][key]['score'] == 0):
            candidates.append((sid, fact))

    print(f"🎉 筛选出 {len(candidates)} 个候选案例！准备开始重构 Context...")

    # 为了节省时间，我们只处理前 5 个最好的例子
    # (或者你可以随机选，这里默认取前5个)
    target_candidates = candidates[:5]

    final_report = []

    for i, (sid, fact) in enumerate(target_candidates):
        print(f"\n🔄 处理案例 {i + 1}/{len(target_candidates)} (ID: {sid})...")
        print(f"   Fact: {fact}...")

        case_data = {
            "id": sid,
            "fact": fact,
            "methods": {}
        }

        # 对每个方法，读取三元组 -> 重新检索 Context
        for method_name in RESULT_FILES.keys():
            print(f"   -> 正在检索 {method_name} 的三元组...")
            triples = load_triples_for_id(TRIPLE_FILES[method_name], sid)

            print(f"   -> 正在计算 Context (Embedding)...")
            context = get_context_reproduction(triples, fact)

            case_data["methods"][method_name] = {
                "score": results[method_name][(sid, fact)]['score'],
                "context": context
            }

        final_report.append(case_data)

    # ================= 输出打印 =================
    print("\n" + "=" * 80)
    print("🏆 筛选结果展示 (可直接用于论文/报告)")
    print("=" * 80)

    for case in final_report:
        print(f"\n📌 Fact: {case['fact']}")
        print("-" * 40)

        # 优先打印 astroWeaver
        aw = case['methods']['astroWeaver']
        print(f"✅ astroWeaver (Score: {aw['score']})")
        print(f"Context:\n{aw['context']}\n")

        # 打印其他
        for name in ["oneKE", "OPENIE", "KGGEN"]:
            res = case['methods'][name]
            print(f"❌ {name} (Score: {res['score']})")
            # 为了版面整洁，如果 context 太长可以截断
            ctx_preview = res['context']
            if not ctx_preview: ctx_preview = "(No Context Retrieved)"
            print(f"Context:\n{ctx_preview}\n")

        print("=" * 80)


if __name__ == "__main__":
    main()