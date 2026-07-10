import json
import os
import time
import requests
import networkx as nx
import numpy as np
import torch
from sentence_transformers import util
from openai import OpenAI
from tqdm import tqdm
import concurrent.futures

# ================= 配置区域 =================
# 1. 文件路径
TRIPLES_FILE = r"C:\Users\Administrator\Desktop\astroWeaver\eval\openIE\openie_triples.jsonl"
FACTS_FILE = "600_manual_facts.json"
OUTPUT_REPORT = "mine1_final_openie_result.json"

# 2. 模型配置 (LLM 裁判)
API_KEY = "REDACTED_API_KEY"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "deepseek-v3.2"  # 注意：通常是 deepseek-v3，如果报错请改回 v3.2

# 3. NV-Embed API 配置
NV_EMBED_URL = "http://210.40.16.205:32765/embeddings"

# 4. MINE-1 参数 & 线程配置
TOP_K_NODES = 5
HOP_RADIUS = 2
MAX_WORKERS = 5


# ===========================================

def getNVEmbeddings(textList, max_retries=3, retry_delay=3):
    """用户提供的 NV-Embed API 请求函数"""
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
            else:
                if attempt < max_retries:
                    time.sleep(retry_delay)
                else:
                    print(f"❌ Embedding API 失败: {response.status_code}")
                    return None
        except requests.exceptions.RequestException as e:
            if attempt < max_retries:
                time.sleep(retry_delay)
            else:
                print(f"❌ 网络请求错误: {e}")
                return None


class MINE1Evaluator:
    def __init__(self):
        self.client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    def load_data(self):
        print("正在加载数据...")
        self.graphs_data = {}
        try:
            with open(TRIPLES_FILE, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        t = json.loads(line)
                        sid = str(t.get('source_id', ''))
                        if sid not in self.graphs_data:
                            self.graphs_data[sid] = []
                        self.graphs_data[sid].append(t)
        except FileNotFoundError:
            print(f"❌ 找不到三元组文件 {TRIPLES_FILE}")
            return False

        self.facts_data = {}
        total_facts = 0
        try:
            with open(FACTS_FILE, 'r', encoding='utf-8') as f:
                raw_facts = json.load(f)
            for item in raw_facts:
                sid = str(item.get('ID', ''))
                fact_text = item.get('Fact', '').strip()
                if sid and fact_text:
                    if sid not in self.facts_data:
                        self.facts_data[sid] = []
                    self.facts_data[sid].append(fact_text)
                    total_facts += 1
            print(f"✅ 数据加载完成！待评测 ID: {len(self.facts_data)}，总事实: {total_facts}")
            return True
        except Exception as e:
            print(f"❌ 加载事实文件失败: {e}")
            return False

    def build_graph(self, triples):
        G = nx.Graph()
        for t in triples:
            G.add_edge(t['subject'], t['object'], relation=t['predicate'])
        return G

    def get_context(self, G, fact_emb_tensor, node_embs_tensor, nodes):
        """检索子图上下文"""
        if len(nodes) < 15:
            return "\n".join([f"({u}, {d.get('relation')}, {v})" for u, v, d in G.edges(data=True)])

        # 计算余弦相似度
        scores = util.cos_sim(fact_emb_tensor, node_embs_tensor)[0]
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

    def judge(self, fact, context):
        if not context: return 0
        prompt = f"""ROLE: You are an evaluator checking if a fact is contained in a Knowledge Graph.
TASK: Determine whether the Context contains the information stated in the Fact.
Context (KG Triples):
{context}

Fact to verify:
{fact}

Respond with "1" if the fact is supported by the context, and "0" if not. Only output the number."""
        try:
            res = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )
            return 1 if "1" in res.choices[0].message.content else 0
        except:
            return 0

    def process_single_id(self, sid, facts):
        """线程工作函数：处理单个 ID 的所有事实"""
        triples = self.graphs_data.get(sid, [])
        if not triples:
            return [{"id": sid, "fact": f, "score": 0, "context": "NO_GRAPH"} for f in facts]

        G = self.build_graph(triples)
        nodes = list(G.nodes())

        # 1. 批量获取 Embedding (事实 + 节点)
        all_texts = facts + nodes
        all_embs = getNVEmbeddings(all_texts)

        if not all_embs:  # API 失败降级处理
            return [{"id": sid, "fact": f, "score": 0, "context": "EMBED_API_FAIL"} for f in facts]

        # 转换为 Torch Tensor 以便计算相似度
        all_embs_tensor = torch.tensor(all_embs)
        fact_embs_tensor = all_embs_tensor[:len(facts)]
        node_embs_tensor = all_embs_tensor[len(facts):]

        results = []
        # 2. 逐个事实进行检索和裁判
        for i, fact in enumerate(facts):
            context = self.get_context(G, fact_embs_tensor[i], node_embs_tensor, nodes)
            score = self.judge(fact, context)
            results.append( results.append({
                "id": sid,
                "fact": fact,
                "score": score,
                "context": context  # <--- 关键！必须把检索到的三元组存下来
            }))

        return results

    def run(self):
        if not self.load_data(): return

        all_results = []
        total_correct = 0
        total_count = 0

        # 准备任务列表
        tasks = [(sid, facts) for sid, facts in self.facts_data.items()]

        print(f"🚀 开始多线程评测 (线程数: {MAX_WORKERS})...")

        # 使用 ThreadPoolExecutor 进行并发
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # 提交任务
            future_to_sid = {executor.submit(self.process_single_id, sid, facts): sid for sid, facts in tasks}

            # 收集结果并显示进度条 (使用 tqdm 对象以便更新后缀)
            pbar = tqdm(concurrent.futures.as_completed(future_to_sid), total=len(tasks), desc="Processing IDs")

            for future in pbar:
                try:
                    res_list = future.result()
                    all_results.extend(res_list)

                    # 实时统计
                    for r in res_list:
                        total_correct += r['score']
                        total_count += 1

                    # 实时更新进度条后缀显示准确率
                    if total_count > 0:
                        current_acc = total_correct / total_count
                        pbar.set_postfix({"Acc": f"{current_acc:.2%}", "Done": total_count})

                except Exception as e:
                    print(f"⚠️ 线程异常: {e}")

        final_accuracy = total_correct / total_count if total_count > 0 else 0

        print(f"\n🏆 MINE-1 评测完成！")
        print(f"📊 总测试事实数: {total_count}")
        print(f"✅ 召回正确数: {total_correct}")
        print(f"💯 最终准确率 (Recall): {final_accuracy:.2%}")

        with open(OUTPUT_REPORT, 'w', encoding='utf-8') as f:
            json.dump({
                "metrics": {"total_facts": total_count, "correct_facts": total_correct, "accuracy": final_accuracy},
                "details": all_results
            }, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    evaluator = MINE1Evaluator()
    evaluator.run()