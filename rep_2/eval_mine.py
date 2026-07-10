#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MINE-1 evaluation for 5 sources.
Implementation follows astroWeaver/eval/mine1/getMine1.py exactly.
"""

import json
import logging
import os
import sys
import time
import concurrent.futures
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx
import numpy as np
import requests
import torch
from openai import OpenAI
from sentence_transformers import util
from tqdm import tqdm

# =============================================================================
# 0. Configuration
# =============================================================================

FACTS_FILE = Path("astroWeaver/eval/mine1/600_manual_facts.json")
OUTPUT_DIR = Path("eval_results")

SOURCE_FILES = {
    "astroWeaver": "astroWeaver_extractor/extracted_triples.jsonl",
    "KGGEN": "KGGEN/kggen_triples.jsonl",
    "OneKE-standard": "oneKE/oneke_standard_triples.jsonl",
    "OneKE-quick": "oneKE/oneke_quick_triples.jsonl",
    "OpenIE": "openIE/openie_triples.json",
    
}

API_KEY = "REDACTED_API_KEY"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "deepseek-v3.2"

NV_EMBED_URL = "http://210.40.16.205:34920/embeddings"

TOP_K_NODES = 5
HOP_RADIUS = 2
MAX_WORKERS = 8

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)
if logger.handlers:
    logger.handlers.clear()

console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
logger.addHandler(console_handler)

log_file_path = OUTPUT_DIR / "eval_mine.log"
log_file_path.parent.mkdir(parents=True, exist_ok=True)
file_handler = logging.FileHandler(log_file_path, encoding="utf-8", mode="w")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
logger.addHandler(file_handler)

logger.info("Logger initialized")

def getNVEmbeddings(textList, max_retries=3, retry_delay=3):
    data = {
        "text_list": textList,
        "instruction": "retrieve passages that answer the question",
        "max_length": 32768
    }
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(NV_EMBED_URL, json=data, timeout=30)
            if response.status_code == 200:
                return response.json()["embeddings"]
            else:
                if attempt < max_retries:
                    time.sleep(retry_delay)
        except requests.exceptions.RequestException:
            if attempt < max_retries:
                time.sleep(retry_delay)
    return None


class MINE1Evaluator:
    def __init__(self):
        self.client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    def load_data(self, triples_path: str):
        self.graphs_data = {}
        with open(triples_path, "r", encoding="utf-8") as f:
            if triples_path.endswith(".jsonl"):
                for line in f:
                    if line.strip():
                        t = json.loads(line)
                        sid = str(t.get("source_id", ""))
                        if sid:
                            if sid not in self.graphs_data:
                                self.graphs_data[sid] = []
                            self.graphs_data[sid].append(t)
            else:
                data = json.load(f)
                for t in data:
                    sid = str(t.get("source_id", ""))
                    if sid:
                        if sid not in self.graphs_data:
                            self.graphs_data[sid] = []
                        self.graphs_data[sid].append(t)

        self.facts_data = {}
        total_facts = 0
        with open(FACTS_FILE, "r", encoding="utf-8") as f:
            raw_facts = json.load(f)
        for item in raw_facts:
            sid = str(item.get("ID", ""))
            fact_text = item.get("Fact", "").strip()
            if sid and fact_text:
                if sid not in self.facts_data:
                    self.facts_data[sid] = []
                self.facts_data[sid].append(fact_text)
                total_facts += 1
        return total_facts

    def build_graph(self, triples):
        G = nx.Graph()
        for t in triples:
            G.add_edge(t["subject"], t["object"], relation=t.get("predicate", ""))
        return G

    def get_context(self, G, fact_emb_tensor, node_embs_tensor, nodes):
        if len(nodes) < 15:
            return "\n".join([f"({u}, {d.get('relation', '')}, {v})" for u, v, d in G.edges(data=True)])

        scores = util.cos_sim(fact_emb_tensor, node_embs_tensor)[0]
        k = min(TOP_K_NODES, len(nodes))
        top_indices = np.argpartition(-scores.cpu().numpy(), range(k))[:k]

        subgraph_nodes = set()
        for idx in top_indices:
            try:
                ego = nx.ego_graph(G, nodes[idx], radius=HOP_RADIUS)
                subgraph_nodes.update(ego.nodes())
            except Exception:
                pass

        subgraph = G.subgraph(subgraph_nodes)
        return "\n".join([f"({u}, {d.get('relation', '')}, {v})" for u, v, d in subgraph.edges(data=True)])

    def judge(self, fact, context):
        if not context:
            return 0
        prompt = (
            "ROLE: You are an evaluator checking if a fact is contained in a Knowledge Graph.\n"
            "TASK: Determine whether the Context contains the information stated in the Fact.\n"
            "Context (KG Triples):\n"
            f"{context}\n\n"
            "Fact to verify:\n"
            f"{fact}\n\n"
            'Respond with "1" if the fact is supported by the context, and "0" if not. Only output the number.'
        )
        try:
            res = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )
            return 1 if "1" in res.choices[0].message.content else 0
        except Exception:
            return 0

    def process_single_id(self, sid, facts):
        triples = self.graphs_data.get(sid, [])
        if not triples:
            return [{"id": sid, "fact": f, "score": 0, "context": "NO_GRAPH"} for f in facts]

        G = self.build_graph(triples)
        nodes = list(G.nodes())

        all_texts = facts + nodes
        all_embs = getNVEmbeddings(all_texts)

        if not all_embs:
            return [{"id": sid, "fact": f, "score": 0, "context": "EMBED_API_FAIL"} for f in facts]

        all_embs_tensor = torch.tensor(all_embs)
        fact_embs_tensor = all_embs_tensor[:len(facts)]
        node_embs_tensor = all_embs_tensor[len(facts):]

        results = []
        for i, fact in enumerate(facts):
            context = self.get_context(G, fact_embs_tensor[i], node_embs_tensor, nodes)
            score = self.judge(fact, context)
            results.append({
                "id": sid,
                "fact": fact,
                "score": score,
                "context": context
            })

        return results

    def run(self, triples_path: str, output_path: str):
        total_facts = self.load_data(triples_path)
        logger.info(f"Loaded {total_facts} facts, {len(self.facts_data)} source IDs")

        all_results = []
        total_correct = 0
        total_count = 0

        tasks = [(sid, facts) for sid, facts in self.facts_data.items()]

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            future_to_sid = {
                executor.submit(self.process_single_id, sid, facts): sid
                for sid, facts in tasks
            }

            pbar = tqdm(concurrent.futures.as_completed(future_to_sid), total=len(tasks), desc="MINE-1")
            for future in pbar:
                try:
                    res_list = future.result()
                    all_results.extend(res_list)
                    for r in res_list:
                        total_correct += r["score"]
                        total_count += 1
                    if total_count > 0:
                        pbar.set_postfix({"Acc": f"{total_correct / total_count:.2%}"})
                except Exception as e:
                    logger.error(f"Thread error: {e}")

        accuracy = total_correct / total_count if total_count > 0 else 0
        logger.info(f"Done. Facts: {total_count}, Correct: {total_correct}, Recall: {accuracy:.2%}")

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({
                "metrics": {
                    "total_facts": total_count,
                    "correct_facts": total_correct,
                    "accuracy": accuracy
                },
                "details": all_results
            }, f, ensure_ascii=False, indent=2)
        logger.info(f"Report saved: {output_path}")


def main():
    for model_name, path in SOURCE_FILES.items():
        logger.info("=" * 60)
        logger.info(f"Evaluating: {model_name}")
        print("=" * 60)
        output = OUTPUT_DIR / f"mine1_{model_name.replace('-', '_')}_result.json"
        evaluator = MINE1Evaluator()
        evaluator.run(path, str(output))
        logger.info("")


if __name__ == "__main__":
    main()
