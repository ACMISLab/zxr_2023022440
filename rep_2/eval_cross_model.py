#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-model triple quality evaluation script.

Functionality:
    1. Load triples from 5 sources: KGGEN, OneKE-standard, OneKE-quick, OpenIE, astroWeaver
    2. Sample exactly 200 triples per model, prioritized from common source_ids
    3. Evaluate each triple using an LLM judge across 4 dimensions
    4. Output detailed results and summary statistics

Evaluation dimensions (from astroWeaver/eval/3_bench_score.py):
    - accuracy     : Accuracy (0-2)
    - granularity  : Granularity (0-2)
    - independence : Contextual independence (0-2)
    - relevancy    : Domain relevancy (0-2)
    - total_score  : Sum of four dimensions (0-8)
"""

import json
import logging
import os
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openai import OpenAI
from tqdm import tqdm

# =============================================================================
# 0. Configuration
# =============================================================================

# Input file paths
KG_SOURCE_FILE = Path("astroWeaver_extractor/KG_source.json")
SOURCE_FILES = {
    "KGGEN": "KGGEN/kggen_output_triplets_old.jsonl",
    "OneKE-standard": "oneKE/oneke_triples_old.jsonl",
    "OneKE-quick": "oneKE/oneke_quick_triples.jsonl",
    "OpenIE": "openIE/openie_triples.json",
    "astroWeaver": "astroWeaver_extractor/extracted_triples.jsonl",
}

# Output paths
OUTPUT_DIR = Path("eval_results")
OUTPUT_REPORT = OUTPUT_DIR / "cross_model_eval.json"
OUTPUT_SUMMARY = OUTPUT_DIR / "cross_model_summary.json"

# Sampling & concurrency
TARGET_PER_MODEL = 100      # each model contributes exactly this many triples
MAX_WORKERS = 16
RANDOM_SEED = 42

# LLM judge configuration (Ali / deepseek-v3.2)
EVAL_API_KEY = "REDACTED_API_KEY"
EVAL_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EVAL_MODEL = "deepseek-v3.2"
EVAL_PROVIDER = "ali"

# =============================================================================
# 1. Logging
# =============================================================================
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

log_file_path = OUTPUT_DIR / "eval_cross_model.log"
log_file_path.parent.mkdir(parents=True, exist_ok=True)
file_handler = logging.FileHandler(log_file_path, encoding="utf-8", mode="w")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
logger.addHandler(file_handler)

logger.info("Logger initialized")

# =============================================================================
# 2. Data loading
# =============================================================================

def load_source_texts(path: Path) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("KG_source.json must be a JSON array")
    return {str(item["source_id"]): item.get("text", "") for item in data if "source_id" in item}


def load_triples(path: str) -> List[Dict[str, Any]]:
    triples = []
    p = Path(path)
    if not p.exists():
        logger.warning(f"File not found: {path}")
        return triples
    if path.endswith(".jsonl"):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    triples.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    else:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                triples.extend(data)
            else:
                logger.warning(f"JSON file is not an array: {path}")
    return triples


def group_triples_by_source_id(triples: List[Dict]) -> Dict[str, List[Dict]]:
    groups = defaultdict(list)
    for t in triples:
        sid = str(t.get("source_id", ""))
        if sid:
            groups[sid].append(t)
    return dict(groups)


# =============================================================================
# 3. Balanced sampling: 200 per model, prioritized from common source_ids
# =============================================================================

def sample_triples_balanced(
    all_groups: Dict[str, Dict[str, List[Dict]]],
    sources: Dict[str, str],
    target: int = 200,
    seed: int = 42
) -> Tuple[Dict[str, List[Dict]], List[str]]:
    """
    Sample exactly `target` triples per model.
    Prioritize source_ids that are common across ALL models so triples come
    from the same text blocks as much as possible.

    Returns:
        selected: {model_name: [triple, ...]}
        used_sids: list of source_ids that were actually used
    """
    random.seed(seed)

    # Find source_ids present in ALL models
    common_sids = set.intersection(*(set(g.keys()) for g in all_groups.values()))
    restrict_path = Path("eval_results/target_sids.json")
    if restrict_path.exists():
        with open(restrict_path, "r", encoding="utf-8") as f:
            restrict = set(json.load(f))
        common_sids = common_sids & restrict
    common_sids = sorted(common_sids)
    random.shuffle(common_sids)

    logger.info(f"Common source_ids across all {len(sources)} sources: {len(common_sids)}")

    # Pre-shuffle triples within each (model, source_id) so sampling is random
    shuffled: Dict[str, Dict[str, List[Dict]]] = {}
    for model in sources:
        shuffled[model] = {}
        for sid, tris in all_groups[model].items():
            t = tris.copy()
            random.shuffle(t)
            shuffled[model][sid] = t

    selected: Dict[str, List[Dict]] = {m: [] for m in sources}
    used_sids: List[str] = []

    # Pass 1: iterate common source_ids and fill from each model
    for sid in common_sids:
        if all(len(selected[m]) >= target for m in sources):
            break

        added_this_sid = False
        for model in sources:
            tris = shuffled[model].get(sid, [])
            cur = len(selected[model])
            if cur >= target:
                continue
            need = target - cur
            to_add = tris[:need]
            selected[model].extend(to_add)
            if to_add:
                added_this_sid = True

        if added_this_sid:
            used_sids.append(sid)

    # Pass 2: fallback for any model still under target (should be rare)
    for model in sources:
        for sid in common_sids:
            if len(selected[model]) >= target:
                break
            tris = shuffled[model].get(sid, [])
            cur = len(selected[model])
            need = target - cur
            selected[model].extend(tris[:need])

    return selected, used_sids


# =============================================================================
# 4. Evaluation Prompt (loaded from eval_prompt.json)
# =============================================================================

_PROMPT_CACHE = None

def _load_prompt():
    global _PROMPT_CACHE
    if _PROMPT_CACHE is not None:
        return _PROMPT_CACHE
    with open("eval_prompt.json", "r", encoding="utf-8") as f:
        _PROMPT_CACHE = json.load(f)
    return _PROMPT_CACHE


def build_eval_messages(source_text: str, triple: Dict[str, Any]) -> List[Dict[str, str]]:
    prompt_data = _load_prompt()

    triple_fmt = {
        "subject": triple.get("subject"),
        "predicate": triple.get("predicate"),
        "object": triple.get("object"),
    }

    system = prompt_data["role"] + "\n\n" + prompt_data["dims"]

    src_label = prompt_data["source_text_label"]
    tri_label = prompt_data["triple_label"]
    user_prompt = (
        prompt_data["task_prefix"]
        + f"{src_label}: {source_text}\n"
        + f"{tri_label}: {json.dumps(triple_fmt, ensure_ascii=False)}\n\n"
        + prompt_data["output_format"]
    )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user_prompt},
    ]


# =============================================================================
# 5. LLM client & evaluation logic
# =============================================================================

class EvalLLMClient:
    def __init__(self, api_key: str, base_url: str, model: str, provider: str = "ali"):
        self.model = model
        self.provider = provider
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        logger.info(f"[EvalLLM] Initialized: model={model}, provider={provider}")

    def evaluate(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> Dict[str, Any]:
        kwargs = {"model": self.model, "messages": messages, "stream": False, "temperature": temperature}
        if self.provider in ("ali", "openai", "deepseek"):
            kwargs["extra_body"] = {"enable_thinking": False}
        try:
            response = self.client.chat.completions.create(**kwargs)
            message = response.choices[0].message
            if message.content is None:
                return {"error": "LLM returned None content"}
            return parse_eval_response(message.content.strip())
        except Exception as e:
            return {"error": str(e)}


def parse_eval_response(content: str) -> Dict[str, Any]:
    try:
        data = json.loads(content)
        if isinstance(data, dict) and "scores" in data:
            return data
    except json.JSONDecodeError:
        pass

    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", content, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(1).strip())
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    start = content.find("{")
    end = content.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            data = json.loads(content[start:end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    return {"error": "json_parse_failed", "raw": content[:200]}


def evaluate_single_triple(
    client: EvalLLMClient,
    source_text: str,
    triple: Dict[str, Any],
    model_name: str,
    source_id: str,
) -> Dict[str, Any]:
    messages = build_eval_messages(source_text, triple)
    eval_result = client.evaluate(messages)
    return {
        "source_id": source_id,
        "model": model_name,
        "triple": {
            "subject": triple.get("subject"),
            "predicate": triple.get("predicate"),
            "object": triple.get("object"),
        },
        "source_text": source_text,
        "evaluation": eval_result,
        "status": "error" if "error" in eval_result else "success",
    }


# =============================================================================
# 6. Main flow
# =============================================================================

def run_cross_model_evaluation():
    logger.info("=" * 60)
    logger.info("Cross-model triple quality evaluation started")
    logger.info("=" * 60)

    # 6.1 Load source texts
    logger.info(f"Loading source texts: {KG_SOURCE_FILE}")
    source_texts = load_source_texts(KG_SOURCE_FILE)
    logger.info(f"Loaded {len(source_texts)} source texts")

    # 6.2 Load triples from all sources
    all_groups: Dict[str, Dict[str, List[Dict]]] = {}
    for model_name, path in SOURCE_FILES.items():
        triples = load_triples(path)
        groups = group_triples_by_source_id(triples)
        all_groups[model_name] = groups
        logger.info(f"[{model_name}] Loaded {len(triples)} triples covering {len(groups)} source_ids")

    # 6.3 Balanced sampling: 200 per model from common source_ids
    logger.info(f"Sampling {TARGET_PER_MODEL} triples per model from common source_ids...")
    selected, used_sids = sample_triples_balanced(all_groups, SOURCE_FILES, TARGET_PER_MODEL, RANDOM_SEED)
    logger.info(f"Used {len(used_sids)} common source_ids: {sorted(used_sids, key=int)}")
    for model in SOURCE_FILES:
        logger.info(f"[{model}] Selected {len(selected[model])} triples")

    # 6.4 Prepare evaluation tasks
    tasks: List[Tuple[str, str, Dict]] = []
    for model_name in SOURCE_FILES:
        for triple in selected[model_name]:
            sid = str(triple.get("source_id", ""))
            tasks.append((model_name, sid, triple))
    logger.info(f"Total triples to evaluate: {len(tasks)}")

    # 6.5 Initialize LLM client
    client = EvalLLMClient(
        api_key=EVAL_API_KEY,
        base_url=EVAL_BASE_URL,
        model=EVAL_MODEL,
        provider=EVAL_PROVIDER,
    )

    # 6.6 Concurrent evaluation
    results = []
    logger.info(f"Starting concurrent evaluation (workers={MAX_WORKERS})...")

    def _eval_task(args):
        model_name, sid, triple = args
        stext = source_texts.get(sid, "")
        return evaluate_single_triple(client, stext, triple, model_name, sid)

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_eval_task, t): t for t in tasks}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating"):
            results.append(future.result())

    # 6.7 Save detailed results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_REPORT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Detailed results saved: {OUTPUT_REPORT}")

    # 6.8 Compute summary
    summary = compute_summary(results)
    with open(OUTPUT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"Summary saved: {OUTPUT_SUMMARY}")

    print_summary(summary)
    return results, summary


def compute_summary(results: List[Dict]) -> Dict[str, Any]:
    valid = [r for r in results if r["status"] == "success"]
    errors = [r for r in results if r["status"] == "error"]

    summary = {
        "total_evaluated": len(results),
        "success_count": len(valid),
        "error_count": len(errors),
        "by_model": {},
        "by_source_id": {},
    }

    for model in SOURCE_FILES:
        model_results = [r for r in valid if r["model"] == model]
        if not model_results:
            summary["by_model"][model] = {"count": 0}
            continue
        scores = {"accuracy": [], "granularity": [], "independence": [], "relevancy": [], "total_score": []}
        for r in model_results:
            s = r["evaluation"].get("scores", {})
            for k in scores:
                if k == "total_score":
                    scores[k].append(r["evaluation"].get("total_score", 0))
                else:
                    scores[k].append(s.get(k, 0))
        summary["by_model"][model] = {
            "count": len(model_results),
            **{k: round(sum(v) / len(v), 3) if v else 0 for k, v in scores.items()},
        }

    for sid in set(r["source_id"] for r in valid):
        sid_results = [r for r in valid if r["source_id"] == sid]
        totals = [r["evaluation"].get("total_score", 0) for r in sid_results]
        summary["by_source_id"][sid] = {
            "triple_count": len(sid_results),
            "avg_total_score": round(sum(totals) / len(totals), 3) if totals else 0,
        }

    return summary


def print_summary(summary: Dict):
    print("\n" + "=" * 60)
    print("Cross-Model Triple Quality Evaluation Summary")
    print("=" * 60)
    print(f"Total: {summary['total_evaluated']} | Success: {summary['success_count']} | Error: {summary['error_count']}")
    print("-" * 60)
    print(f"{'Model':<18} {'Count':>6} {'Accuracy':>9} {'Granularity':>11} {'Independence':>12} {'Relevancy':>10} {'Total':>7}")
    print("-" * 60)
    for model, stats in summary["by_model"].items():
        if stats["count"] == 0:
            print(f"{model:<18} {'0':>6} {'N/A':>9} {'N/A':>11} {'N/A':>12} {'N/A':>10} {'N/A':>7}")
            continue
        print(
            f"{model:<18} {stats['count']:>6} "
            f"{stats.get('accuracy', 0):>9.2f} "
            f"{stats.get('granularity', 0):>11.2f} "
            f"{stats.get('independence', 0):>12.2f} "
            f"{stats.get('relevancy', 0):>10.2f} "
            f"{stats.get('total_score', 0):>7.2f}"
        )
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_cross_model_evaluation()
