#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import logging
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI
from tqdm import tqdm

# =============================================================================
# Configuration
# =============================================================================

KG_SOURCE_FILE = Path("astroWeaver_extractor/KG_source.json")
RESULTS_DIR = Path(__file__).parent / "results"
OUTPUT_DIR = Path(__file__).parent / "eval_results"
PROMPT_FILE = Path("eval_prompt.json")

SAMPLE_PER_MODEL = 100
MAX_WORKERS = 16
RANDOM_SEED = 42

EVAL_API_KEY = "REDACTED_API_KEY"
EVAL_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EVAL_MODEL = "deepseek-v3.2"
EVAL_PROVIDER = "ali"

# =============================================================================
# Logging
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

log_file_path = OUTPUT_DIR / "eval_multi.log"
log_file_path.parent.mkdir(parents=True, exist_ok=True)
file_handler = logging.FileHandler(log_file_path, encoding="utf-8", mode="w")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
logger.addHandler(file_handler)

logger.info("Logger initialized")

# =============================================================================
# Data loading
# =============================================================================

def load_source_texts(path: Path) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(item["source_id"]): item.get("text", "") for item in data if "source_id" in item}


def load_triples(path: Path) -> List[Dict]:
    triples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                triples.append(json.loads(line))
    return triples


_PROMPT_CACHE = None

def _load_prompt():
    global _PROMPT_CACHE
    if _PROMPT_CACHE is not None:
        return _PROMPT_CACHE
    with open(PROMPT_FILE, "r", encoding="utf-8") as f:
        _PROMPT_CACHE = json.load(f)
    return _PROMPT_CACHE


def build_eval_messages(source_text: str, triple: Dict[str, Any]) -> List[Dict[str, str]]:
    prompt_data = _load_prompt()
    role_prompt = prompt_data["role"]
    dims = prompt_data["dims"]

    triple_fmt = {
        "subject": triple.get("subject"),
        "predicate": triple.get("predicate"),
        "object": triple.get("object"),
    }

    system = role_prompt + "\n\n" + dims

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
# LLM client
# =============================================================================

class EvalLLMClient:
    def __init__(self):
        self.client = OpenAI(api_key=EVAL_API_KEY, base_url=EVAL_BASE_URL)

    def evaluate(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        kwargs = {"model": EVAL_MODEL, "messages": messages, "stream": False, "temperature": 0.0}
        if EVAL_PROVIDER in ("ali", "openai", "deepseek"):
            kwargs["extra_body"] = {"enable_thinking": False}
        try:
            response = self.client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if content is None:
                return {"error": "LLM returned None content"}
            return parse_eval_response(content.strip())
        except Exception as e:
            return {"error": str(e)}


def parse_eval_response(content: str) -> Dict[str, Any]:
    try:
        data = json.loads(content)
        if isinstance(data, dict) and "scores" in data:
            return data
    except json.JSONDecodeError:
        pass

    import re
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


def evaluate_single(client: EvalLLMClient, source_text: str, triple: Dict, model_name: str, source_id: str) -> Dict:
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


def compute_summary(results: List[Dict]) -> Dict[str, Any]:
    valid = [r for r in results if r["status"] == "success"]
    errors = [r for r in results if r["status"] == "error"]

    summary = {
        "total_evaluated": len(results),
        "success_count": len(valid),
        "error_count": len(errors),
        "by_model": {},
    }

    for model in set(r["model"] for r in valid):
        model_results = [r for r in valid if r["model"] == model]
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

    return summary


def print_summary(summary: Dict):
    print("\n" + "=" * 60)
    print("Multi-Model Evaluation Summary")
    print("=" * 60)
    print(f"Total: {summary['total_evaluated']} | Success: {summary['success_count']} | Error: {summary['error_count']}")
    print("-" * 60)
    print(f"{'Model':<25} {'Count':>6} {'Accuracy':>9} {'Granularity':>11} {'Independence':>12} {'Relevancy':>10} {'Total':>7}")
    print("-" * 60)
    for model, stats in summary["by_model"].items():
        if stats["count"] == 0:
            print(f"{model:<25} {'0':>6} {'N/A':>9} {'N/A':>11} {'N/A':>12} {'N/A':>10} {'N/A':>7}")
            continue
        print(
            f"{model:<25} {stats['count']:>6} "
            f"{stats.get('accuracy', 0):>9.2f} "
            f"{stats.get('granularity', 0):>11.2f} "
            f"{stats.get('independence', 0):>12.2f} "
            f"{stats.get('relevancy', 0):>10.2f} "
            f"{stats.get('total_score', 0):>7.2f}"
        )
    print("=" * 60 + "\n")


# =============================================================================
# Main flow
# =============================================================================

def main():
    logger.info("=" * 60)
    logger.info("Multi-model comparison evaluation started")
    logger.info("=" * 60)

    source_texts = load_source_texts(KG_SOURCE_FILE)
    logger.info(f"Loaded {len(source_texts)} source texts")

    triple_files = sorted(RESULTS_DIR.glob("*_triples.jsonl"))
    logger.info(f"Found {len(triple_files)} model result files")

    random.seed(RANDOM_SEED)
    client = EvalLLMClient()

    all_results = []

    model_triples = {}
    for triple_file in triple_files:
        model_name = triple_file.stem.replace("_triples", "").replace("_", "-")
        triples = load_triples(triple_file)
        model_triples[model_name] = triples

    common_sids = set.intersection(
        *(set(str(t.get("source_id", "")) for t in tris if t.get("source_id")) for tris in model_triples.values())
    )
    common_sids = sorted(common_sids)
    random.shuffle(common_sids)
    logger.info(f"Common source_ids across all models: {len(common_sids)} -> {common_sids}")

    for model_name in sorted(model_triples.keys()):
        logger.info(f"Processing model: {model_name}")
        triples = model_triples[model_name]

        groups = {}
        for t in triples:
            sid = str(t.get("source_id", ""))
            if sid not in groups:
                groups[sid] = []
            groups[sid].append(t)

        for sid in groups:
            random.shuffle(groups[sid])

        sampled = []
        for sid in common_sids:
            if len(sampled) >= SAMPLE_PER_MODEL:
                break
            need = SAMPLE_PER_MODEL - len(sampled)
            sampled.extend(groups.get(sid, [])[:need])

        logger.info(f"[{model_name}] Sampled {len(sampled)} triples from {len(triples)}")

        tasks = []
        for triple in sampled:
            sid = str(triple.get("source_id", ""))
            tasks.append((model_name, sid, triple))

        def _eval_task(args):
            model_name, sid, triple = args
            stext = source_texts.get(sid, "")
            return evaluate_single(client, stext, triple, model_name, sid)

        model_results = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(_eval_task, t): t for t in tasks}
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"Eval {model_name}"):
                model_results.append(future.result())

        all_results.extend(model_results)
        logger.info(f"[{model_name}] Evaluation done. Success: {sum(1 for r in model_results if r['status'] == 'success')}/{len(model_results)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "multi_model_eval.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    logger.info(f"Detailed results saved: {report_path}")

    summary = compute_summary(all_results)
    summary_path = OUTPUT_DIR / "multi_model_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info(f"Summary saved: {summary_path}")

    print_summary(summary)


if __name__ == "__main__":
    main()
