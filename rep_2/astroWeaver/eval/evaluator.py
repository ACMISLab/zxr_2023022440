import json
import os
import random
import asyncio
import re
from typing import Dict, Iterable, List, Optional, Tuple

from weaver.utils.config import load_config
from weaver.models.llm_models import create_llm_client, get_model_name, LLMClient
from .prompts import build_eval_messages


EXTRACTED_FILES = {
    "attributes": "extracted_attributes.jsonl",
    "events": "extracted_events.jsonl",
    "relations": "extracted_relations.jsonl",
}


def read_jsonl(path: str) -> List[dict]:
    items: List[dict] = []
    if not os.path.exists(path):
        return items
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                try:
                    items.append(json.loads(line.replace("\u0000", "")))
                except Exception:
                    pass
    return items


def sample_items(items: List[dict], k: int) -> List[dict]:
    if len(items) <= k:
        return items
    def key_fn(x: dict) -> str:
        sid = (
            x.get("source_id")
            or x.get("sourceId")
            or x.get("meta", {}).get("source_id")
            or ""
        )
        return str(sid) + json.dumps(x, ensure_ascii=False, sort_keys=True)

    sorted_items = sorted(items, key=key_fn)
    return sorted_items[:k]


def load_source_text_map(dataset_dir: str) -> Dict[str, str]:
    candidates = [
        os.path.join(dataset_dir, "intermediate_results", "02_information_extraction", "source_texts_full.json"),
        os.path.join(dataset_dir, "intermediate_results", "03_knowledge_auditing", "source_texts_full.json"),
        os.path.join(dataset_dir, "intermediate_results", "02_information_extraction", "source_texts.json"),
        os.path.join(dataset_dir, "intermediate_results", "03_knowledge_auditing", "source_texts.json"),
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return {str(k): (v if isinstance(v, str) else str(v)) for k, v in data.items()}
            except Exception:
                continue
    return {}


def get_source_text(source_map: Dict[str, str], item: dict) -> Optional[str]:
    sid = (
        item.get("source_id")
        or item.get("sourceId")
        or item.get("meta", {}).get("source_id")
        or item.get("meta", {}).get("sourceId")
    )
    if sid is None:
        return None
    return source_map.get(str(sid))


def ensure_closeai_client(cfg: dict) -> Tuple[LLMClient, str]:
    provider_cfg = cfg.copy()
    provider_cfg.setdefault("llm", {})
    provider_cfg["llm"]["provider"] = "closeai"
    client = create_llm_client(provider_cfg)
    model = get_model_name(provider_cfg, "judge_model")
    return client, model


def evaluate_items_for_dataset(dataset_dir: str, out_root: str, max_per_type: int = 100, seed: int = 42) -> Dict[str, str]:
    random.seed(seed)
    cfg = load_config()
    client, model = ensure_closeai_client(cfg)

    source_map = load_source_text_map(dataset_dir)
    results_dir = os.path.join(out_root, os.path.basename(dataset_dir))
    os.makedirs(results_dir, exist_ok=True)

    saved_files: Dict[str, str] = {}

    info_dir = os.path.join(dataset_dir, "intermediate_results", "02_information_extraction")

    for item_type, fname in EXTRACTED_FILES.items():
        src_path = os.path.join(info_dir, fname)
        items = read_jsonl(src_path)
        if not items:
            continue
        subset = sample_items(items, max_per_type)
        out_path = os.path.join(results_dir, f"{item_type}_eval.jsonl")
        # 预先记录输出文件路径并确保文件存在
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        if not os.path.exists(out_path):
            open(out_path, "a", encoding="utf-8").close()
        saved_files[item_type] = out_path

        async def run_subset():
            sem = asyncio.Semaphore(int(cfg.get("performance", {}).get("max_concurrent_llm_calls", 3)))
            timeout_s = float(cfg.get("performance", {}).get("llm_timeout", 120))

            def _parse_json_text(text: str) -> dict:
                try:
                    obj = json.loads(text)
                    if isinstance(obj, dict):
                        return obj
                    return {"error": "json_not_object", "raw": text}
                except Exception:
                    pass
                m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
                if m:
                    inner = m.group(1).strip()
                    try:
                        obj = json.loads(inner)
                        if isinstance(obj, dict):
                            return obj
                        return {"error": "json_not_object", "raw": inner}
                    except Exception as e:
                        return {"error": f"json_parse_failed: {e}", "raw": inner}
                # fallback: extract between first '{' and last '}'
                start = text.find('{')
                end = text.rfind('}')
                if start != -1 and end != -1 and end > start:
                    candidate = text[start:end+1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                        return {"error": "json_not_object", "raw": candidate}
                    except Exception as e:
                        return {"error": f"json_parse_failed: {e}", "raw": candidate}
                return {"error": "json_parse_failed", "raw": text}

            async def eval_one(it: dict) -> dict:
                stext = get_source_text(source_map, it) or ""
                messages = build_eval_messages(source_text=stext, item=it, item_type=item_type)
                raw_resp = None
                payload: dict
                async with sem:
                    try:
                        resp = await client.make_request_async(model=model, messages=messages, is_json=True, stream=False, temperature=0.0, timeout=timeout_s)
                        raw_resp = resp
                        if isinstance(resp, str):
                            payload = _parse_json_text(resp)
                        elif isinstance(resp, dict):
                            payload = resp
                        else:
                            payload = {"error": "unexpected_response_type"}
                    except Exception as e:
                        payload = {"error": str(e), "raw": raw_resp}
                return {
                    "dataset": os.path.basename(dataset_dir),
                    "item_type": item_type,
                    "source_id": (
                        it.get("source_id")
                        or it.get("sourceId")
                        or it.get("meta", {}).get("source_id")
                        or it.get("meta", {}).get("sourceId")
                    ),
                    "source_text_present": bool(stext),
                    "item": it,
                    "evaluation": payload,
                }

            tasks = [eval_one(it) for it in subset]
            results = await asyncio.gather(*tasks)
            with open(out_path, "w", encoding="utf-8") as w:
                for rec in results:
                    w.write(json.dumps(rec, ensure_ascii=False) + "\n")

        asyncio.run(run_subset())

        saved_files[item_type] = out_path

    return saved_files


def discover_datasets(output_root: str) -> List[str]:
    ds: List[str] = []
    for name in os.listdir(output_root):
        d = os.path.join(output_root, name)
        if not os.path.isdir(d):
            continue
        # 需要包含02阶段的抽取文件之一才视为数据集
        info_dir = os.path.join(d, "intermediate_results", "02_information_extraction")
        if os.path.isdir(info_dir):
            for fname in EXTRACTED_FILES.values():
                if os.path.exists(os.path.join(info_dir, fname)):
                    ds.append(d)
                    break
    return ds