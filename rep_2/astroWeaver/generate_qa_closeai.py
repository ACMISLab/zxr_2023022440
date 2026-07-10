import argparse
import json
import os
import math
import time
import threading
import concurrent.futures
import random
import re
DOMAINS = {
    "Cosmology": ["cosmology", "cmb", "dark matter", "dark energy", "galaxy cluster", "expansion", "redshift"],
    "Planetary Science": ["planet", "moon", "asteroid", "comet", "pluto", "venus", "mars", "jupiter", "saturn", "albedo", "perihelion", "aphelion"],
    "Celestial Mechanics": ["orbit", "orbital", "inclination", "eccentricity", "semi-major axis", "mean motion"],
    "Stellar Astronomy": ["star", "supernova", "pulsar", "betelgeuse", "spectral", "luminosity", "temperature", "radius", "mass"],
    "Galactic Astronomy": ["milky way", "andromeda", "m31", "m33", "galaxy", "halo", "bulge", "disk", "ngc", "ic"],
    "Extragalactic Astronomy": ["quasar", "agn", "active galactic nucleus", "supermassive black hole"],
    "Radio Astronomy": ["radio", "vlbi", "vla", "alma", "ghz", "cm"],
    "Observational Astronomy": ["telescope", "aperture", "subaru", "observatory", "hubble", "chandra", "xmm", "nustar", "swift"],
    "High Energy Astrophysics": ["gamma-ray", "x-ray", "grb", "kilonova", "ligo", "gw", "kev", "mev"],
    "Astrophysics": ["astrophysics", "accretion", "radiation", "magnetic field", "spectrum"],
    "Instrumentation": ["spectrograph", "photometer", "interferometer", "ccd", "detector", "filter", "bandpass"]
}
ASTRO_TERMS = [
    "star", "galaxy", "nebula", "planet", "asteroid", "comet", "constellation",
    "orbit", "orbital", "AU", "ly", "parsec", "pc", "redshift", "spectral",
    "telescope", "supernova", "black hole", "neutron star", "quasar", "pulsar",
    "andromeda", "betelgeuse", "orion", "venus", "mars", "jupiter", "pluto",
    "m31", "m33", "milky way", "ngc", "ic", "mas", "magnitude", "ra", "dec",
    "right ascension", "declination", "subaru", "hubble", "chandra", "nustar"
]
def _is_astronomy_related(text: str) -> bool:
    t = (text or "").lower()
    for k in ASTRO_TERMS:
        if k.lower() in t:
            return True
    return False

def _classify_domain(question: str, source_text: str) -> str:
    s = ((question or "") + " " + (source_text or "")).lower()
    for d, kws in DOMAINS.items():
        for k in kws:
            if k.lower() in s:
                return d
    return "Astrophysics"
from pathlib import Path
from typing import List, Dict, Any
from weaver.utils.config import load_config
from weaver.models.llm_models import create_llm_client, LLMClient, get_model_name

def read_full(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)

def pick_ids(d: Dict[str, str], n: int) -> List[str]:
    ids = list(d.keys())
    if len(ids) <= n:
        return ids
    step = max(1, len(ids) // n)
    return ids[::step][:n]

def build_messages(text: str, structured_snippets: List[str]) -> List[Dict[str, str]]:
    schema = {
        "question": "string",
        "answer": "string",
        "answer_type": "one of [entity|number|date|symbol|char]",
        "domain": "one of [Astrophysics|Stellar Astronomy|Planetary Science|Celestial Mechanics|Galactic Astronomy|Extragalactic Astronomy|Cosmology|Radio Astronomy|High Energy Astrophysics|Observational Astronomy|Instrumentation]",
        "eval": {
            "difficulty": "1-5 integer",
            "steps": "integer",
            "hops": ">=2 integer",
            "reasoning_quality": "one of [low|medium|high]",
            "factuality": "one of [low|medium|high]",
            "marginality": "one of [core|peripheral|edge]",
            "ambiguity": "one of [none|low|medium|high]"
        },
        "sources": [
            {"source_type": "full", "ref": "short quote or marker"},
            {"source_type": "structured", "ref": "title or key"}
        ]
    }
    sys_prompt = (
        "You are an astronomy QA generator. Using only the provided text fragments, generate a high-quality, standalone question and answer.\n"
        "Requirements:\n"
        "- Generate exactly one question per document.\n"
        "- The answer must be a single, concrete entity, numeric value, date, symbol, or single character.\n"
        "- The question must not contain phrases like 'based on the above' or 'according to the text'.\n"
        "- Do not ask about identifiers, numbers, filenames, tags, or schema fields.\n"
        "- Questions must target astronomical entities or quantitative properties.\n"
        "- If the provided text(s) are not astronomy-related, return an empty JSON array.\n"
        "- Output strictly a JSON array of length 1 following the schema.\n"
        "- Do not use external knowledge; only use the given 'full' and 'structured' content."
    )
    user_prompt = (
        "Full fragment:\n" + text + "\n\nStructured entries (excerpt):\n" + "\n".join(structured_snippets) +
        "\n\nSchema:\n" + json.dumps(schema, ensure_ascii=False) +
        "\n\nPlease output a JSON array containing exactly 1 element."
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source_full_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--total", type=int, default=200)
    parser.add_argument("--docs", type=int, default=20)
    parser.add_argument("--per_doc", type=int, default=10)
    parser.add_argument("--model", default=None)
    parser.add_argument("--api_key", default=None)
    parser.add_argument("--structured_path", default="c:\\Users\\Administrator\\Desktop\\astroWeaver\\data\\output\\result_output\\intermediate_results\\01_data_acquisition\\structured_data.json")
    parser.add_argument("--max_workers", type=int, default=6)
    parser.add_argument("--min_struct_len", type=int, default=80)
    args = parser.parse_args()

    cfg = load_config()
    data_map = read_full(args.source_full_path)
    # 读取structured数据
    try:
        with open(args.structured_path, "r", encoding="utf-8") as sf:
            raw_structured = json.load(sf)
    except Exception:
        raw_structured = []
    # 规范化 structured 数据为列表，保留 JSON 标识符（键）
    structured_list: List[Dict[str, Any]] = []
    if isinstance(raw_structured, dict):
        for k, v in raw_structured.items():
            ttl = str(v.get("title") or v.get("name") or k)
            txt = str(v.get("content") or v.get("text") or v.get("body") or "")
            full_text = (ttl + "：" + txt)
            if len(txt.strip()) >= args.min_struct_len:
                structured_list.append({"id": k, "title": ttl, "text": txt, "full_text": full_text})
    elif isinstance(raw_structured, list):
        for v in raw_structured:
            if isinstance(v, dict) and len(v) > 0:
                ident = next(iter(v.keys()))
                payload = v.get(ident, {})
                try:
                    txt = json.dumps(payload, ensure_ascii=False)
                except Exception:
                    txt = str(payload)
                full_text = ident + "：" + txt
                if len(txt.strip()) >= args.min_struct_len:
                    structured_list.append({"id": ident, "title": ident, "text": txt, "full_text": full_text})
    else:
        structured_list = []
    structured_snippets_all: List[str] = []
    for it in structured_list[:50]:
        snippet = it["full_text"][:800]
        structured_snippets_all.append(snippet)

    ensure_dir(args.output_dir)
    out_path = str(Path(args.output_dir) / "qa_from_result_output_closeai.json")

    if args.api_key:
        base_url = cfg.get("llm", {}).get("closeai", {}).get("base_url", "https://api.openai-proxy.org/v1")
        client = LLMClient(api_key=args.api_key, base_url=base_url, provider="closeai")
    else:
        client = create_llm_client(cfg)

    model = args.model or get_model_name(cfg, "extraction_model")

    # 随机抽取 full 文档集合
    all_full_ids = list(data_map.keys())
    random.shuffle(all_full_ids)
    ids = all_full_ids[:min(args.docs, args.total)]
    need = args.total

    results: List[Dict[str, Any]] = []
    results_lock = threading.Lock()
    progress_lock = threading.Lock()
    print(f"Starting generation: total={need}, docs_selected={len(ids)}, threads={args.max_workers}")

    def _extract_json_array(text: str) -> List[Dict[str, Any]]:
        try:
            # direct parse
            return json.loads(text)
        except Exception:
            pass
        # strip code fences
        cleaned = re.sub(r"^```[\s\S]*?```$", lambda m: m.group(0).strip('`'), text)
        # find first '[' and last ']' to extract array
        start = cleaned.find('[')
        end = cleaned.rfind(']')
        if start != -1 and end != -1 and end > start:
            segment = cleaned[start:end+1]
            try:
                return json.loads(segment)
            except Exception:
                return []
        return []

    def process_full(sid: str) -> List[Dict[str, Any]]:
        text = data_map.get(sid, "")
        excerpt_for_prompt = text[:4000]
        struct_subset: List[str] = []  # full-only 模式不提供structured片段
        messages = build_messages(excerpt_for_prompt, struct_subset)
        content = "[]"
        for attempt in range(3):
            try:
                content = client.make_request(model=model, messages=messages, is_json=True, stream=False)
                break
            except Exception as e:
                with progress_lock:
                    print(f"{sid} attempt {attempt+1} failed: {e}")
                time.sleep(1.5)
        arr = _extract_json_array(content)
        out: List[Dict[str, Any]] = []
        for item in arr:
            if not isinstance(item, dict):
                continue
            q = item.get("question")
            a = item.get("answer")
            at = item.get("answer_type")
            ev = item.get("eval") or {"difficulty": 3, "steps": 2, "hops": 2, "reasoning_quality": "medium", "factuality": "medium", "marginality": "peripheral", "ambiguity": "low"}
            srcs = item.get("sources") or [{"source_type": "full", "ref": excerpt_for_prompt[:160]}]
            if not q or not a:
                continue
            q_text = str(q)
            a_text = str(a)
            if not (_is_astronomy_related(q_text) or _is_astronomy_related(text)):
                continue
            domain = item.get("domain") or _classify_domain(q_text, text)
            out.append({
                "id": sid + ":" + str(len(out)),
                "question": q,
                "answer": a,
                "answer_type": at,
                "domain": domain,
                "eval": ev,
                "sources": srcs,
                "source_id": sid,
                "source_doc": text,
                "source_structured": ""
            })
        return out[:1]

    def process_struct(idx: int) -> List[Dict[str, Any]]:
        it = structured_list[idx] if idx < len(structured_list) else {"id": "structured", "full_text": ""}
        ttl = str(it.get("id") or "structured")
        struct_text = str(it.get("full_text") or "")
        struct_text_for_prompt = struct_text[:2000]
        messages = build_messages("", [struct_text_for_prompt])
        content = "[]"
        sid = f"structured:{ttl}"
        for attempt in range(3):
            try:
                content = client.make_request(model=model, messages=messages, is_json=True, stream=False)
                break
            except Exception as e:
                with progress_lock:
                    print(f"{sid} 第{attempt+1}次调用失败：{e}")
                time.sleep(1.5)
        arr = _extract_json_array(content)
        out: List[Dict[str, Any]] = []
        for item in arr:
            if not isinstance(item, dict):
                continue
            q = item.get("question")
            a = item.get("answer")
            at = item.get("answer_type")
            ev = item.get("eval") or {"difficulty": 3, "steps": 2, "hops": 2, "reasoning_quality": "medium", "factuality": "medium", "marginality": "peripheral", "ambiguity": "low"}
            srcs = item.get("sources") or [{"source_type": "structured", "ref": ttl}]
            # 过滤低质量或元数据问题
            bad_patterns = ["标识符", "编号", "ID", "schema", "字段", "标签", "文件名"]
            if any(p in str(q) for p in bad_patterns):
                continue
            if isinstance(a, str) and a.isdigit() and ("structured_" in ttl or a in ttl):
                continue
            if not q or not a:
                continue
            q_text = str(q)
            a_text = str(a)
            if not (_is_astronomy_related(q_text) or _is_astronomy_related(struct_text)):
                continue
            domain = item.get("domain") or _classify_domain(q_text, struct_text)
            out.append({
                "id": sid + ":" + str(len(out)),
                "question": q,
                "answer": a,
                "answer_type": at,
                "domain": domain,
                "eval": ev,
                "sources": srcs,
                "source_id": sid,
                "source_doc": struct_text,
                "source_structured": struct_text
            })
        return out[:1]

    # 拆分为一半使用full文本，一半使用structured
    half_full = need // 2
    half_struct = need - half_full
    # 随机抽取 full 与 structured
    ids_full = all_full_ids[:min(half_full, len(all_full_ids))]
    idx_struct_all = list(range(len(structured_list)))
    if half_struct > 0 and idx_struct_all:
        random.shuffle(idx_struct_all)
        idx_struct = idx_struct_all[:min(half_struct, len(idx_struct_all))]
    else:
        idx_struct = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futures = {}
        for sid in ids_full:
            futures[ex.submit(process_full, sid)] = sid
        for i in idx_struct:
            futures[ex.submit(process_struct, i)] = f"structured:{i}"
        for fut in concurrent.futures.as_completed(futures):
            src = futures[fut]
            try:
                items = fut.result()
            except Exception as e:
                with progress_lock:
                    print(f"{src} processing failed: {e}")
                items = []
            with results_lock:
                take = 1 if len(results) < need and items else 0
                results.extend(items[:take])
            with progress_lock:
                percent = (len(results) / need) * 100 if need else 100
                print(f"Progress: {len(results)}/{need} ({percent:.1f}%) from {src}")
            if len(results) >= need:
                break

    # 缺口填充：如仍未达到目标数量，继续随机抽取剩余来源补齐
    if len(results) < need:
        missing = need - len(results)
        with progress_lock:
            print(f"Gap fill: {missing}")
        extra_full_ids = all_full_ids[len(ids_full):]
        extra_struct_idx = [i for i in idx_struct_all if i not in idx_struct]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futures = {}
            # Prefer filling from full, then structured
            use_full = min(missing, len(extra_full_ids))
            use_struct = min(missing - use_full, len(extra_struct_idx))
            for sid in extra_full_ids[:use_full]:
                futures[ex.submit(process_full, sid)] = sid
            for i in extra_struct_idx[:use_struct]:
                futures[ex.submit(process_struct, i)] = f"structured:{i}"
            for fut in concurrent.futures.as_completed(futures):
                src = futures[fut]
                try:
                    items = fut.result()
                except Exception as e:
                    with progress_lock:
                        print(f"{src} gap-fill failed: {e}")
                    items = []
                with results_lock:
                    take = 1 if len(results) < need and items else 0
                    results.extend(items[:take])
                with progress_lock:
                    percent = (len(results) / need) * 100 if need else 100
                    print(f"Progress: {len(results)}/{need} ({percent:.1f}%) filled from {src}")
                if len(results) >= need:
                    break

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Wrote {len(results)} QAs to: {out_path}")

if __name__ == "__main__":
    main()