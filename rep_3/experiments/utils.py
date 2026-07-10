import json
import requests
import time
from typing import List, Dict, Optional, Tuple
import sys
import os

# Add parent dir to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from treeQA_Config import proxies, relik_server_url
from LLMs.models import getModelResponse
from embedding.embeddingModel import getEmbeddings

# Use HTTP for Wikidata (HTTPS has issues in this env)
WIKIDATA_API_URL = "http://www.wikidata.org/w/api.php"
WIKIDATA_SPARQL_URL = "http://query.wikidata.org/sparql"
HEADERS = {"User-Agent": "TreeQA-Experiment/1.0"}

def load_simplequestions_data(filepath: str, max_samples: int = 3000) -> List[Dict]:
    """Load SimpleQuestion data, filter reverse relations (R*), take first N."""
    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('\t')
            if len(parts) < 4:
                continue
            subject, relation, obj, question = parts[0], parts[1], parts[2], parts[3]
            if relation.startswith('R'):
                continue
            data.append({
                "subject_qid": subject,
                "relation_pid": relation,
                "object_qid": obj,
                "question": question
            })
            if len(data) >= max_samples:
                break
    return data


def wikidata_search_entity(query: str, limit: int = 5, max_retries: int = 3) -> List[Dict]:
    """Search Wikidata entities by text query."""
    params = {
        "action": "wbsearchentities",
        "format": "json",
        "search": query,
        "language": "en",
        "type": "item",
        "limit": limit
    }
    for attempt in range(max_retries):
        try:
            resp = requests.get(
                WIKIDATA_API_URL, params=params, headers=HEADERS,
                timeout=15, proxies={"http": None, "https": None}
            )
            if resp.status_code == 200:
                return resp.json().get("search", [])
            elif resp.status_code == 429:
                time.sleep(2 ** attempt)
        except Exception as e:
            time.sleep(2 ** attempt)
    return []


def get_entity_relations(qid: str, max_retries: int = 3, use_cache: bool = True) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Get all relations (pointed and pointing) for a QID.
    Returns (pointed_relations, pointing_relations) where key is PID, value is label.
    """
    # Check local cache first
    if use_cache:
        cache_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "relation_cache.json")
        if os.path.exists(cache_path):
            try:
                with open(cache_path, 'r', encoding='utf-8') as f:
                    cache = json.load(f)
                if qid in cache:
                    return cache[qid].get("pointed", {}), cache[qid].get("pointing", {})
            except Exception:
                pass

    # Load property data
    props_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "treeQA", "wikidata_props.json")
    with open(props_path, 'r', encoding='utf-8') as f:
        props_list = json.load(f)
    props_dict = {p["id"]: p for p in props_list}

    pointed = {}
    pointing = {}

    # Pointed relations: QID -> ?target
    sparql_pointed = f"""
    SELECT DISTINCT ?property WHERE {{
      wd:{qid} ?property ?target.
      FILTER(STRSTARTS(STR(?property), "http://www.wikidata.org/prop/direct/P"))
    }}
    LIMIT 200
    """
    # Pointing relations: ?item -> QID
    sparql_pointing = f"""
    SELECT DISTINCT ?property WHERE {{
      ?item ?property wd:{qid}.
      FILTER(STRSTARTS(STR(?property), "http://www.wikidata.org/prop/direct/P"))
    }}
    LIMIT 200
    """

    for sparql, result_dict in [(sparql_pointed, pointed), (sparql_pointing, pointing)]:
        for attempt in range(max_retries):
            try:
                resp = requests.get(
                    WIKIDATA_SPARQL_URL,
                    params={"query": sparql, "format": "json"},
                    headers=HEADERS,
                    timeout=30,
                    proxies={"http": None, "https": None}
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for binding in data.get("results", {}).get("bindings", []):
                        prop_uri = binding["property"]["value"]
                        pid = prop_uri.split("/")[-1]
                        if pid in props_dict:
                            result_dict[pid] = props_dict[pid]["label"]
                    break
                elif resp.status_code == 429:
                    time.sleep(2 ** attempt)
            except Exception:
                time.sleep(2 ** attempt)

    return pointed, pointing


def relik_entity_linking(question: str, top_k: int = 5) -> List[Dict]:
    """Call Relik server for entity linking."""
    url = "http://210.40.16.205:34156/api/relik"
    params = {
        "text": question,
        "is_split_into_words": "false",
        "retriever_batch_size": "32",
        "reader_batch_size": "32",
        "return_windows": "false",
        "use_doc_topic": "false",
        "annotation_type": "char",
        "relation_threshold": "0.5"
    }
    headers = {"accept": "application/json"}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=5, proxies={"http": None, "https": None})
        if resp.status_code != 200:
            return []
        results = []
        for item in resp.json():
            if "candidates" in item and isinstance(item["candidates"], dict) and "span" in item["candidates"]:
                for candidate in item["candidates"]["span"][0][0]:
                    results.append({
                        "text": candidate.get("text", ""),
                        "qid": candidate.get("metadata", {}).get("wikidata", ""),
                        "definition": candidate.get("metadata", {}).get("definition", "")
                    })
        # Deduplicate by qid
        seen = set()
        deduped = []
        for r in results:
            if r["qid"] and r["qid"] not in seen:
                seen.add(r["qid"])
                deduped.append(r)
        return deduped[:top_k]
    except Exception as e:
        print(f"Relik error: {e}")
        return []


def llm_extract_entities(question: str, model_name: str = "deepseekV3_ali") -> List[str]:
    """Use LLM to extract entity mentions from question."""
    prompt = (
        "Extract all named entities from the following question. "
        "Return ONLY a JSON array of strings, with no extra text.\n\n"
        "Examples:\n"
        "Question: what city was alex golfis born in\n"
        'Output: ["alex golfis"]\n\n'
        "Question: Which genre of album is harder.....faster?\n"
        'Output: ["harder.....faster"]\n\n'
        "Question: Where did roger marquis die\n"
        'Output: ["roger marquis"]\n\n'
        f"Question: {question}\n"
        "Output:"
    )
    try:
        content, _ = getModelResponse(prompt, "", model_name=model_name)
        # Try to parse JSON array
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        entities = json.loads(content)
        if isinstance(entities, list):
            return [str(e).strip() for e in entities if str(e).strip()]
    except Exception as e:
        print(f"LLM entity extraction error: {e}, raw: {content if 'content' in dir() else 'N/A'}")
    return []


def llm_entity_linking(question: str, top_k: int = 5, model_name: str = "deepseekV3_ali") -> List[Dict]:
    """LLM extracts entities, then search Wikidata for QIDs."""
    entities = llm_extract_entities(question, model_name=model_name)
    candidates = []
    for ent in entities:
        search_results = wikidata_search_entity(ent, limit=top_k)
        for r in search_results:
            candidates.append({
                "text": r.get("label", ent),
                "qid": r.get("id", ""),
                "definition": r.get("description", "")
            })
    # Deduplicate by qid
    seen = set()
    deduped = []
    for c in candidates:
        if c["qid"] and c["qid"] not in seen:
            seen.add(c["qid"])
            deduped.append(c)
    return deduped[:top_k]


def llm_filter_entities(question: str, candidates: List[Dict], top_k: int = 3, model_name: str = "deepseekV3_ali") -> List[Dict]:
    """Use LLM to filter and rank candidate entities for a question."""
    if len(candidates) <= top_k:
        return candidates

    cand_text = json.dumps(candidates, ensure_ascii=False, indent=2)
    prompt = (
        f"Given the question: '{question}'\n\n"
        f"Here are candidate entities:\n{cand_text}\n\n"
        f"Please select the top {top_k} most relevant entities for answering this question. "
        "Return ONLY a JSON array of the selected QIDs in order of relevance, with no extra text.\n"
        "Output:"
    )
    try:
        content, _ = getModelResponse(prompt, "", model_name=model_name)
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        selected_qids = json.loads(content)
        if isinstance(selected_qids, list):
            qid_set = set(str(q).strip() for q in selected_qids if str(q).strip())
            ordered = []
            for qid in selected_qids:
                qid = str(qid).strip()
                for c in candidates:
                    if c["qid"] == qid:
                        ordered.append(c)
                        break
            # Append any remaining candidates not selected by LLM
            for c in candidates:
                if c["qid"] not in qid_set:
                    ordered.append(c)
            return ordered[:top_k]
    except Exception as e:
        print(f"LLM filter error: {e}")
    return candidates[:top_k]


def combined_entity_linking(question: str, top_k: int = 3, model_name: str = "deepseekV3_ali") -> List[Dict]:
    """Combine Relik and LLM-based results, then use LLM to filter top-k."""
    relik_results = relik_entity_linking(question, top_k=10)
    llm_results = llm_entity_linking(question, top_k=10, model_name=model_name)

    # Union of both
    seen = set()
    union = []
    for c in relik_results + llm_results:
        if c["qid"] and c["qid"] not in seen:
            seen.add(c["qid"])
            union.append(c)

    if not union:
        return []

    return llm_filter_entities(question, union, top_k=top_k, model_name=model_name)


def llm_select_relations(question: str, relations: Dict[str, str], top_k: int = 6, model_name: str = "deepseekV3_ali") -> List[str]:
    """Use LLM to select top-k relation PIDs for a question."""
    if len(relations) <= top_k:
        return list(relations.keys())

    rel_list = [{"pid": pid, "label": label} for pid, label in relations.items()]
    rel_text = json.dumps(rel_list, ensure_ascii=False, indent=2)
    prompt = (
        f"Given the question: '{question}'\n\n"
        f"Here are possible relations from Wikidata:\n{rel_text}\n\n"
        f"Please select the top {top_k} most relevant relations for answering this question. "
        "Return ONLY a JSON array of the selected PIDs in order of relevance, with no extra text.\n"
        "Output:"
    )
    try:
        content, _ = getModelResponse(prompt, "", model_name=model_name)
        content = content.strip()
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        selected_pids = json.loads(content)
        if isinstance(selected_pids, list):
            return [str(p).strip() for p in selected_pids if str(p).strip()][:top_k]
    except Exception as e:
        print(f"LLM relation select error: {e}, raw: {content if 'content' in dir() else 'N/A'}")
    return list(relations.keys())[:top_k]


# Global cache for embedding models
_embedding_models = {}

def get_embedding_model(model_name: str = "all-MiniLM-L6-v2"):
    """Get or load embedding model (cached)."""
    if model_name not in _embedding_models:
        if model_name == "all-MiniLM-L6-v2":
            from sentence_transformers import SentenceTransformer
            _embedding_models[model_name] = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        else:
            raise ValueError(f"Unsupported embedding model: {model_name}")
    return _embedding_models[model_name]


def dense_retrieval_select_relations(
    question: str,
    relations: Dict[str, str],
    top_k: int = 6,
    embed_model: str = "all-MiniLM-L6-v2",
    model_instance = None
) -> List[str]:
    """Use embedding similarity to select top-k relations."""
    if len(relations) <= top_k:
        return list(relations.keys())

    rel_items = list(relations.items())  # [(pid, label), ...]
    texts = [question] + [label for _, label in rel_items]

    # Use local sentence-transformers model for all-MiniLM
    if embed_model == "all-MiniLM-L6-v2":
        try:
            import numpy as np
            model = model_instance or get_embedding_model(embed_model)
            embeddings = model.encode(texts, normalize_embeddings=True)
            q_emb = embeddings[0]
            rel_embs = embeddings[1:]
            scores = np.dot(rel_embs, q_emb)
            top_indices = np.argsort(scores)[::-1][:top_k]
            return [rel_items[i][0] for i in top_indices]
        except Exception as e:
            print(f"Dense retrieval error: {e}")
            return list(relations.keys())[:top_k]
    else:
        # For nv-embed-v2, use the project embedding API if available
        # Fall back to all-MiniLM if not available
        return dense_retrieval_select_relations(question, relations, top_k, "all-MiniLM-L6-v2", model_instance)


def compute_recall_at_k(predictions: List[List[str]], ground_truths: List[str], k_list: List[int]) -> Dict[int, float]:
    """Compute recall@k for entity or relation linking.
    predictions: list of lists, each inner list is ranked predictions for one sample
    ground_truths: list of ground truth IDs
    """
    results = {}
    for k in k_list:
        hits = 0
        total = 0
        for preds, gt in zip(predictions, ground_truths):
            if not gt:
                continue
            total += 1
            if gt in preds[:k]:
                hits += 1
        results[k] = (hits / total * 100) if total > 0 else 0.0
    return results
