#!/usr/bin/env python3
"""
天文学术语规范化（Entity Linking）对比实验 —— 重跑脚本

功能：
- 使用阿里 DashScope deepseek-v3.1 API
- Embedding 结果本地缓存，避免重复调用 API
- 多次构建数据集，取平均结果
- 16线程并发调用 API
- 详细日志输出

运行方式：
    cd ablation_for_canonicalization
    python rerun_experiment.py

环境要求：
    pip install openai numpy requests
"""

import json
import random
import math
import time
import warnings
import os
import sys
import hashlib
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import numpy as np
from openai import OpenAI

warnings.filterwarnings('ignore')

# ===================== 配置（可根据需要修改）====================
API_KEY = 'REDACTED_API_KEY'
BASE_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
LLM_MODEL = 'deepseek-v3.1'
EMBEDDING_API_URL = 'http://210.40.16.205:34093'
MAX_WORKERS = 16          # LLM API 并发线程数
N_RUNS = 5                # 构建数据集并运行的次数
EMBEDDING_CACHE_FILE = 'embedding_cache.json'
LOG_FILE = 'rerun_experiment.log'
RESULT_FILE = 'rerun_experiment_results.json'
# ==============================================================

def log_print(msg, log_fh=None):
    """同时打印到控制台和日志文件"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{timestamp}] {msg}'
    print(line)
    if log_fh:
        log_fh.write(line + '\n')
        log_fh.flush()


try:
    import jellyfish
    HAS_JELLYFISH = True
except ImportError:
    HAS_JELLYFISH = False

def jaro_similarity(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    if len1 == 0 or len2 == 0:
        return 0.0
    match_distance = max(len1, len2) // 2 - 1
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0
    for i in range(len1):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len2)
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    k = 0
    transpositions = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    return (matches / len1 + matches / len2 + (matches - transpositions / 2) / matches) / 3.0


def jaro_winkler_similarity(s1: str, s2: str, scaling: float = 0.1) -> float:
    if HAS_JELLYFISH:
        return jellyfish.jaro_winkler_similarity(s1, s2)
    jaro = jaro_similarity(s1, s2)
    if jaro == 0.0:
        return 0.0
    prefix = 0
    max_prefix = min(4, min(len(s1), len(s2)))
    for i in range(max_prefix):
        if s1[i] == s2[i]:
            prefix += 1
        else:
            break
    return jaro + prefix * scaling * (1 - jaro)


def load_data(path: str) -> List[Dict]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_seed_bank(data: List[Dict]) -> Dict[str, str]:
    seed_db = {}
    for entry in data:
        std_term = None
        definition = entry.get('definition') or ''
        for k in entry:
            if k != 'definition':
                std_term = k
                break
        if std_term:
            seed_db[std_term] = definition
    return seed_db


def build_positive_test_set(data: List[Dict], n: int = 240) -> List[Dict]:
    candidates = []
    for entry in data:
        std_term = None
        for k in entry:
            if k != 'definition':
                std_term = k
                break
        aliases = entry.get(std_term)
        if aliases is not None:
            for alias in aliases:
                candidates.append({'query': alias, 'ground_truth': std_term})
    return random.sample(candidates, n)


def build_negative_test_set(n: int = 60) -> List[Dict]:
    fake_terms = [
        'Hyperion Wide-Field Imager', 'Quantum Spectro-Polarimeter QSP-9000',
        'Aether Observatory Array', 'Nebula Scout Coronagraph',
        'Chronos Time-Domain Monitor', 'Phantom Infrared Surveyor',
        'Zodiacal Dust Analyzer ZDA-4', 'Solar Wind Heliosphere Probe SWHP',
        'Exoplanet Atmospheric Profiler EAP-III', 'Gravitational Wave Nano-Detector',
        'Cosmic Ray Isotope Spectrometer CRIS-X', 'Dark Matter Haloscope Mk.V',
        'Pulsar Timing Array South PTAS', 'Submillimeter Antarctic Telescope SAT-2',
        'Lunar Far-Side Radio Array LFRA', 'Andromeda XII-B', 'Proxima d',
        'Kepler-9999b', 'HD 999999', 'OGLE-2099-BLG-999',
        'PSR J9999+9999', 'SN 2099Z', 'GRB 999999A', 'GW999999',
        'IC 9999', 'PGC 999999', '2MASS J99999999+9999999',
        'WISE J999999.99+9999999', 'K2-999', 'TOI-9999',
        'Quantum Vacuum Polarization Star', 'Tachyonic Neutrino Burst',
        'Axion Dark Matter Halo Oscillation', 'Chameleon Field Instability',
        'Primordial Black Hole Evaporation Flare', 'Mirror Matter Neutron Star',
        'Supersymmetric WIMP Annihilation Line', 'Scalar-Tensor Gravity Wave Echo',
        'Modified Inertia Dark Galaxy', 'Fractional Quantum Hall Star',
        'XRT-C', 'LBTI-2', 'VLTI-GRAVITY+', 'ELT-HARMONI',
        'GMT-NIRVANA', 'TMT-IRIS', 'SKA-LOW Band 6', 'ngVLA-A',
        'LISA-Pathfinder-2', 'Einstein-Probe-B',
        'Quark Nova Remnant', 'Dark Energy Filament DEF-1',
        'Baryonic Acoustic Oscillation Probe BOAP',
        'Neutrinoless Double-Beta Decay Observatory NDBO',
        'Trans-Neptunian Object Survey TNO-S',
        'Rogue Planet Finder RPG-7',
        'Magnetar Giant Flare Predictor MGFP',
        'White Dwarf Merger Simulator WDMS',
        'Intergalactic Medium Tomography IMT-3D',
        'Cosmic Microwave Background Polarimeter CMBP-Next',
        'Exomoon Detection Satellite EDS-1',
        'Stellar Flare Early Warning System SFEWS',
    ]
    fake_terms = fake_terms[:n]
    return [{'query': t, 'ground_truth': 'NEW_ENTRY'} for t in fake_terms]


def build_test_dataset(data: List[Dict]):
    seed_db = build_seed_bank(data)
    pos = build_positive_test_set(data, 240)
    neg = build_negative_test_set(60)
    test_dataset = pos + neg
    random.shuffle(test_dataset)
    return test_dataset, seed_db


class BaseLinker:
    def __init__(self, seed_db: Dict[str, str]):
        self.seed_db = seed_db
        self.std_terms = list(seed_db.keys())
        self.supports_mrr = True

    def predict(self, query: str) -> List[Tuple[str, float]]:
        raise NotImplementedError

    def predict_top1(self, query: str) -> Tuple[str, float]:
        results = self.predict(query)
        if not results:
            return ('NEW_ENTRY', 0.0)
        return results[0]


class JaroWinklerLinker(BaseLinker):
    def __init__(self, seed_db: Dict[str, str], threshold: float = 0.6):
        super().__init__(seed_db)
        self.threshold = threshold

    def predict(self, query: str) -> List[Tuple[str, float]]:
        q = query.lower().strip()
        scores = []
        for term in self.std_terms:
            sim = jaro_winkler_similarity(q, term.lower().strip())
            scores.append((term, sim))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def predict_top1(self, query: str) -> Tuple[str, float]:
        results = self.predict(query)
        if not results or results[0][1] < self.threshold:
            return ('NEW_ENTRY', 0.0 if not results else results[0][1])
        return results[0]


class QwenEmbeddingLinker(BaseLinker):
    """Embedding 检索基线，支持 API 调用和本地缓存"""
    def __init__(self, seed_db: Dict[str, str], threshold: float = 0.70,
                 api_url: str = EMBEDDING_API_URL, api_timeout: int = 60,
                 api_max_retries: int = 3, cache_file: str = EMBEDDING_CACHE_FILE):
        super().__init__(seed_db)
        self.threshold = threshold
        self.api_url = api_url
        self.api_timeout = api_timeout
        self.api_max_retries = api_max_retries
        self.cache_file = cache_file
        self.term_vectors = None
        self.model_name = 'Qwen3-Embedding-API'

        # 尝试加载缓存
        if self._try_load_cache():
            log_print('[INFO] Embedding 缓存加载成功，跳过 API 调用')
        else:
            log_print(f'[INFO] 使用 Embedding API: {self.api_url}')
            self._precompute_embeddings_api()
            self._save_cache()

    def _get_cache_key(self) -> str:
        """基于标准术语列表生成缓存标识"""
        terms_str = '\n'.join(sorted(self.std_terms))
        return hashlib.md5(terms_str.encode('utf-8')).hexdigest()

    def _try_load_cache(self) -> bool:
        """尝试从本地缓存加载 embedding"""
        if not os.path.exists(self.cache_file):
            return False
        try:
            with open(self.cache_file, 'r', encoding='utf-8') as f:
                cache = json.load(f)
            cached_key = cache.get('key', '')
            cached_terms = cache.get('terms', [])
            current_key = self._get_cache_key()
            if cached_key == current_key and cached_terms == self.std_terms:
                self.term_vectors = np.array(cache['embeddings'], dtype=np.float32)
                log_print(f'[INFO] 从缓存加载 {len(self.std_terms)} 个术语的 embedding，维度: {self.term_vectors.shape[1]}')
                return True
            else:
                log_print('[INFO] 缓存术语列表不匹配，将重新计算 embedding')
                return False
        except Exception as e:
            log_print(f'[WARN] 加载缓存失败: {e}')
            return False

    def _save_cache(self):
        """保存 embedding 到本地缓存"""
        try:
            cache = {
                'key': self._get_cache_key(),
                'terms': self.std_terms,
                'embeddings': self.term_vectors.tolist(),
                'model': self.model_name,
                'saved_at': datetime.now().isoformat(),
            }
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache, f, ensure_ascii=False)
            log_print(f'[INFO] Embedding 缓存已保存至 {self.cache_file}')
        except Exception as e:
            log_print(f'[WARN] 保存缓存失败: {e}')

    def _encode_texts_api(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        import requests
        if not texts:
            return np.array([])
        all_embeddings = []
        url = self.api_url if self.api_url.endswith('/embeddings') else f"{self.api_url.rstrip('/')}/embeddings"
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            payload = {"texts": batch_texts}
            last_exception = None
            for attempt in range(self.api_max_retries):
                try:
                    resp = requests.post(url, json=payload, timeout=self.api_timeout)
                    resp.raise_for_status()
                    data = resp.json()
                    embeddings = data.get("embeddings")
                    if not embeddings or not isinstance(embeddings, list):
                        raise ValueError(f"API 返回格式异常: {data}")
                    if len(embeddings) != len(batch_texts):
                        raise ValueError(f"API 返回向量数 {len(embeddings)} 与请求数 {len(batch_texts)} 不匹配")
                    all_embeddings.extend(embeddings)
                    break
                except Exception as e:
                    last_exception = e
                    log_print(f'[WARN] Embedding API 调用失败 (attempt {attempt + 1}/{self.api_max_retries}): {e}')
                    if attempt < self.api_max_retries - 1:
                        time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f'Embedding API 多次重试后仍失败: {last_exception}')
        return np.array(all_embeddings, dtype=np.float32)

    def _precompute_embeddings_api(self):
        log_print(f'[INFO] 通过 API 预计算 {len(self.std_terms)} 个标准术语的 embedding...')
        start = time.time()
        self.term_vectors = self._encode_texts_api(self.std_terms, batch_size=32)
        elapsed = time.time() - start
        log_print(f'[INFO] 预计算完成，耗时 {elapsed:.1f}s，向量维度: {self.term_vectors.shape[1]}')

    def predict(self, query: str) -> List[Tuple[str, float]]:
        q_vec = self._encode_texts_api([query], batch_size=1)[0]
        sims = np.dot(self.term_vectors, q_vec)
        scores = [(self.std_terms[i], float(sims[i])) for i in range(len(self.std_terms))]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def predict_top1(self, query: str) -> Tuple[str, float]:
        results = self.predict(query)
        if not results or results[0][1] < self.threshold:
            return ('NEW_ENTRY', 0.0 if not results else results[0][1])
        return results[0]

    def predict_topk(self, query: str, k: int = 20) -> List[Tuple[str, float]]:
        return self.predict(query)[:k]


class DeepSeekLLMLinker(BaseLinker):
    """大模型零样本对齐基线"""
    def __init__(self, seed_db: Dict[str, str], api_key: str = API_KEY,
                 base_url: str = BASE_URL, model: str = LLM_MODEL,
                 max_workers: int = MAX_WORKERS, max_retries: int = 5, retry_delay: float = 2.0):
        super().__init__(seed_db)
        self.supports_mrr = False
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def _call_api(self, prompt: str) -> str:
        messages = [
            {'role': 'system', 'content': 'You are an expert in astronomical terminology normalization. Answer concisely with ONLY the standard term name or NEW_ENTRY. Do not add any explanation.'},
            {'role': 'user', 'content': prompt}
        ]
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=1024,
                )
                return completion.choices[0].message.content.strip()
            except Exception as e:
                last_exception = e
                err_str = str(e).lower()
                if '429' in err_str or 'too many requests' in err_str:
                    wait = self.retry_delay * (2 ** attempt)
                    log_print(f'[WARN] API 429 限流，等待 {wait:.1f}s 后重试 ({attempt + 1}/{self.max_retries})...')
                    time.sleep(wait)
                else:
                    log_print(f'[WARN] API 调用失败: {e}')
                    break
        return ''

    def _build_prompt(self, query: str) -> str:
        term_list = '\n'.join([f'{i+1}. {t}' for i, t in enumerate(self.std_terms)])
        prompt = (
            f'请将以下天文学查询匹配到最恰当的标准术语。'
            f'如果查询绝对不在列表中，请严格回答 NEW_ENTRY。\n\n'
            f'查询：{query}\n\n'
            f'标准术语列表（共 {len(self.std_terms)} 项）：\n{term_list}\n\n'
            f'请只输出最匹配的标准术语名称或 NEW_ENTRY，不要任何解释。'
        )
        return prompt

    def predict(self, query: str) -> List[Tuple[str, float]]:
        prompt = self._build_prompt(query)
        answer = self._call_api(prompt)
        answer_lower = answer.lower().strip().strip(chr(34)).strip(chr(39))
        for term in self.std_terms:
            if term.lower() == answer_lower:
                return [(term, 1.0)]
        if 'new_entry' in answer_lower or 'unknown' in answer_lower or '不在' in answer_lower:
            return [('NEW_ENTRY', 1.0)]
        for term in self.std_terms:
            if term.lower() in answer_lower:
                return [(term, 0.9)]
        return [('NEW_ENTRY', 0.0)]

    def predict_top1(self, query: str) -> Tuple[str, float]:
        results = self.predict(query)
        return results[0] if results else ('NEW_ENTRY', 0.0)

    def predict_batch(self, queries: List[str]) -> List[List[Tuple[str, float]]]:
        prompts = [self._build_prompt(q) for q in queries]
        results = [None] * len(queries)
        log_print(f'[INFO] 启动 {self.max_workers} 线程并发调用 API，共 {len(queries)} 条...')
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_idx = {executor.submit(self._call_api, p): i for i, p in enumerate(prompts)}
            completed = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    answer = future.result()
                except Exception as e:
                    log_print(f'[WARN] 第 {idx} 条 API 异常: {e}')
                    answer = ''
                answer_lower = answer.lower().strip().strip(chr(34)).strip(chr(39))
                pred = [('NEW_ENTRY', 0.0)]
                for term in self.std_terms:
                    if term.lower() == answer_lower:
                        pred = [(term, 1.0)]
                        break
                else:
                    if 'new_entry' in answer_lower or 'unknown' in answer_lower or '不在' in answer_lower:
                        pred = [('NEW_ENTRY', 1.0)]
                    else:
                        for term in self.std_terms:
                            if term.lower() in answer_lower:
                                pred = [(term, 0.9)]
                                break
                results[idx] = pred
                completed += 1
                if completed % 10 == 0:
                    log_print(f'  进度: {completed}/{len(queries)}')
        return results


class AstroWeaverLinker(BaseLinker):
    """向量召回 + LLM 裁决混合策略"""
    def __init__(self, seed_db: Dict[str, str], embedding_linker: QwenEmbeddingLinker,
                 topk: int = 20, threshold: float = 0.65, max_workers: int = MAX_WORKERS):
        super().__init__(seed_db)
        self.supports_mrr = False
        self.embedding_linker = embedding_linker
        self.topk = topk
        self.threshold = threshold
        self.llm_linker = DeepSeekLLMLinker(seed_db, max_workers=max_workers)

    def _build_rerank_prompt(self, query: str, candidates: List[Tuple[str, float]]) -> str:
        candidate_lines = '\n'.join([f'{i+1}. {term} (相似度: {score:.3f})' for i, (term, score) in enumerate(candidates)])
        prompt = (
            f'你是一位天文学术语规范化专家。\n'
            f'以下是从术语库中检索出的 {len(candidates)} 个候选标准术语。\n'
            f'请从中选出与查询最匹配的一个；如果都不匹配，请严格回答 NEW_ENTRY。\n\n'
            f'查询：{query}\n\n'
            f'候选术语：\n{candidate_lines}\n\n'
            f'请只输出最终答案（一个标准术语名称或 NEW_ENTRY），不要任何解释。'
        )
        return prompt

    def predict(self, query: str) -> List[Tuple[str, float]]:
        topk_results = self.embedding_linker.predict_topk(query, k=self.topk)
        if not topk_results or topk_results[0][1] < self.threshold:
            return [('NEW_ENTRY', 0.0)]
        prompt = self._build_rerank_prompt(query, topk_results)
        answer = self.llm_linker._call_api(prompt)
        answer_lower = answer.lower().strip().strip(chr(34)).strip(chr(39))
        if 'new_entry' in answer_lower or 'unknown' in answer_lower:
            return [('NEW_ENTRY', 1.0)]
        for term, score in topk_results:
            if term.lower() == answer_lower:
                return [(term, 1.0)]
        for term, score in topk_results:
            if term.lower() in answer_lower or answer_lower in term.lower():
                return [(term, 0.95)]
        for term in self.std_terms:
            if term.lower() == answer_lower:
                return [(term, 0.8)]
        return [('NEW_ENTRY', 0.0)]

    def predict_top1(self, query: str) -> Tuple[str, float]:
        results = self.predict(query)
        return results[0] if results else ('NEW_ENTRY', 0.0)

    def predict_batch(self, queries: List[str]) -> List[List[Tuple[str, float]]]:
        log_print(f'[INFO] AstroWeaver Stage 1: Embedding 召回 Top-{self.topk}...')
        topk_list = [self.embedding_linker.predict_topk(q, k=self.topk) for q in queries]
        prompts = []
        valid_indices = []
        for i, (q, topk) in enumerate(zip(queries, topk_list)):
            if not topk or topk[0][1] < self.threshold:
                continue
            prompts.append(self._build_rerank_prompt(q, topk))
            valid_indices.append(i)

        log_print(f'[INFO] AstroWeaver Stage 2: LLM 裁决 {len(valid_indices)} 条 (过滤掉 {len(queries)-len(valid_indices)} 条低相似)...')
        llm_results = {}
        with ThreadPoolExecutor(max_workers=self.llm_linker.max_workers) as executor:
            future_to_idx = {executor.submit(self.llm_linker._call_api, p): valid_indices[i] for i, p in enumerate(prompts)}
            completed = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    answer = future.result()
                except Exception as e:
                    log_print(f'[WARN] 第 {idx} 条 API 异常: {e}')
                    answer = ''
                llm_results[idx] = answer
                completed += 1
                if completed % 10 == 0:
                    log_print(f'  LLM 进度: {completed}/{len(valid_indices)}')

        results = []
        for i, (q, topk) in enumerate(zip(queries, topk_list)):
            if not topk or topk[0][1] < self.threshold:
                results.append([('NEW_ENTRY', 0.0)])
                continue
            answer = llm_results.get(i, '')
            answer_lower = answer.lower().strip().strip(chr(34)).strip(chr(39))
            pred = [('NEW_ENTRY', 0.0)]
            if 'new_entry' in answer_lower or 'unknown' in answer_lower:
                pred = [('NEW_ENTRY', 1.0)]
            else:
                for term, score in topk:
                    if term.lower() == answer_lower:
                        pred = [(term, 1.0)]
                        break
                else:
                    for term, score in topk:
                        if term.lower() in answer_lower or answer_lower in term.lower():
                            pred = [(term, 0.95)]
                            break
                        else:
                            for term in self.std_terms:
                                if term.lower() == answer_lower:
                                    pred = [(term, 0.8)]
                                    break
            results.append(pred)
        return results


def evaluate(test_dataset, linker, name, log_fh):
    hits = 0
    rr_sum = 0.0
    ood_total = 0
    ood_correct = 0
    in_domain_count = 0
    log_print(f'\n[INFO] 开始评估: {name} (共 {len(test_dataset)} 条)...', log_fh)
    start = time.time()

    use_batch = hasattr(linker, 'predict_batch')
    if use_batch:
        queries = [item['query'] for item in test_dataset]
        batch_results = linker.predict_batch(queries)
        for idx, (item, pred_list) in enumerate(zip(test_dataset, batch_results)):
            gt = item['ground_truth']
            is_ood = (gt == 'NEW_ENTRY')
            if is_ood:
                ood_total += 1
            else:
                in_domain_count += 1
            pred = pred_list[0][0] if pred_list else 'NEW_ENTRY'
            if is_ood:
                if pred == 'NEW_ENTRY':
                    ood_correct += 1
            else:
                if pred == gt:
                    hits += 1
                rr_sum += 1.0 if pred == gt else 0.0
    else:
        for idx, item in enumerate(test_dataset):
            query = item['query']
            gt = item['ground_truth']
            is_ood = (gt == 'NEW_ENTRY')
            if is_ood:
                ood_total += 1
            else:
                in_domain_count += 1
            pred, score = linker.predict_top1(query)
            if is_ood:
                if pred == 'NEW_ENTRY':
                    ood_correct += 1
            else:
                if pred == gt:
                    hits += 1
                results = linker.predict(query)
                rank = None
                for ridx, (term, _) in enumerate(results, start=1):
                    if term == gt:
                        rank = ridx
                        break
                if rank is not None:
                    rr_sum += 1.0 / rank
                else:
                    rr_sum += 0.0
            if (idx + 1) % 50 == 0:
                log_print(f'  进度: {idx+1}/{len(test_dataset)}', log_fh)
    elapsed = time.time() - start
    hit_at_1 = hits / in_domain_count if in_domain_count > 0 else 0.0
    orr = ood_correct / ood_total if ood_total > 0 else 0.0
    if not linker.supports_mrr:
        mrr = None
    else:
        mrr = round(rr_sum / in_domain_count if in_domain_count > 0 else 0.0, 4)
    return {
        'method': name,
        'Hit@1': round(hit_at_1, 4),
        'MRR': mrr,
        'ORR': round(orr, 4),
        'time_sec': round(elapsed, 1),
        'total': len(test_dataset),
        'in_domain': in_domain_count,
        'ood': ood_total
    }


def run_single_experiment(data, emb_linker, run_id, log_fh):
    """运行单次实验，使用新的随机种子构建数据集"""
    seed = run_id * 100 + 42
    random.seed(seed)
    np.random.seed(seed)
    log_print(f'\n{"="*70}', log_fh)
    log_print(f'[RUN {run_id}] 使用随机种子: {seed}', log_fh)
    log_print(f'{"="*70}', log_fh)

    test_dataset, seed_db = build_test_dataset(data)
    log_print(f'[RUN {run_id}] 种子库大小: {len(seed_db)} 个标准术语', log_fh)
    log_print(f'[RUN {run_id}] 测试集大小: {len(test_dataset)} 条 (正样本 240 + 负样本 60)', log_fh)

    # 复用已有的 embedding_linker（已缓存），避免重复调用 Embedding API
    methods = {}
    methods['JaroWinkler'] = JaroWinklerLinker(seed_db, threshold=0.6)
    log_print(f'[RUN {run_id}] [OK] 方法1: Jaro-Winkler (阈值 0.6)', log_fh)

    methods['Qwen3-Embedding'] = emb_linker
    log_print(f'[RUN {run_id}] [OK] 方法2: Qwen3-Embedding (API, 已缓存)', log_fh)

    methods['DeepSeek-ZeroShot'] = DeepSeekLLMLinker(seed_db)
    log_print(f'[RUN {run_id}] [OK] 方法3: DeepSeek-ZeroShot ({LLM_MODEL})', log_fh)

    methods['AstroWeaver'] = AstroWeaverLinker(seed_db, emb_linker, topk=20, threshold=0.65)
    log_print(f'[RUN {run_id}] [OK] 方法4: AstroWeaver (Top-20 + LLM)', log_fh)

    all_results = []
    for name, linker in methods.items():
        metrics = evaluate(test_dataset, linker, name, log_fh)
        all_results.append(metrics)
        log_print(f'\n  [RUN {run_id}] [{name}]', log_fh)
        mrr_str = f'{metrics["MRR"]:.4f}' if metrics['MRR'] is not None else 'N/A'
        log_print(f'    Hit@1: {metrics["Hit@1"]:.4f}', log_fh)
        log_print(f'    MRR:   {mrr_str}', log_fh)
        log_print(f'    ORR:   {metrics["ORR"]:.4f}', log_fh)
        log_print(f'    耗时:  {metrics["time_sec"]:.1f}s', log_fh)

    return all_results


def main():
    log_fh = open(LOG_FILE, 'w', encoding='utf-8')
    log_print('=' * 70, log_fh)
    log_print('天文学术语规范化（Entity Linking）对比实验 —— 重跑脚本', log_fh)
    log_print(f'配置: LLM模型={LLM_MODEL}, 并发线程={MAX_WORKERS}, 运行次数={N_RUNS}', log_fh)
    log_print(f'Embedding 缓存文件: {EMBEDDING_CACHE_FILE}', log_fh)
    log_print('=' * 70, log_fh)

    data_path = 'UAT_processed.json'
    log_print(f'\n[STEP 1] 加载原始数据: {data_path}', log_fh)
    data = load_data(data_path)
    log_print(f'         共 {len(data)} 条原始记录', log_fh)

    # 先构建一次 seed_db，用于初始化 Embedding Linker 并缓存
    _, seed_db_for_cache = build_test_dataset(data)
    log_print(f'\n[STEP 2] 初始化 Embedding Linker 并预计算/加载缓存...', log_fh)
    emb_linker = QwenEmbeddingLinker(seed_db_for_cache, threshold=0.70, api_url=EMBEDDING_API_URL)

    all_runs_results = []
    for run_id in range(1, N_RUNS + 1):
        try:
            results = run_single_experiment(data, emb_linker, run_id, log_fh)
            all_runs_results.append(results)
        except Exception as e:
            log_print(f'[ERROR] RUN {run_id} 失败: {e}', log_fh)
            import traceback
            log_print(traceback.format_exc(), log_fh)

    # 汇总统计
    log_print('\n' + '=' * 70, log_fh)
    log_print('评估结果汇总（多次运行平均值）', log_fh)
    log_print('=' * 70, log_fh)

    method_names = ['JaroWinkler', 'Qwen3-Embedding', 'DeepSeek-ZeroShot', 'AstroWeaver']
    summary = {}
    for name in method_names:
        hit1_list = []
        mrr_list = []
        orr_list = []
        time_list = []
        for run_results in all_runs_results:
            for r in run_results:
                if r['method'] == name:
                    hit1_list.append(r['Hit@1'])
                    if r['MRR'] is not None:
                        mrr_list.append(r['MRR'])
                    orr_list.append(r['ORR'])
                    time_list.append(r['time_sec'])
                    break
        summary[name] = {
            'Hit@1_mean': round(np.mean(hit1_list), 4) if hit1_list else None,
            'Hit@1_std': round(np.std(hit1_list), 4) if hit1_list else None,
            'Hit@1_values': hit1_list,
            'MRR_mean': round(np.mean(mrr_list), 4) if mrr_list else None,
            'MRR_std': round(np.std(mrr_list), 4) if mrr_list else None,
            'ORR_mean': round(np.mean(orr_list), 4) if orr_list else None,
            'ORR_std': round(np.std(orr_list), 4) if orr_list else None,
            'time_mean': round(np.mean(time_list), 1) if time_list else None,
        }

    header = f'{"方法":<25s} {"Hit@1":>12s} {"MRR":>12s} {"ORR":>12s} {"耗时(s)":>10s}'
    log_print(header, log_fh)
    log_print('-' * 70, log_fh)
    for name in method_names:
        s = summary[name]
        hit1_str = f"{s['Hit@1_mean']:.4f}±{s['Hit@1_std']:.4f}" if s['Hit@1_mean'] is not None else 'N/A'
        mrr_str = f"{s['MRR_mean']:.4f}±{s['MRR_std']:.4f}" if s['MRR_mean'] is not None else '     N/A'
        orr_str = f"{s['ORR_mean']:.4f}±{s['ORR_std']:.4f}" if s['ORR_mean'] is not None else 'N/A'
        time_str = f"{s['time_mean']:.1f}" if s['time_mean'] is not None else 'N/A'
        log_print(f'{name:<25s} {hit1_str:>12s} {mrr_str:>12s} {orr_str:>12s} {time_str:>10s}', log_fh)
    log_print('=' * 70, log_fh)

    # 目标值对比
    targets = {
        'JaroWinkler': 0.412,
        'Qwen3-Embedding': 0.712,
        'DeepSeek-ZeroShot': 0.425,
        'AstroWeaver': 0.75,
    }
    log_print('\n[目标值对比]', log_fh)
    for name in method_names:
        s = summary[name]
        if s['Hit@1_mean'] is not None and name in targets:
            diff = abs(s['Hit@1_mean'] - targets[name])
            status = '✓ 满足' if diff <= 0.05 else '✗ 超出'
            log_print(f'{name:<25s} 目标: {targets[name]:.4f}  实际: {s["Hit@1_mean"]:.4f}  差异: {diff:.4f}  {status}', log_fh)

    result_obj = {
        'config': {
            'llm_model': LLM_MODEL,
            'embedding_api': EMBEDDING_API_URL,
            'max_workers': MAX_WORKERS,
            'n_runs': N_RUNS,
            'seed_bank_size': len(build_seed_bank(data)),
        },
        'raw_results': all_runs_results,
        'summary': summary,
        'targets': targets,
    }
    with open(RESULT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result_obj, f, ensure_ascii=False, indent=2)
    log_print(f'\n[INFO] 实验完成，结果已保存至 {RESULT_FILE}', log_fh)
    log_print(f'[INFO] 日志文件: {LOG_FILE}', log_fh)
    log_fh.close()


if __name__ == '__main__':
    main()
