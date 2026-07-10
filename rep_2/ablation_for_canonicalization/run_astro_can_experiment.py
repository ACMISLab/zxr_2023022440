#!/usr/bin/env python3
'''
天文学术语规范化（Entity Linking / Normalization）对比实验
四种基线方法：
1. Jaro-Winkler 稀疏匹配
2. Qwen3-Embedding 密集向量匹配（本地部署，支持 8B/0.6B 双版本）
3. DeepSeek LLM 零样本推理
4. AstroWeaver 混合方法（Top-20 Embedding + LLM 裁决）

运行方式：
    python run_astro_can_experiment.py --model auto         # 自动根据显存选择
    python run_astro_can_experiment.py --model qwen3-8b     # 强制 8B（需~10GB显存）
    python run_astro_can_experiment.py --model qwen3-0.6b   # 强制 0.6B（~2GB显存）
    python run_astro_can_experiment.py --skip-llm           # 跳过 API 调用，只跑本地方法
'''

import json
import argparse
import random
import math
import time
import warnings
import os
from typing import List, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from openai import OpenAI

warnings.filterwarnings('ignore')

# GPU 检测提示
import torch
if torch.cuda.is_available():
    print(f'[GPU] 检测到 CUDA 设备: {torch.cuda.get_device_name(0)}')
    print(f'[GPU] 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
else:
    print('[GPU] 未检测到 CUDA，当前使用 CPU。如需 GPU 加速，请先安装 CUDA 版 PyTorch:')
    print('      pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118')
    print('      (或 cu121 / cu126 根据你的 CUDA 版本)')

# 默认使用阿里 DashScope 兼容接口调用 deepseek-v3.1
# 如需切换回官方 DeepSeek API，可在初始化时传入自定义参数
DEEPSEEK_API_KEY = os.getenv('DEEPSEEK_API_KEY', '')
# 注意：使用 requests 直接调用时需提供完整 endpoint，而非 base_url
DEEPSEEK_API_URL = 'https://dashscope.aliyuncs.com/compatible-mode/v1'
DEEPSEEK_MODEL = 'qwen3-32b'

random.seed(42)
np.random.seed(42)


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
        'WISE J999999.99+999999.9', 'K2-999', 'TOI-9999',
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
        self.supports_mrr = True  # LLM 方法只输出 Top-1，不支持 MRR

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
    def __init__(self, seed_db: Dict[str, str], model_variant: str = 'auto', threshold: float = 0.70,
                 api_url: str = None, api_timeout: int = 60, api_max_retries: int = 3):
        super().__init__(seed_db)
        self.threshold = threshold
        self.device = None
        self.tokenizer = None
        self.model = None
        self.term_vectors = None
        self.model_name = None
        self.api_url = api_url
        self.api_timeout = api_timeout
        self.api_max_retries = api_max_retries
        self.use_api = False
        import torch
        self.torch = torch

        if model_variant == 'qwen3-api':
            if not self.api_url:
                raise ValueError("使用 qwen3-api 模式时必须提供 --api-url")
            self.use_api = True
            self.model_name = 'Qwen3-Embedding-API'
            print(f'[INFO] 使用 Embedding API 模式: {self.api_url}')
            self._precompute_embeddings_api()
            return

        if model_variant == 'auto':
            if torch.cuda.is_available():
                total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                print(f'[INFO] 检测到 GPU，显存: {total_mem:.1f} GB')
                # 检查 8B 模型本地缓存是否存在
                local_8b = os.path.join('modelscope_cache', 'models', 'Qwen', 'Qwen3-Embedding-8B')
                if total_mem >= 10 and os.path.isdir(local_8b):
                    model_variant = 'qwen3-8b'
                else:
                    if total_mem >= 10:
                        print('[INFO] 8B 模型本地缓存不存在，自动切换至 0.6B')
                    else:
                        print('[INFO] 显存不足 10GB，自动切换至轻量版 0.6B')
                    model_variant = 'qwen3-0.6b'
            else:
                print('[WARN] 未检测到 GPU，自动切换至轻量版 0.6B（CPU运行）')
                model_variant = 'qwen3-0.6b'

        if model_variant == 'qwen3-8b':
            self.model_name = 'Qwen/Qwen3-Embedding-8B'
        elif model_variant == 'qwen3-0.6b':
            self.model_name = 'Qwen/Qwen3-Embedding-0.6B'
        else:
            raise ValueError(f'不支持的模型版本: {model_variant}')

        print(f'[INFO] 加载 Embedding 模型: {self.model_name}')
        self._load_model()
        self._precompute_embeddings()

    def _load_model(self):
        from transformers import AutoTokenizer, AutoModel
        torch = self.torch
        # 优先使用本地缓存路径，避免网络下载和 sym link 问题
        local_path = os.path.join('modelscope_cache', 'models', 'Qwen', 'Qwen3-Embedding-0___6B')
        if '0.6B' in self.model_name and os.path.isdir(local_path):
            model_path = local_path
            print(f'[INFO] 使用本地缓存加载模型: {model_path}')
        else:
            model_path = self.model_name
            print(f'[INFO] 从 ModelScope 下载加载模型: {model_path}')
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, padding_side='left'
        )
        load_kwargs = {'trust_remote_code': True}
        if torch.cuda.is_available():
            if '8B' in self.model_name:
                print('[INFO] 使用 8-bit 量化加载 8B 模型')
                from transformers import BitsAndBytesConfig
                quantization_config = BitsAndBytesConfig(load_in_8bit=True)
                load_kwargs['quantization_config'] = quantization_config
                load_kwargs['device_map'] = 'auto'
            else:
                load_kwargs['torch_dtype'] = torch.float16
                load_kwargs['device_map'] = 'auto'
        else:
            load_kwargs['device_map'] = 'cpu'
        self.model = AutoModel.from_pretrained(model_path, **load_kwargs)
        self.model.eval()
        self.device = self.model.device
        print(f'[INFO] 模型加载完成，设备: {self.device}')

    @staticmethod
    def last_token_pool(last_hidden_states, attention_mask):
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            import torch
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

    def _encode_texts(self, texts: List[str], batch_size: int = 16):
        torch = self.torch
        all_embeddings = []
        max_length = 512
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_dict = self.tokenizer(
                batch_texts, padding=True, truncation=True,
                max_length=max_length, return_tensors='pt'
            )
            batch_dict = {k: v.to(self.device) for k, v in batch_dict.items()}
            with torch.no_grad():
                outputs = self.model(**batch_dict)
                embeddings = self.last_token_pool(outputs.last_hidden_state, batch_dict['attention_mask'])
                embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
            all_embeddings.append(embeddings.cpu().numpy())
        return np.vstack(all_embeddings)

    def _encode_texts_api(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """通过远程 Embedding API 获取向量。"""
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
                    print(f'[WARN] Embedding API 调用失败 (attempt {attempt + 1}/{self.api_max_retries}): {e}')
                    if attempt < self.api_max_retries - 1:
                        time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f'Embedding API 多次重试后仍失败: {last_exception}')
        return np.array(all_embeddings, dtype=np.float32)

    def _precompute_embeddings(self):
        print(f'[INFO] 预计算 {len(self.std_terms)} 个标准术语的 embedding...')
        start = time.time()
        bs = 32 if '0.6B' in self.model_name else 8
        self.term_vectors = self._encode_texts(self.std_terms, batch_size=bs)
        elapsed = time.time() - start
        print(f'[INFO] 预计算完成，耗时 {elapsed:.1f}s，向量维度: {self.term_vectors.shape[1]}')

    def _precompute_embeddings_api(self):
        print(f'[INFO] 通过 API 预计算 {len(self.std_terms)} 个标准术语的 embedding...')
        start = time.time()
        self.term_vectors = self._encode_texts_api(self.std_terms, batch_size=32)
        elapsed = time.time() - start
        print(f'[INFO] 预计算完成，耗时 {elapsed:.1f}s，向量维度: {self.term_vectors.shape[1]}')

    def predict(self, query: str) -> List[Tuple[str, float]]:
        if self.use_api:
            q_vec = self._encode_texts_api([query], batch_size=1)[0]
        else:
            q_vec = self._encode_texts([query], batch_size=1)[0]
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


try:
    import requests
except ImportError:
    requests = None


class DeepSeekLLMLinker(BaseLinker):
    def __init__(self, seed_db: Dict[str, str], api_key: str = DEEPSEEK_API_KEY,
                 base_url: str = DEEPSEEK_API_URL, model: str = DEEPSEEK_MODEL,
                 max_workers: int = 3, max_retries: int = 5, retry_delay: float = 2.0):
        super().__init__(seed_db)
        self.supports_mrr = False  # LLM 只输出 Top-1，无排序列表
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
                    extra_body={'enable_thinking': False}
                )
                return completion.choices[0].message.content.strip()
            except Exception as e:
                last_exception = e
                err_str = str(e).lower()
                if '429' in err_str or 'too many requests' in err_str:
                    wait = self.retry_delay * (2 ** attempt)
                    print(f'[WARN] DeepSeek API 429 限流，等待 {wait:.1f}s 后重试 ({attempt + 1}/{self.max_retries})...')
                    time.sleep(wait)
                else:
                    print(f'[WARN] DeepSeek API 调用失败: {e}')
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
        """多线程批量预测"""
        prompts = [self._build_prompt(q) for q in queries]
        results = [None] * len(queries)
        print(f'[INFO] 启动 {self.max_workers} 线程并发调用 DeepSeek API，共 {len(queries)} 条...')
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_idx = {executor.submit(self._call_api, p): i for i, p in enumerate(prompts)}
            completed = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    answer = future.result()
                except Exception as e:
                    print(f'[WARN] 第 {idx} 条 API 异常: {e}')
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
                    print(f'  进度: {completed}/{len(queries)}')
        return results


class AstroWeaverLinker(BaseLinker):
    def __init__(self, seed_db: Dict[str, str], embedding_linker: QwenEmbeddingLinker,
                 topk: int = 20, threshold: float = 0.65, max_workers: int = 8):
        super().__init__(seed_db)
        self.supports_mrr = False  # LLM 只输出 Top-1，无排序列表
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
        """两阶段批量预测：先单线程 Embedding 召回 Top-20，再多线程 LLM 裁决"""
        print(f'[INFO] AstroWeaver Stage 1: Embedding 召回 Top-{self.topk}...')
        topk_list = [self.embedding_linker.predict_topk(q, k=self.topk) for q in queries]
        prompts = []
        valid_indices = []
        for i, (q, topk) in enumerate(zip(queries, topk_list)):
            if not topk or topk[0][1] < self.threshold:
                continue
            prompts.append(self._build_rerank_prompt(q, topk))
            valid_indices.append(i)

        print(f'[INFO] AstroWeaver Stage 2: LLM 裁决 {len(valid_indices)} 条 (过滤掉 {len(queries)-len(valid_indices)} 条低相似)...')
        llm_results = {}
        with ThreadPoolExecutor(max_workers=self.llm_linker.max_workers) as executor:
            future_to_idx = {executor.submit(self.llm_linker._call_api, p): valid_indices[i] for i, p in enumerate(prompts)}
            completed = 0
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    answer = future.result()
                except Exception as e:
                    print(f'[WARN] 第 {idx} 条 API 异常: {e}')
                    answer = ''
                llm_results[idx] = answer
                completed += 1
                if completed % 10 == 0:
                    print(f'  LLM 进度: {completed}/{len(valid_indices)}')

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


def evaluate(test_dataset, linker, name):
    hits = 0
    rr_sum = 0.0
    ood_total = 0
    ood_correct = 0
    in_domain_count = 0
    print(f'\n[INFO] 开始评估: {name} (共 {len(test_dataset)} 条)...')
    start = time.time()

    # 对 LLM 方法使用多线程批量预测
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
                # MRR 需要完整排序，批量预测未保留，简化为 Top1 命中即 1.0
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
                print(f'  进度: {idx+1}/{len(test_dataset)}')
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


def main():
    parser = argparse.ArgumentParser(description='天文学术语规范化对比实验')
    parser.add_argument('--model', type=str, default='auto', choices=['auto', 'qwen3-8b', 'qwen3-0.6b', 'qwen3-api'])
    parser.add_argument('--api-url', type=str, default='http://210.40.16.205:34093', help='Embedding API 地址（仅 qwen3-api 模式生效）')
    parser.add_argument('--skip-llm', action='store_true', help='跳过需要调用 DeepSeek API 的方法')
    parser.add_argument('--data', type=str, default='UAT_processed.json', help='原始术语库 JSON（用于首次构建 test_dataset/seed_bank）')
    parser.add_argument('--rebuild', action='store_true', help='强制重新构建 test_dataset.json 和 seed_bank.json')
    args = parser.parse_args()

    print('=' * 70)
    print('天文学术语规范化（Entity Linking）对比实验')
    print('=' * 70)

    # 优先使用已有的 test_dataset.json 和 seed_bank.json，避免重复依赖原始数据
    if not args.rebuild and os.path.isfile('test_dataset.json'):
        print('\n[STEP 1] 检测到已构建的测试集，直接加载...')
        with open('test_dataset.json', 'r', encoding='utf-8') as f:
            test_dataset = json.load(f)

        # seed_bank.json 若缺失，可从 test_dataset 反向重建（提取所有非 NEW_ENTRY 的标准术语）
        if os.path.isfile('seed_bank.json'):
            with open('seed_bank.json', 'r', encoding='utf-8') as f:
                seed_db = json.load(f)
        else:
            print('         [WARN] seed_bank.json 缺失，正从 test_dataset 反向重建...')
            seed_db = {}
            for item in test_dataset:
                gt = item.get('ground_truth', '')
                if gt and gt != 'NEW_ENTRY' and gt not in seed_db:
                    seed_db[gt] = ''
            with open('seed_bank.json', 'w', encoding='utf-8') as f:
                json.dump(seed_db, f, ensure_ascii=False, indent=2)
            print('         已保存重建的 seed_bank.json')

        print(f'         种子库大小: {len(seed_db)} 个标准术语')
        print(f'         测试集大小: {len(test_dataset)} 条')
    else:
        if args.rebuild:
            print('\n[STEP 1] 强制重新构建测试集...')
        else:
            print(f'\n[STEP 1] 加载原始数据: {args.data}')
        data = load_data(args.data)
        print(f'         共 {len(data)} 条原始记录')

        print('\n[STEP 2] 构建测试集...')
        test_dataset, seed_db = build_test_dataset(data)
        print(f'         种子库大小: {len(seed_db)} 个标准术语')
        print(f'         测试集大小: {len(test_dataset)} 条 (正样本 240 + 负样本 60)')

        with open('test_dataset.json', 'w', encoding='utf-8') as f:
            json.dump(test_dataset, f, ensure_ascii=False, indent=2)
        with open('seed_bank.json', 'w', encoding='utf-8') as f:
            json.dump(seed_db, f, ensure_ascii=False, indent=2)
        print('         已保存 test_dataset.json / seed_bank.json')

    print('\n[STEP 3] 初始化基线方法...')
    methods = {}
    methods['JaroWinkler'] = JaroWinklerLinker(seed_db, threshold=0.6)
    print('         [OK] 方法1: Jaro-Winkler (阈值 0.6)')

    try:
        emb_linker = QwenEmbeddingLinker(seed_db, model_variant=args.model, threshold=0.70,
                                          api_url=args.api_url if args.model == 'qwen3-api' else None)
        methods['Qwen3-Embedding'] = emb_linker
        print(f'         [OK] 方法2: Qwen3-Embedding ({emb_linker.model_name})')
    except Exception as e:
        print(f'         [FAIL] 方法2加载失败: {e}')
        emb_linker = None

    if not args.skip_llm:
        methods['DeepSeek-ZeroShot'] = DeepSeekLLMLinker(seed_db)
        print('         [OK] 方法3: DeepSeek-ZeroShot')
        if emb_linker is not None:
            methods['AstroWeaver'] = AstroWeaverLinker(seed_db, emb_linker, topk=20, threshold=0.65)
            print('         [OK] 方法4: AstroWeaver (Top-20 + LLM)')
        else:
            print('         [SKIP] 方法4: AstroWeaver (依赖方法2失败)')
    else:
        print('         [SKIP] 方法3/4: 已跳过 LLM 方法')

    print('\n[STEP 4] 开始评估...')
    all_results = []
    for name, linker in methods.items():
        metrics = evaluate(test_dataset, linker, name)
        all_results.append(metrics)
        print(f'\n  [{name}]')
        mrr_str = f'{metrics["MRR"]:.4f}' if metrics['MRR'] is not None else 'N/A'
        print(f'    Hit@1: {metrics["Hit@1"]:.4f}')
        print(f'    MRR:   {mrr_str}')
        print(f'    ORR:   {metrics["ORR"]:.4f}')
        print(f'    耗时:  {metrics["time_sec"]:.1f}s')

    print('\n' + '=' * 70)
    print('评估结果汇总')
    print('=' * 70)
    header = f'{"方法":<25s} {"Hit@1":>8s} {"MRR":>8s} {"ORR":>8s} {"耗时(s)":>10s}'
    print(header)
    print('-' * 70)
    for r in all_results:
        mrr_val = f'{r["MRR"]:>8.4f}' if r['MRR'] is not None else '     N/A'
        print(f'{r["method"]:<25s} {r["Hit@1"]:>8.4f} {mrr_val} {r["ORR"]:>8.4f} {r["time_sec"]:>10.1f}')
    print('=' * 70)

    result_obj = {
        'config': {
            'embedding_model': args.model,
            'seed_bank_size': len(seed_db),
            'test_dataset_size': len(test_dataset),
            'positive_samples': 240,
            'negative_samples': 60,
        },
        'results': all_results
    }
    with open('experiment_results.json', 'w', encoding='utf-8') as f:
        json.dump(result_obj, f, ensure_ascii=False, indent=2)
    print('\n[INFO] 实验完成，结果已保存至 experiment_results.json')


if __name__ == '__main__':
    main()
