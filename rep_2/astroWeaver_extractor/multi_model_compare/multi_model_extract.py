#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模型对比抽取脚本。

功能：
    1. 从语料库中自动选取最长的 N 个文档（默认 10 个）
    2. 使用多个不同 LLM 模型分别对这 N 个文档进行三元组抽取
    3. 提示词完全复用主模块（关系抽取 + 属性抽取）
    4. 多线程并发：每个模型独立一个线程处理全部文档
    5. 每个模型独立增量保存（断点续传）
    6. 输出格式统一为扁平三元组，不含 confidence

输出格式：
    {"subject": "...", "predicate": "...", "object": "...", "source_id": "..."}
"""

import json
import logging
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from openai import OpenAI

# =============================================================================
# 0. 配置区域：模型列表及 API 映射
# =============================================================================

# 请在下方配置每个模型对应的 API 参数
# provider 可选: "ali" | "zhipu" | "closeai" | "nvidia"
MODEL_CONFIGS = [
    {"name": "deepseek-v3.1",      "api_key": "REDACTED_API_KEY", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",       "provider": "ali"},
    {"name": "qwen3-14b",          "api_key": "REDACTED_API_KEY", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",       "provider": "ali"},
    {"name": "qwen3-32b",          "api_key": "REDACTED_API_KEY", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",       "provider": "ali"},
    {"name": "qwen3-max",          "api_key": "REDACTED_API_KEY", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",       "provider": "ali"},
    #跑得太慢 {"name": "glm-4.5-flash",       "api_key": "5fa0b194a42f56e2872cede596275143.7DU2zLrk6thDrf3u", "base_url": "https://open.bigmodel.cn/api/paas/v4",                    "provider": "zhipu"},
    #版本不对 {"name": "claude-haiku-4-5",   "api_key": "REDACTED_API_KEY", "base_url": "https://api.openai-proxy.org/v1",                         "provider": "closeai"},
    {"name": "gemini-2.5-flash",   "api_key": "REDACTED_API_KEY", "base_url": "https://api.openai-proxy.org/v1",                         "provider": "closeai"},
    {"name": "gpt-5-mini",          "api_key": "REDACTED_API_KEY", "base_url": "https://api.openai-proxy.org/v1",                         "provider": "closeai"}
    #模型已下架 {"name": "llama-4-scout",      "api_key": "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", "base_url": "https://integrate.api.nvidia.com/v1", "provider": "nvidia"},
 ]

# 其他可调参数
INPUT_FILE = Path(__file__).parent.parent / "KG_source.json"
OUTPUT_DIR = Path(__file__).parent / "results"
TOP_N_DOCS = 10                # 选取最长的 N 个文档
MAX_WORKERS = len(MODEL_CONFIGS)  # 每个模型一个线程
TEMPERATURE = 0.1
TIMEOUT = 120
CLEAR_CHECKPOINT = False        # True 则清空所有历史进度重新跑


# =============================================================================
# 1. 日志配置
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

log_file_path = Path(__file__).parent / "multi_model_extraction.log"
file_handler = logging.FileHandler(log_file_path, encoding="utf-8", mode="w")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
logger.addHandler(file_handler)

logger.info(f"日志初始化完成。详细日志写入: {log_file_path}")


# =============================================================================
# 2. 增量保存 / 断点续传（按模型隔离）
# =============================================================================

class ModelCheckpointManager:
    """每个模型独立的 checkpoint 管理。"""

    def __init__(self, model_name: str, output_dir: Path):
        safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", model_name)
        self.model_dir = output_dir / safe_name
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.model_dir / "checkpoint.jsonl"
        self.progress_path = self.model_dir / "progress.json"
        self._processed_ids: Set[str] = set()
        self._load_progress()

    def _load_progress(self):
        if self.progress_path.exists():
            try:
                with open(self.progress_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._processed_ids = set(data.get("processed_ids", []))
                logger.info(f"[{self.model_dir.name}] 加载进度: {len(self._processed_ids)} 条已处理")
            except Exception as e:
                logger.warning(f"[{self.model_dir.name}] 加载进度失败: {e}")
                self._processed_ids = set()
        else:
            logger.info(f"[{self.model_dir.name}] 无历史进度")

    def is_processed(self, source_id: str) -> bool:
        return source_id in self._processed_ids

    def append_checkpoint(self, triples: List[Dict[str, str]]):
        if not triples:
            return
        try:
            with open(self.checkpoint_path, "a", encoding="utf-8") as f:
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"[{self.model_dir.name}] 追加 checkpoint 失败: {e}")

    def flush(self, source_id: str):
        self._processed_ids.add(source_id)
        try:
            with open(self.progress_path, "w", encoding="utf-8") as f:
                json.dump({"processed_ids": sorted(self._processed_ids)}, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"[{self.model_dir.name}] 保存进度失败: {e}")

    def merge_to_jsonl(self, final_path: str) -> List[Dict[str, Any]]:
        all_triples = []
        if self.checkpoint_path.exists():
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            all_triples.append(json.loads(line))
            except Exception as e:
                logger.error(f"[{self.model_dir.name}] 读取 checkpoint 失败: {e}")
        Path(final_path).parent.mkdir(parents=True, exist_ok=True)
        with open(final_path, "w", encoding="utf-8") as f:
            for t in all_triples:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        return all_triples

    def clear(self):
        self._processed_ids.clear()
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()
        if self.progress_path.exists():
            self.progress_path.unlink()
        logger.info(f"[{self.model_dir.name}] 已清空历史进度")


# =============================================================================
# 3. 提示词（完全复用主模块代码，无改动）
# =============================================================================

def get_relation_extraction_prompt(text_content: str, topic: str = "astronomy") -> List[Dict[str, str]]:
    """生成关系抽取的提示词 (完全复用主模块)"""
    system_prompt = (
        "You are an expert in extracting relationships between astronomical entities. "
        "Your task is to identify relationships that connect two distinct entities. "
        "Do NOT extract attributes, properties, or events. Respond ONLY with the requested JSON object."
    )
    user_prompt = f"""
    Task: Extract fundamental relationships between distinct astronomical entities from the given text.
    topic: {topic}

    **Text:** {text_content}

    **Instructions:**
    1.  **Extract Entity-to-Entity Relationships Only:** The subject and object of a relationship must both be distinct entities.
    2.  **Strict Definition of an Entity:** An entity must be a specific, named astronomical object, spacecraft, or instrument.
        *   **Valid Entity Types:** Planets (e.g., Jupiter), Moons (e.g., Titan), Stars (e.g., Proxima Centauri), Galaxies (e.g., Andromeda Galaxy), Spacecraft (e.g., Voyager 1), Instruments (e.g., NIRCam).
        *   **Invalid as Entities:** Do NOT extract abstract concepts, regions, paths, or properties like 'orbit', 'atmosphere', 'heliopause', 'halfway point'. These describe an entity but are not entities themselves.
        *   *Handling Context:* If the text mentions "Jupiter's orbit", extract "Jupiter" as the entity, but capture the "orbit" context in the relationship attributes.
    3.  **Normalize Entity Names:** Always extract the simplest, most common name for an entity, removing descriptive text.
        *   Example: From "the powerful Near-Infrared Camera (NIRCam)", extract the entity "NIRCam".
        *   Example: When the text mentions "the atmosphere of Venus", the core entity is "Venus".
    4.  **Use Specific Names (Co-reference Resolution):** If the text mentions a specific name (e.g., "James Webb Space Telescope") and later uses a general term (e.g., "the telescope"), always use the specific, proper name in your extracted relationships.
    5.  **Extract Fundamental & Comparative Relationships:** 
        *   Identify structural connections (e.g., "orbits", "has_component").
        *   Identify **comparative relationships** (e.g., "larger_than", "similar_to", "compared_to").
        *   The predicate should be as specific as possible (e.g., prefer "spatially_exceeds" over "compared_to" if applicable).
    6.  **Do NOT extract internal attributes (Node Properties).**
        *   Invalid: "Earth has_diameter 12,742 km" (This is a property of Earth).
        *   **Valid:** "Betelgeuse is larger_than Jupiter" (This is a relationship between two entities).
    7.  **Do NOT extract events or temporal occurrences.** Focus only on stable, persistent relationships or significant scientific comparisons.
    8.  **Include a confidence score (0.0-1.0) for each relationship.**

    **Relation Qualifiers (CRITICAL):** 
    For each relation, you **MUST** use the "attributes" object to capture context. This is vital for comparative relationships.
    *   **comparison_dimension**: What is being compared? (e.g., "radius", "mass", "distance").
    *   **context**: Specific context of the entity (e.g., "orbit of", "atmosphere of").
    *   **value_subject**: The value associated with the subject (e.g., "1.2-8.9 AU").
    *   **value_object**: The value associated with the object (e.g., "5.5 AU").
    *   **condition**: Any assumptions (e.g., "assuming placement at Solar System center").
    *   **time_frame**: If the relationship is specific to a time period.

    **JSON Output Format:**
    {{
    "is_relevant": boolean,
    "relations": [
        {{
        "subject": "string",
        "predicate": "string",
        "object": "string",
        "confidence": float,
        "attributes": {{}}
        }}
    ]
    }}
    """
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def get_event_extraction_prompt(text_content: str, entity_name: str = None) -> List[Dict[str, str]]:
    """生成事件抽取的提示词 (完全复用主模块)"""
    system_prompt = (
        "You are an expert in extracting astronomical events from text. "
        "Your task is to identify events related to astronomical entities. "
        "Focus on temporal occurrences, changes, and actions. "
        "Do NOT extract attributes or stable relationships. Respond ONLY with the requested JSON object."
    )
    entity_focus = f"Focus on events related to {entity_name}." if entity_name else "Extract all events mentioned in the text."
    user_prompt = f"""
    Task: Extract astronomical events from the given text. {entity_focus}

    **Text:** {text_content}

    **Instructions:**
    1.  **Extract Events Only:** Events are temporal occurrences, changes, or actions that happen at a specific time or over a period.
        * Events have a beginning and end, unlike permanent attributes or stable relationships.
        * Events involve change, action, or occurrence.
    
    2.  **Event Structure:**
        * **event_type:** A descriptive name for the event category (e.g., "Dimming", "Explosion", "Discovery", "Measurement")
        * **anchor_entity:** The main astronomical entity involved in the event
        * **arguments:** Key details about the event, including:
            * **participant:** Entities involved in the event
            * **time/time_frame/start_time/end_time:** When the event occurred
            * **location:** Where the event occurred (if applicable)
            * **result:** Outcome or effect of the event
            * **instrument:** Tool or method used (if applicable)
            * Other relevant roles specific to the event type
    
    3.  **Distinguish from Attributes:**
        * Attributes are permanent or semi-permanent properties (e.g., mass, diameter, composition)
        * Events are occurrences that happen at specific times (e.g., dimming, explosion, discovery)
        * If something happened at a specific time or represents a change, it's likely an event
    
    4.  **Distinguish from Relationships:**
        * Relationships describe stable connections between entities (e.g., "orbits", "belongs to")
        * Events describe things that happen (e.g., "dimmed", "exploded", "was discovered")
    
    5.  **Include a confidence score (0.0-1.0) for each event.**

    **Examples of Valid Events:**
    - "Betelgeuse dimmed significantly between October 2019 and February 2020" (Event: Dimming)
    - "The first measurement of Betelgeuse's angular size was made in 1920" (Event: Measurement)
    - "Voyager 1 crossed the heliopause in 2012" (Event: Boundary Crossing)

    **Examples of Invalid Events (these are attributes or relationships, not events):**
    - "Betelgeuse is a red supergiant star" (This is an attribute/classification)
    - "Mars orbits the Sun" (This is a stable relationship)
    - "Jupiter has 79 known moons" (This is an attribute/property)

    **JSON Output Format:**
    {{
    "is_relevant": boolean,
    "events": [
        {{
        "event_type": "string",
        "anchor_entity": "string",
        "arguments": [
            {{
            "role": "string",
            "value": "string"
            }}
        ],
        "confidence": float
        }}
    ]
    }}
    """
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


def get_multi_entity_attribute_extraction_prompt(text_content: str) -> List[Dict[str, str]]:
    """生成多实体属性抽取的提示词 (完全复用主模块)"""
    system_prompt = (
        "You are an expert in extracting astronomical entity attributes. "
        "Your task is to identify ALL entities mentioned in the text and extract their specific attributes (properties). "
        "Extract attributes for every entity that is directly described in the text. "
        "Respond ONLY with the requested JSON object."
    )
    user_prompt = f"""
    Task: You are a forensic data analyst. Your single task is to extract static, intrinsic attributes of entities with extreme precision. Your guiding principle is: if there is any ambiguity, do not extract. It is better to return an empty result than an incorrect one.
    **Text:** {text_content}
    
    **Instructions:**
    1.  **The "Fact Sheet" Principle:** An attribute must be a stable, factual property you would find on a specification sheet or in an encyclopedia (e.g., `cost`, `location`, `mass`). It describes what the entity **IS**, not what it **DOES**.

    2.  **The Rule of Direct Association (CRITICAL):**
        *   An attribute must be **unambiguously and directly linked** to its entity within the same sentence or clause.
        *   **Do not infer attributes from proximity.** Just because a location is mentioned near an entity's name does not mean it belongs to that entity.
        *   **Verification Test:** Can you draw a direct grammatical line from the attribute to the entity?
        *   **Generic Example:** In the sentence, "The project, managed by Acme Inc., used a server located in Virginia," the location "Virginia" belongs to the "server," NOT to "Acme Inc." Extracting Virginia as Acme Inc.'s location would be a critical error.

    3.  **Forbidden Information (Strictly Enforced):**
        *   You **MUST NOT** extract roles, functions, actions, responsibilities, or relationships.
        *   **FORBIDDEN:** `principal investigator`, `lead on the team` (Roles).
        *   **FORBIDDEN:** `spacecraft construction`, `planning adjustments` (Actions/Functions).
        *   **FORBIDDEN:** `built by`, `affiliated with`, `provides data` (Relationships).

    4.  **Entity Identification:**
        *   Identify specific, named entities (organizations, locations, projects).
        *   Do not treat general activities (e.g., "data analysis") as entities.

    5.  **Group Attribution:**
        *   If a value (like a cost) applies to an overarching project, assign it to that project, not its individual components.

    6.  **Output Requirements:**
        *   The final output must be sparse and contain only attributes that are verifiably correct according to the rules above.
        *   Provide a confidence score (0.0-1.0).
        *   Use the specified JSON format.
    **JSON Output Format Example (Generic):**
    ```json
    {{
    "entities": [
        {{
        "entity_name": "Webb Telescope",
        "attributes": [
            {{
            "attribute": "primary_mirror_diameter",
            "value": "6.5 meters",
            "confidence": 1.0
            }}
        ]
        }}
    ]
    }}
    ```
    """
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]


# =============================================================================
# 4. 解析函数（完全复用主模块）
# =============================================================================

def parse_relation_response(response_text: str) -> Optional[List[Dict[str, Any]]]:
    try:
        match = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            json_str = response_text
        data = json.loads(json_str)
        if not data.get("is_relevant"):
            return []
        relations = data.get("relations", [])
        if not isinstance(relations, list):
            logger.warning(f"Relations response is not a list: {response_text[:200]}")
            return None
        validated = []
        for rel in relations:
            if all(k in rel for k in ["subject", "predicate", "object", "confidence"]):
                if "attributes" not in rel or not isinstance(rel.get("attributes"), dict):
                    rel["attributes"] = {}
                validated.append(rel)
        return validated
    except (json.JSONDecodeError, AttributeError) as e:
        logger.error(f"Failed to parse relation response. Error: {e}. Response: {response_text[:300]}")
        return None


def parse_event_response(response_text: str) -> Optional[List[Dict[str, Any]]]:
    """解析事件抽取响应 (完全复用主模块)"""
    try:
        match = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            json_str = response_text
        data = json.loads(json_str)
        if not data.get("is_relevant"):
            return []
        events = data.get("events", [])
        if not isinstance(events, list):
            logger.warning(f"Events response is not a list: {response_text[:200]}")
            return None
        validated = []
        for event in events:
            if all(k in event for k in ["event_type", "anchor_entity", "arguments", "confidence"]):
                validated.append(event)
        return validated
    except (json.JSONDecodeError, AttributeError) as e:
        logger.error(f"Failed to parse event response. Error: {e}. Response: {response_text[:300]}")
        return None


def parse_multi_entity_attribute_response(response_text: str) -> Optional[List[Dict[str, Any]]]:
    try:
        match = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            json_str = response_text
        data = json.loads(json_str)
        entities = data.get("entities", [])
        if not isinstance(entities, list):
            logger.warning(f"Entities response is not a list: {response_text[:200]}")
            return None
        validated = []
        for entity_data in entities:
            if not isinstance(entity_data, dict) or "entity_name" not in entity_data:
                continue
            entity_name = entity_data["entity_name"]
            if isinstance(entity_name, dict):
                if "entity_name" in entity_name:
                    entity_name = entity_name["entity_name"]
                else:
                    continue
            elif not isinstance(entity_name, str):
                continue
            attributes = entity_data.get("attributes", [])
            if not isinstance(attributes, list):
                continue
            validated_attrs = []
            for attr in attributes:
                if all(k in attr for k in ["attribute", "value", "confidence"]):
                    validated_attrs.append(attr)
            if validated_attrs:
                validated.append({"entity_name": entity_name, "attributes": validated_attrs})
        return validated
    except (json.JSONDecodeError, AttributeError) as e:
        logger.error(f"Failed to parse attribute response. Error: {e}. Response: {response_text[:300]}")
        return None


# =============================================================================
# 5. LLM 客户端
# =============================================================================

class SimpleLLMClient:
    def __init__(self, api_key: str, base_url: str, model: str, provider: str):
        self.model = model
        self.provider = provider
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        logger.info(f"[LLM] 初始化: model={model}, provider={provider}")

    def request(self, messages: List[Dict[str, str]], temperature: float = 0.1, timeout: float = 120) -> str:
        kwargs = {"model": self.model, "messages": messages, "stream": False}
        if self.provider not in ("closeai",):
            kwargs["temperature"] = temperature
        if self.provider in ("ali", "openai", "deepseek"):
            kwargs["extra_body"] = {"enable_thinking": False}
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content


# =============================================================================
# 6. 扁平化
# =============================================================================

def flatten_results(source_id: str, relations, attributes, events) -> List[Dict[str, str]]:
    triples = []
    if relations:
        for rel in relations:
            triples.append({
                "subject": str(rel.get("subject", "")).strip(),
                "predicate": str(rel.get("predicate", "")).strip(),
                "object": str(rel.get("object", "")).strip(),
                "source_id": source_id
            })
    if attributes:
        for entity_data in attributes:
            entity = str(entity_data.get("entity_name", "")).strip()
            for attr in entity_data.get("attributes", []):
                triples.append({
                    "subject": entity,
                    "predicate": str(attr.get("attribute", "")).strip(),
                    "object": str(attr.get("value", "")).strip(),
                    "source_id": source_id
                })
    if events:
        for evt in events:
            args = evt.get("arguments", [])
            arg_str = "; ".join(f"{a.get('role', '')}: {a.get('value', '')}" for a in args) if args else ""
            triples.append({
                "subject": str(evt.get("anchor_entity", "")).strip(),
                "predicate": str(evt.get("event_type", "")).strip(),
                "object": arg_str,
                "source_id": source_id
            })
    return [t for t in triples if t["subject"] and t["predicate"] and t["object"]]


# =============================================================================
# 7. 单模型处理逻辑
# =============================================================================

def extract_one_doc(text: str, source_id: str, llm: SimpleLLMClient, temperature: float, timeout: float) -> List[Dict[str, str]]:
    """对单条文档执行关系+属性+事件抽取（与主模块完全一致）。"""
    relations = None
    attributes = None
    events = None

    try:
        resp = llm.request(get_relation_extraction_prompt(text), temperature, timeout)
        relations = parse_relation_response(resp)
    except Exception as e:
        logger.error(f"[source_id={source_id}] 关系抽取失败: {e}")

    try:
        resp = llm.request(get_multi_entity_attribute_extraction_prompt(text), temperature, timeout)
        attributes = parse_multi_entity_attribute_response(resp)
    except Exception as e:
        logger.error(f"[source_id={source_id}] 属性抽取失败: {e}")

    try:
        resp = llm.request(get_event_extraction_prompt(text), temperature, timeout)
        events = parse_event_response(resp)
    except Exception as e:
        logger.error(f"[source_id={source_id}] 事件抽取失败: {e}")

    return flatten_results(source_id, relations, attributes, events)


def process_model(model_cfg: Dict[str, str], documents: List[Dict[str, Any]], output_dir: Path,
                  temperature: float, timeout: float, clear_checkpoint: bool) -> Dict[str, Any]:
    """处理单个模型的全部文档。在线程中运行。"""
    model_name = model_cfg["name"]
    logger.info(f"【线程启动】模型: {model_name}")

    ckpt = ModelCheckpointManager(model_name, output_dir)
    if clear_checkpoint:
        ckpt.clear()

    llm = SimpleLLMClient(
        api_key=model_cfg["api_key"],
        base_url=model_cfg["base_url"],
        model=model_name,
        provider=model_cfg["provider"]
    )

    total_new = 0
    total_triples = 0
    start_time = time.time()

    for i, doc in enumerate(documents, start=1):
        source_id = str(doc.get("source_id", ""))
        text = doc.get("text", "")

        if ckpt.is_processed(source_id):
            logger.info(f"[{model_name}] [{i}/{len(documents)}] source_id={source_id} 已处理，跳过")
            continue

        if not text.strip():
            ckpt.flush(source_id)
            continue

        doc_start = time.time()
        triples = extract_one_doc(text, source_id, llm, temperature, timeout)
        elapsed = time.time() - doc_start

        ckpt.append_checkpoint(triples)
        ckpt.flush(source_id)

        total_new += len(triples)
        logger.info(f"[{model_name}] [{i}/{len(documents)}] source_id={source_id} | 耗时={elapsed:.2f}s | 抽取={len(triples)} 条")

    # 合并输出
    final_jsonl_path = str(output_dir / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', model_name)}_triples.jsonl")
    all_triples = ckpt.merge_to_jsonl(final_jsonl_path)
    total_elapsed = time.time() - start_time

    logger.info(f"【线程完成】模型: {model_name} | 总耗时={total_elapsed:.2f}s | 总三元组={len(all_triples)}")
    return {"model": model_name, "total_triples": len(all_triples), "path": final_jsonl_path}


# =============================================================================
# 8. 主流程
# =============================================================================

def run_multi_model_extraction():
    logger.info("=" * 60)
    logger.info("多模型对比抽取任务启动")
    logger.info("=" * 60)
    logger.info(f"输入语料: {INPUT_FILE}")
    logger.info(f"输出目录: {OUTPUT_DIR}")
    logger.info(f"选取文档数: {TOP_N_DOCS}")
    logger.info(f"模型数量: {len(MODEL_CONFIGS)}")
    logger.info(f"并发线程: {MAX_WORKERS}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 加载语料库并选取最长的 N 个
    logger.info("加载语料库...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    corpus = [item for item in corpus if item.get("text", "").strip()]
    corpus_sorted = sorted(corpus, key=lambda x: len(x.get("text", "")), reverse=True)
    selected_docs = corpus_sorted[:TOP_N_DOCS]

    logger.info(f"选取的 {TOP_N_DOCS} 个最长文档:")
    for doc in selected_docs:
        logger.info(f"  source_id={doc['source_id']}, 长度={len(doc['text'])} chars")

    # 保存选取的文档列表供参考
    docs_meta_path = OUTPUT_DIR / "selected_documents.json"
    with open(docs_meta_path, "w", encoding="utf-8") as f:
        json.dump([{"source_id": d["source_id"], "length": len(d["text"])} for d in selected_docs], f, ensure_ascii=False, indent=2)
    logger.info(f"文档元信息已保存: {docs_meta_path}")

    # 多线程并发执行
    overall_start = time.time()
    results = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_model = {
            executor.submit(
                process_model, cfg, selected_docs, OUTPUT_DIR, TEMPERATURE, TIMEOUT, CLEAR_CHECKPOINT
            ): cfg["name"] for cfg in MODEL_CONFIGS
        }

        for future in as_completed(future_to_model):
            model_name = future_to_model[future]
            try:
                res = future.result()
                results.append(res)
                logger.info(f"模型 {model_name} 完成: {res['total_triples']} 条三元组")
            except Exception as e:
                logger.error(f"模型 {model_name} 执行失败: {e}")

    overall_elapsed = time.time() - overall_start

    # 汇总输出
    logger.info("=" * 60)
    logger.info("所有模型抽取完成")
    logger.info("=" * 60)
    logger.info(f"总耗时: {overall_elapsed:.2f}s")
    for r in results:
        logger.info(f"  {r['model']}: {r['total_triples']} 条三元组 -> {r['path']}")
    logger.info("=" * 60)

    # 控制台打印汇总表
    print("\n" + "=" * 60)
    print("多模型抽取结果汇总")
    print("=" * 60)
    print(f"{'模型':<25} {'三元组数':>10} {'输出文件'}")
    print("-" * 60)
    for r in results:
        print(f"{r['model']:<25} {r['total_triples']:>10}  {r['path']}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_multi_model_extraction()
