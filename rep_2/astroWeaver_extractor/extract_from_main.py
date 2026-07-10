#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 astroWeaver 主模块源代码的精确三元组抽取脚本。
提示词与解析逻辑完全复用 weaver/core/extraction_architecture.py 与 weaver/core/extraction.py，
不做任何改动，仅将结果扁平化为统一三元组格式。

支持增量保存与断点续传：
    - progress.json        : 记录已处理的 source_id
    - checkpoint.jsonl     : 逐条追加写入的三元组中间结果
    - 启动时自动加载进度，跳过已处理数据
    - 完成后自动合并 checkpoint 为最终 JSON

扁平化输出格式：
    {"subject": "...", "predicate": "...", "object": "...", "source_id": "..."}

可选抽取类型（通过 enable_* 开关控制）：
    - 关系抽取 (relation)  ：get_relation_extraction_prompt / parse_relation_response
    - 属性抽取 (attribute)  ：get_multi_entity_attribute_extraction_prompt / parse_multi_entity_attribute_response
    - 事件抽取 (event)      ：get_event_extraction_prompt / parse_event_response
"""

import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from openai import OpenAI

# =============================================================================
# 日志配置：同时输出到控制台和文件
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

log_file_path = Path(__file__).parent / "extraction.log"
file_handler = logging.FileHandler(log_file_path, encoding="utf-8", mode="w")
file_handler.setLevel(logging.DEBUG)
file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
logger.addHandler(file_handler)

logger.info(f"日志初始化完成。详细日志写入: {log_file_path}")


# =============================================================================
# 增量保存 / 断点续传工具
# =============================================================================

class CheckpointManager:
    """
    管理增量保存与断点续传。
    - progress_file: JSON，记录已处理的 source_id 集合
    - checkpoint_file: JSONL，每处理完一条语料就追加写入其三元组
    """

    def __init__(self, output_dir: Path, checkpoint_name: str = "checkpoint.jsonl", progress_name: str = "progress.json"):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.output_dir / checkpoint_name
        self.progress_path = self.output_dir / progress_name
        self._processed_ids: Set[str] = set()
        self._load_progress()

    def _load_progress(self):
        """加载已处理的 source_id。"""
        if self.progress_path.exists():
            try:
                with open(self.progress_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._processed_ids = set(data.get("processed_ids", []))
                logger.info(f"[Checkpoint] 加载已有进度: {len(self._processed_ids)} 条已处理")
            except Exception as e:
                logger.warning(f"[Checkpoint] 加载进度文件失败: {e}，视为无进度")
                self._processed_ids = set()
        else:
            logger.info("[Checkpoint] 无历史进度，全新启动")

    def is_processed(self, source_id: str) -> bool:
        return source_id in self._processed_ids

    def mark_processed(self, source_id: str):
        self._processed_ids.add(source_id)

    def save_progress(self):
        """保存进度到 progress.json。"""
        try:
            with open(self.progress_path, "w", encoding="utf-8") as f:
                json.dump({"processed_ids": sorted(self._processed_ids)}, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"[Checkpoint] 保存进度失败: {e}")

    def append_checkpoint(self, triples: List[Dict[str, str]]):
        """将三元组追加写入 checkpoint.jsonl。"""
        if not triples:
            return
        try:
            with open(self.checkpoint_path, "a", encoding="utf-8") as f:
                for t in triples:
                    f.write(json.dumps(t, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"[Checkpoint] 追加 checkpoint 失败: {e}")

    def flush(self, source_id: str):
        """标记完成并立即保存进度。"""
        self.mark_processed(source_id)
        self.save_progress()

    def merge_to_jsonl(self, final_output_path: str):
        """将 checkpoint.jsonl 合并为最终 JSONL 文件。"""
        all_triples = []
        if self.checkpoint_path.exists():
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            all_triples.append(json.loads(line))
                logger.info(f"[Checkpoint] 从 checkpoint 读取 {len(all_triples)} 条三元组")
            except Exception as e:
                logger.error(f"[Checkpoint] 读取 checkpoint 失败: {e}")

        Path(final_output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(final_output_path, "w", encoding="utf-8") as f:
            for t in all_triples:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        logger.info(f"[Checkpoint] 已合并为最终文件: {final_output_path}")
        return all_triples

    def clear(self):
        """清空所有进度和 checkpoint（重新跑时使用）。"""
        self._processed_ids.clear()
        if self.checkpoint_path.exists():
            self.checkpoint_path.unlink()
        if self.progress_path.exists():
            self.progress_path.unlink()
        logger.info("[Checkpoint] 已清空所有历史进度")


# =============================================================================
# 以下提示词与解析函数完全照搬主模块代码，不做任何改动
# 来源: weaver/core/extraction_architecture.py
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


# =============================================================================
# 解析函数 (完全照搬主模块)
# 来源: weaver/core/extraction_architecture.py
# =============================================================================

def parse_relation_response(response_text: str) -> Optional[List[Dict[str, Any]]]:
    """解析关系抽取响应 (完全复用主模块)"""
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


def parse_multi_entity_attribute_response(response_text: str) -> Optional[List[Dict[str, Any]]]:
    """解析多实体属性抽取响应 (完全复用主模块)"""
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


# =============================================================================
# LLM 客户端 (简化版)
# =============================================================================

class SimpleLLMClient:
    def __init__(self, api_key: str, base_url: str, model: str, provider: str = "ali"):
        self.model = model
        self.provider = provider
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        logger.info(f"[LLM] provider={provider}, model={model}, url={base_url}")

    async def request(self, messages: List[Dict[str, str]], temperature: float = 0.1, timeout: float = 120) -> str:
        loop = asyncio.get_event_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(None, self._sync_request, messages, temperature),
            timeout=timeout
        )

    def _sync_request(self, messages: List[Dict[str, str]], temperature: float) -> str:
        kwargs = {"model": self.model, "messages": messages, "stream": False}
        if self.provider not in ("closeai",):
            kwargs["temperature"] = temperature
        if self.provider in ("ali", "openai", "deepseek"):
            kwargs["extra_body"] = {"enable_thinking": False}
        response = self.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content


# =============================================================================
# 扁平化与输出
# =============================================================================

def flatten_results(
    source_id: str,
    relations: Optional[List[Dict]],
    attributes: Optional[List[Dict]],
    events: Optional[List[Dict]]
) -> List[Dict[str, str]]:
    """将三种抽取结果统一扁平化为目标三元组格式。"""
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
# 核心抽取流程（含增量保存）
# =============================================================================

async def process_item(
    item: Dict[str, Any],
    llm: SimpleLLMClient,
    semaphore: asyncio.Semaphore,
    ckpt: CheckpointManager,
    enable_relation: bool,
    enable_attribute: bool,
    enable_event: bool,
    temperature: float,
    timeout: float,
    index: int,
    total: int
) -> int:
    """
    对单条语料进行三元组抽取，结果立即写入 checkpoint。
    返回该条产生的三元组数量。
    """
    source_id = str(item.get("source_id", ""))
    text = item.get("text", "")

    # 断点续传：跳过已处理
    if ckpt.is_processed(source_id):
        logger.info(f"[{index}/{total}] source_id={source_id} 已处理，跳过")
        return 0

    if not text.strip():
        logger.debug(f"[{index}/{total}] source_id={source_id} 文本为空，跳过")
        ckpt.flush(source_id)
        return 0

    logger.info(f"[{index}/{total}] 开始处理 source_id={source_id} ...")
    start_time = time.time()

    async with semaphore:
        relations = None
        attributes = None
        events = None
        rel_count = 0
        attr_count = 0
        evt_count = 0

        if enable_relation:
            try:
                logger.debug(f"[{index}/{total}] source_id={source_id} → 调用关系抽取")
                resp = await llm.request(get_relation_extraction_prompt(text), temperature, timeout)
                relations = parse_relation_response(resp)
                rel_count = len(relations) if relations else 0
                logger.debug(f"[{index}/{total}] source_id={source_id} ← 关系抽取完成，获得 {rel_count} 条")
            except Exception as e:
                logger.error(f"[{index}/{total}] source_id={source_id} 关系抽取失败: {e}")

        if enable_attribute:
            try:
                logger.debug(f"[{index}/{total}] source_id={source_id} → 调用属性抽取")
                resp = await llm.request(get_multi_entity_attribute_extraction_prompt(text), temperature, timeout)
                attributes = parse_multi_entity_attribute_response(resp)
                if attributes:
                    attr_count = sum(len(ent.get("attributes", [])) for ent in attributes)
                logger.debug(f"[{index}/{total}] source_id={source_id} ← 属性抽取完成，获得 {attr_count} 条")
            except Exception as e:
                logger.error(f"[{index}/{total}] source_id={source_id} 属性抽取失败: {e}")

        if enable_event:
            try:
                logger.debug(f"[{index}/{total}] source_id={source_id} → 调用事件抽取")
                resp = await llm.request(get_event_extraction_prompt(text), temperature, timeout)
                events = parse_event_response(resp)
                evt_count = len(events) if events else 0
                logger.debug(f"[{index}/{total}] source_id={source_id} ← 事件抽取完成，获得 {evt_count} 条")
            except Exception as e:
                logger.error(f"[{index}/{total}] source_id={source_id} 事件抽取失败: {e}")

        result = flatten_results(source_id, relations, attributes, events)
        elapsed = time.time() - start_time

        # 立即追加到 checkpoint
        ckpt.append_checkpoint(result)
        ckpt.flush(source_id)

        logger.info(
            f"[{index}/{total}] source_id={source_id} 处理完成 | "
            f"耗时={elapsed:.2f}s | 关系={rel_count} | 属性={attr_count} | 事件={evt_count} | "
            f"扁平化后={len(result)} 条三元组"
        )
        return len(result)


async def run_extraction(
    input_path: str,
    output_path: str,
    *,
    api_key: str = "REDACTED_API_KEY",
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    model: str = "deepseek-v3.1",
    provider: str = "ali",
    max_concurrent: int = 5,
    enable_relation: bool = True,
    enable_attribute: bool = True,
    enable_event: bool = False,
    temperature: float = 0.1,
    timeout: float = 120,
    limit: Optional[int] = None,
    clear_checkpoint: bool = False
) -> List[Dict[str, str]]:
    """
    启动抽取。支持断点续传与增量保存。

    可选参数:
        input_path       : 输入 JSON 语料库路径 (默认: KG_source.json)
        output_path      : 输出三元组文件路径 (默认: extracted_triples.json)
        api_key          : LLM API 密钥
        base_url         : LLM API 基础 URL
        model            : 模型名称 (如 deepseek-v3.1, GLM-4.5-Flash)
        provider         : 提供商 (ali / zhipu / nvidia / closeai)
        max_concurrent   : 最大并发请求数 (默认 5)
        enable_relation  : 是否启用关系抽取 (默认 True)
        enable_attribute : 是否启用属性抽取 (默认 True)
        enable_event     : 是否启用事件抽取 (默认 False)
        temperature      : LLM 采样温度 (默认 0.1)
        timeout          : 单次请求超时秒数 (默认 120)
        limit            : 仅处理前 N 条数据用于测试 (默认 None 表示全部)
        clear_checkpoint : 是否清空历史进度重新跑 (默认 False)
    """
    logger.info("=" * 50)
    logger.info("抽取任务启动")
    logger.info("=" * 50)
    logger.info(f"输入文件: {input_path}")
    logger.info(f"输出文件: {output_path}")
    logger.info(f"模型: {provider} / {model}")
    logger.info(f"启用模块: relation={enable_relation}, attribute={enable_attribute}, event={enable_event}")
    logger.info(f"并发数: {max_concurrent}, 温度: {temperature}, 超时: {timeout}s")

    # 初始化 checkpoint 管理器
    output_dir = Path(output_path).parent
    ckpt = CheckpointManager(output_dir)
    if clear_checkpoint:
        ckpt.clear()

    logger.info(f"加载语料库: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        corpus = json.load(f)

    if not isinstance(corpus, list):
        raise ValueError("Corpus must be a JSON list.")

    if limit is not None:
        corpus = corpus[:limit]
        logger.info(f"[测试模式] 仅处理前 {limit} 条数据")

    total = len(corpus)
    logger.info(f"总数据量: {total} 条")

    # 过滤已处理的数据
    pending = [item for item in corpus if not ckpt.is_processed(str(item.get("source_id", "")))]
    skipped = total - len(pending)
    if skipped > 0:
        logger.info(f"断点续传: 跳过已处理 {skipped} 条，待处理 {len(pending)} 条")

    if not pending:
        logger.info("所有数据已处理完毕，直接合并输出")
        all_triples = ckpt.merge_to_jsonl(output_path)
        print("\n========== 前10条预览 ==========")
        for t in all_triples[:10]:
            print(json.dumps(t, ensure_ascii=False))
        print("================================\n")
        return all_triples

    llm = SimpleLLMClient(api_key=api_key, base_url=base_url, model=model, provider=provider)
    semaphore = asyncio.Semaphore(max_concurrent)

    tasks = [
        process_item(
            item, llm, semaphore, ckpt,
            enable_relation, enable_attribute, enable_event,
            temperature, timeout,
            index=i + 1, total=len(pending)
        )
        for i, item in enumerate(pending)
    ]

    overall_start = time.time()
    counts = await asyncio.gather(*tasks)
    overall_elapsed = time.time() - overall_start

    total_extracted = sum(counts)

    # 合并为最终 JSONL
    all_triples = ckpt.merge_to_jsonl(output_path)

    logger.info("=" * 50)
    logger.info("抽取任务完成")
    logger.info("=" * 50)
    logger.info(f"本次处理: {len(pending)} 条")
    logger.info(f"本次耗时: {overall_elapsed:.2f}s")
    logger.info(f"平均每条耗时: {overall_elapsed / len(pending):.2f}s" if pending else "N/A")
    logger.info(f"本次抽取三元组: {total_extracted} 条")
    logger.info(f"累计总三元组: {len(all_triples)} 条")
    logger.info(f"结果已保存: {output_path}")
    logger.info(f"详细日志: {log_file_path}")
    logger.info(f"进度文件: {ckpt.progress_path}")
    logger.info(f"中间文件: {ckpt.checkpoint_path}")
    logger.info("=" * 50)

    print("\n========== 前10条预览 ==========")
    for t in all_triples[:10]:
        print(json.dumps(t, ensure_ascii=False))
    print("================================\n")
    return all_triples


def main():
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    # =========================================
    # 在这里修改启动参数
    # =========================================
    asyncio.run(run_extraction(
        input_path="KG_source.json",
        output_path="extracted_triples.jsonl",
        api_key="REDACTED_API_KEY",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        model="deepseek-v3.1",
        provider="ali",
        max_concurrent=5,
        enable_relation=True,
        enable_attribute=True,
        enable_event=True,
        temperature=0.1,
        timeout=120,
        limit=None,           # 设为 5 可快速测试前5条
        clear_checkpoint=True, # 设为 True 清空历史进度重新跑
    ))


if __name__ == "__main__":
    main()
