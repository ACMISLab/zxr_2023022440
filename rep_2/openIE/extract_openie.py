#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于 Stanford CoreNLP OpenIE 的三元组抽取脚本。

原理：
    利用 Stanford CoreNLP 的 OpenIE（Open Information Extraction）annotator，
    基于句法分析（tokenize → ssplit → pos → depparse → natlog → openie）
    自动从文本中抽取 (subject, relation, object) 三元组，无需预定义关系模板。

支持增量保存与断点续传：
    - progress.json        : 记录已处理的 source_id
    - checkpoint.jsonl     : 逐条追加写入的三元组中间结果
    - 启动时自动加载进度，跳过已处理数据
    - 完成后自动合并 checkpoint 为最终 JSON

输出格式：
    {"subject": "...", "predicate": "...", "object": "...", "source_id": "...", "confidence": 0.0}
"""

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from tqdm import tqdm

# 尝试导入 StanfordCoreNLP
try:
    from stanfordcorenlp import StanfordCoreNLP
except ImportError:
    StanfordCoreNLP = None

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

log_file_path = Path(__file__).parent / "extraction_openie.log"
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

    def __init__(self, output_dir: Path, checkpoint_name: str = "checkpoint_openie.jsonl", progress_name: str = "progress_openie.json"):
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

    def append_checkpoint(self, triples: List[Dict[str, Any]]):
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

    def merge_to_json(self, final_output_path: str) -> List[Dict[str, Any]]:
        """将 checkpoint.jsonl 合并为最终 JSON 数组文件。"""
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
            json.dump(all_triples, f, ensure_ascii=False, indent=2)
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
# OpenIE 抽取核心逻辑（基于 Stanford CoreNLP）
# =============================================================================

class OpenIEExtractor:
    """
    基于 Stanford CoreNLP OpenIE 的三元组抽取器。

    OpenIE 原理：
        1. tokenize   : 分词
        2. ssplit     : 分句
        3. pos        : 词性标注
        4. depparse   : 依存句法分析
        5. natlog     : 自然逻辑转换
        6. openie     : 开放信息抽取，基于依存路径提取 (subj, rel, obj)

    无需预定义关系模板，自动发现文本中的关系三元组。
    """

    def __init__(self, corenlp_path: str, memory: str = "4g", timeout: int = 30000):
        if StanfordCoreNLP is None:
            raise ImportError("请先安装 stanfordcorenlp: pip install stanfordcorenlp")

        self.corenlp_path = corenlp_path
        self.memory = memory
        self.timeout = timeout
        self.nlp = None

        # Stanford CoreNLP pipeline 配置
        self.props = {
            "annotators": "tokenize,ssplit,pos,depparse,natlog,openie",
            "pipelineLanguage": "en",
            "outputFormat": "json",
            # "openie.resolve_coref": "true",  # 如需共指消解可开启（会更慢）
        }

    def __enter__(self):
        """启动 CoreNLP 服务。"""
        if not os.path.exists(self.corenlp_path):
            raise FileNotFoundError(f"找不到 CoreNLP 路径: {self.corenlp_path}")

        logger.info(f"正在启动 Stanford CoreNLP Server (路径: {self.corenlp_path}, 内存: {self.memory})...")
        try:
            self.nlp = StanfordCoreNLP(
                self.corenlp_path,
                memory=self.memory,
                lang="en",
                timeout=self.timeout,
                quiet=True
            )
            logger.info("Stanford CoreNLP 启动成功！")
        except Exception as e:
            logger.error(f"启动失败: {e}")
            logger.error("提示: 请检查 Java 是否安装，或端口 9000 是否被占用。 https://www.oracle.com/cn/java/technologies/downloads/#jdk21-windows")
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """关闭 CoreNLP 服务。"""
        if self.nlp:
            self.nlp.close()
            logger.info("Stanford CoreNLP 已关闭。")

    def extract(self, text: str, source_id: str) -> List[Dict[str, Any]]:
        """
        对单条文本执行 OpenIE 抽取。

        Args:
            text: 待抽取的文本
            source_id: 来源标识

        Returns:
            扁平化三元组列表，格式: [{"subject": ..., "predicate": ..., "object": ..., "source_id": ..., "confidence": ...}]
        """
        if not text or not text.strip():
            return []

        try:
            output = self.nlp.annotate(text, properties=self.props)

            # 处理返回结果
            if isinstance(output, str):
                try:
                    output_json = json.loads(output)
                except json.JSONDecodeError:
                    logger.warning(f"[source_id={source_id}] CoreNLP 返回非 JSON，跳过")
                    return []
            else:
                output_json = output

            triples = []
            if "sentences" in output_json:
                for sentence in output_json["sentences"]:
                    if "openie" in sentence:
                        for triple in sentence["openie"]:
                            record = {
                                "source_id": str(source_id),
                                "subject": triple.get("subject", "").strip(),
                                "predicate": triple.get("relation", "").strip(),
                                "object": triple.get("object", "").strip(),
                            }
                            # 过滤空值
                            if record["subject"] and record["predicate"] and record["object"]:
                                triples.append(record)

            return triples

        except Exception as e:
            logger.error(f"[source_id={source_id}] OpenIE 抽取异常: {e}")
            return []


# =============================================================================
# 主流程
# =============================================================================

def run_extraction(
    input_path: str,
    output_path: str,
    corenlp_path: str,
    *,
    memory: str = "4g",
    timeout: int = 30000,
    limit: Optional[int] = None,
    clear_checkpoint: bool = False
) -> List[Dict[str, Any]]:
    """
    运行 OpenIE 抽取。支持断点续传与增量保存。

    参数:
        input_path       : 输入 JSON 语料库路径（列表格式，每项含 source_id 和 text）
        output_path      : 输出三元组 JSON 文件路径
        corenlp_path     : Stanford CoreNLP 解压后的文件夹路径
        memory           : CoreNLP Java 堆内存（默认 4g）
        timeout          : CoreNLP 请求超时（毫秒，默认 30000）
        limit            : 仅处理前 N 条数据用于测试（默认 None 表示全部）
        clear_checkpoint : 是否清空历史进度重新跑（默认 False）
    """
    logger.info("=" * 50)
    logger.info("OpenIE 抽取任务启动")
    logger.info("=" * 50)
    logger.info(f"输入文件: {input_path}")
    logger.info(f"输出文件: {output_path}")
    logger.info(f"CoreNLP 路径: {corenlp_path}")
    logger.info(f"内存: {memory}, 超时: {timeout}ms")

    # 初始化 checkpoint
    output_dir = Path(output_path).parent
    ckpt = CheckpointManager(output_dir)
    if clear_checkpoint:
        ckpt.clear()

    # 加载语料库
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
        all_triples = ckpt.merge_to_json(output_path)
        print("\n========== 前10条预览 ==========")
        for t in all_triples[:10]:
            print(json.dumps(t, ensure_ascii=False))
        print("================================\n")
        return all_triples

    # 启动 CoreNLP 并执行抽取
    total_extracted = 0
    success_count = 0

    with OpenIEExtractor(corenlp_path, memory=memory, timeout=timeout) as extractor:
        overall_start = time.time()

        for i, item in enumerate(tqdm(pending, desc="OpenIE Extracting"), start=1):
            source_id = str(item.get("source_id", ""))
            text = item.get("text", "")

            start_time = time.time()
            triples = extractor.extract(text, source_id)
            elapsed = time.time() - start_time

            if triples:
                total_extracted += len(triples)
                success_count += 1

            # 立即追加到 checkpoint 并保存进度
            ckpt.append_checkpoint(triples)
            ckpt.flush(source_id)

            logger.info(
                f"[{i}/{len(pending)}] source_id={source_id} | "
                f"耗时={elapsed:.2f}s | 抽取到 {len(triples)} 个三元组"
            )

        overall_elapsed = time.time() - overall_start

    # 合并为最终 JSON
    all_triples = ckpt.merge_to_json(output_path)

    logger.info("=" * 50)
    logger.info("OpenIE 抽取任务完成")
    logger.info("=" * 50)
    logger.info(f"本次处理: {len(pending)} 条")
    logger.info(f"成功抽取: {success_count} 条语料产出三元组")
    logger.info(f"本次耗时: {overall_elapsed:.2f}s")
    logger.info(f"平均每条耗时: {overall_elapsed / len(pending):.2f}s" if pending else "N/A")
    logger.info(f"本次新增三元组: {total_extracted} 条")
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
    # =========================================
    # 配置参数（请根据实际情况修改）
    # =========================================
    # 默认读取上级目录的 KG_source.json，输出到当前 openIE 目录
    INPUT_FILE =  r"C:\Users\14029\Desktop\rep_2\astroWeaver_extractor\KG_source.json"
    OUTPUT_FILE = "openie_triples.json"
    CORENLP_PATH = r"C:\Users\14029\Desktop\rep_2\openIE\stanford-corenlp-4.5.10\stanford-corenlp-4.5.10"

    run_extraction(
        input_path=str(INPUT_FILE),
        output_path=str(OUTPUT_FILE),
        corenlp_path=CORENLP_PATH,
        memory="4g",
        timeout=30000,
        limit=None,           # 设为 5 可快速测试前5条
        clear_checkpoint=False, # 设为 True 清空历史进度重新跑
    )


if __name__ == "__main__":
    main()
