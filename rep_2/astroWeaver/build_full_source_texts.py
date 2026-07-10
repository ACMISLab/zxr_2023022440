#!/usr/bin/env python3
"""
Build a full source_texts JSON by mapping truncated source_text entries to their full texts
from documents.jsonl. If a full match is not found, the original truncated text is kept.

Usage:
  python build_full_source_texts.py \
    --source_texts_json "c:\\Users\\Administrator\\Desktop\\astroWeaver\\data\\output\\ds3
    1_output\\intermediate_results\\02_information_extraction\\source_texts.json" \
    --documents_jsonl "c:\\Users\\Administrator\\Desktop\\astroWeaver\\data\\output\\ds3.1_output\\intermediate_results\\01_data_acquisition\\documents.jsonl" \
    --output "c:\\Users\\Administrator\\Desktop\\astroWeaver\\data\\output\\ds3.1_output\\intermediate_results\\02_information_extraction\\source_texts_full.json"
"""
import argparse
import json
import os
import sys
from typing import Dict, List


def normalize_text(s: str) -> str:
    # Normalize whitespace and newlines for robust substring matching
    return " ".join(s.replace("\r\n", "\n").replace("\r", "\n").split())


def load_source_texts(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {k: v if isinstance(v, str) else str(v) for k, v in data.items()}


def load_documents_jsonl(path: str) -> List[str]:
    docs: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                if isinstance(data, str):
                    docs.append(data)
                elif isinstance(data, dict):
                    if 'text' in data and isinstance(data['text'], str):
                        docs.append(data['text'])
                    elif 'content' in data and isinstance(data['content'], str):
                        docs.append(data['content'])
                    else:
                        docs.append(line)
                else:
                    docs.append(line)
            except json.JSONDecodeError:
                docs.append(line)
    return docs


def build_full_texts(source_texts: Dict[str, str], documents: List[str], min_match_len: int = 50) -> Dict[str, str]:
    # Prepare normalized docs for matching
    normalized_docs = [normalize_text(d) for d in documents]
    full_map: Dict[str, str] = {}

    for sid, snippet in source_texts.items():
        sn = normalize_text(snippet)
        # If snippet is too short, matching may be unreliable; we still attempt
        chosen_full = None
        # Prefer startswith match for stronger confidence
        for i, nd in enumerate(normalized_docs):
            if nd.startswith(sn):
                chosen_full = documents[i]
                break
        if chosen_full is None:
            # Fallback: substring match
            for i, nd in enumerate(normalized_docs):
                if len(sn) >= min_match_len and sn in nd:
                    chosen_full = documents[i]
                    break
        full_map[sid] = chosen_full if chosen_full is not None else snippet
    return full_map


def main():
    parser = argparse.ArgumentParser(description="Build full source_texts mapping (no truncation)")
    parser.add_argument("--source_texts_json", required=True, help="Path to source_texts.json (id -> truncated text)")
    parser.add_argument("--documents_jsonl", required=True, help="Path to documents.jsonl (full texts, one JSON string per line)")
    parser.add_argument("--output", required=True, help="Path to write source_texts_full.json (id -> full text)")
    parser.add_argument("--min_match_len", type=int, default=50, help="Minimum snippet length for substring matching")
    args = parser.parse_args()

    if not os.path.exists(args.source_texts_json):
        print(f"Source texts not found: {args.source_texts_json}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.documents_jsonl):
        print(f"Documents jsonl not found: {args.documents_jsonl}", file=sys.stderr)
        sys.exit(1)

    source_texts = load_source_texts(args.source_texts_json)
    documents = load_documents_jsonl(args.documents_jsonl)

    full_map = build_full_texts(source_texts, documents, min_match_len=args.min_match_len)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(full_map, f, ensure_ascii=False, indent=2)
    print(f"Wrote full source texts to: {args.output}")


if __name__ == "__main__":
    main()
