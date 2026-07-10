#!/usr/bin/env python3
import argparse
import json
import os
import re


def parse_text(text: str) -> dict:
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {"error": "json_not_object", "raw": text}
    except Exception:
        pass
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if m:
        inner = m.group(1).strip()
        try:
            obj = json.loads(inner)
            return obj if isinstance(obj, dict) else {"error": "json_not_object", "raw": inner}
        except Exception as e:
            return {"error": f"json_parse_failed: {e}", "raw": inner}
    s = text.find('{'); e = text.rfind('}')
    if s != -1 and e != -1 and e > s:
        cand = text[s:e+1]
        try:
            obj = json.loads(cand)
            return obj if isinstance(obj, dict) else {"error": "json_not_object", "raw": cand}
        except Exception as e:
            return {"error": f"json_parse_failed: {e}", "raw": cand}
    return {"error": "json_parse_failed", "raw": text}


def repair_dataset(results_root: str, dataset: str) -> None:
    target_dir = os.path.join(results_root, dataset)
    files = [
        os.path.join(target_dir, "attributes_eval.jsonl"),
        os.path.join(target_dir, "events_eval.jsonl"),
        os.path.join(target_dir, "relations_eval.jsonl"),
    ]
    for p in files:
        if not os.path.exists(p):
            print(f"skip {os.path.basename(p)}")
            continue
        out = []
        changed = 0
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    out.append(line)
                    continue
                ev = rec.get("evaluation")
                if isinstance(ev, dict) and ev.get("error") and ev.get("raw"):
                    parsed = parse_text(ev["raw"])
                    if isinstance(parsed, dict) and not parsed.get("error"):
                        rec["evaluation"] = parsed
                        changed += 1
                out.append(json.dumps(rec, ensure_ascii=False))
        if changed > 0:
            with open(p, "w", encoding="utf-8") as w:
                for l in out:
                    w.write(l + "\n")
            print(f"fixed {os.path.basename(p)} changed {changed}")
        else:
            print(f"nochange {os.path.basename(p)}")


def main():
    parser = argparse.ArgumentParser(description="修复已保存评估文件中因 Markdown 代码块导致的 JSON 解析错误")
    parser.add_argument("--results_root", default=os.path.join("eval", "results"), help="评估结果根目录")
    parser.add_argument("--dataset", required=True, help="数据集名称，如 claude-haiku-4-5_output")
    args = parser.parse_args()

    repair_dataset(args.results_root, args.dataset)


if __name__ == "__main__":
    main()