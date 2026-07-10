#!/usr/bin/env python3
import argparse
import os
import json
import time
import concurrent.futures
from typing import List, Dict

from .evaluator import discover_datasets, evaluate_items_for_dataset


def main():
    parser = argparse.ArgumentParser(description="运行抽取内容的提示词评估（CloseAI Gemini-3-Pro-Preview）")
    parser.add_argument("--output_root", default=os.path.join("data", "output"), help="数据集输出根目录")
    parser.add_argument("--save_root", default=os.path.join("eval", "results"), help="评估结果保存根目录")
    parser.add_argument("--max_per_type", type=int, default=10, help="每类抽取评估条数上限")
    parser.add_argument("--max_total_per_dataset", type=int, default=30, help="每个数据集总评估条数上限")
    parser.add_argument("--dataset", type=str, default=None, help="仅评估指定数据集名称（如 qwen3_14b）")
    parser.add_argument("--exclude_datasets", type=str, nargs="*", default=[], help="排除评估的数据集名称列表")
    parser.add_argument("--seed", type=int, default=42, help="采样随机种子（用于稳定性）")
    parser.add_argument("--workers", type=int, default=3, help="并行评估数据集的工作线程数")
    args = parser.parse_args()

    os.makedirs(args.save_root, exist_ok=True)
    datasets: List[str] = discover_datasets(args.output_root)
    if not datasets:
        print(f"未发现数据集：{args.output_root}")
        return

    if args.dataset:
        datasets = [d for d in datasets if os.path.basename(d) == args.dataset]
        if not datasets:
            print(f"未找到指定数据集: {args.dataset}")
            return

    if args.exclude_datasets:
        ex = set(args.exclude_datasets)
        datasets = [d for d in datasets if os.path.basename(d) not in ex]

    per_type = min(args.max_per_type, max(1, args.max_total_per_dataset // 3))
    print(f"发现数据集数量: {len(datasets)}")
    print(f"每类评估条数: {per_type}，每数据集不超过: {args.max_total_per_dataset}")

    progress_path = os.path.join(args.save_root, "progress.json")
    results_summary: Dict[str, Dict[str, str]] = {}

    start_ts = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(evaluate_items_for_dataset, ds, args.save_root, per_type, args.seed): ds for ds in datasets}
        done_cnt = 0
        total_cnt = len(futs)
        for fut in concurrent.futures.as_completed(futs):
            ds = futs[fut]
            name = os.path.basename(ds)
            try:
                saved = fut.result()
                results_summary[name] = saved
                print(f"完成数据集: {name}")
                for k, v in saved.items():
                    print(f"  {k} -> {v}")
            except Exception as e:
                results_summary[name] = {"error": str(e)}
                print(f"数据集失败: {name}: {e}")
            done_cnt += 1
            print(f"进度: {done_cnt}/{total_cnt}")
            snap = {
                "timestamp": int(time.time()),
                "total": total_cnt,
                "done": done_cnt,
                "results": results_summary,
                "duration_sec": int(time.time() - start_ts),
            }
            with open(progress_path, "w", encoding="utf-8") as f:
                json.dump(snap, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()