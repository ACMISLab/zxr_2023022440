#!/usr/bin/env python3
import os
import json
import math
from typing import Dict, List, Optional, Tuple


RESULTS_ROOT = os.path.join("eval", "results")
OUTPUT_DIR = os.path.join("result")
OUTPUT_XLSX = os.path.join(OUTPUT_DIR, "eval_summary.xlsx")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "eval_summary.csv")
OUTPUT_XLS = os.path.join(OUTPUT_DIR, "eval_summary.xls")


def _safe_mean(nums: List[float]) -> Optional[float]:
    vals = [x for x in nums if isinstance(x, (int, float)) and not math.isnan(x)]
    if not vals:
        return None
    return sum(vals) / len(vals)


def _extract_scores(evaluation: dict) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int], Optional[int]]:
    # Returns (accuracy, independence, granularity, relevancy, total_score)
    if not isinstance(evaluation, dict):
        return (None, None, None, None, None)
    if "scores" in evaluation and isinstance(evaluation["scores"], dict):
        s = evaluation["scores"]
        return (
            s.get("accuracy"),
            s.get("independence"),
            s.get("granularity"),
            s.get("relevancy"),
            evaluation.get("total_score"),
        )
    # 兼容旧结构（accuracy/granularity/completeness），映射 independence <- completeness，relevancy=None
    a = evaluation.get("accuracy_score")
    g = evaluation.get("granularity_score")
    c = evaluation.get("completeness_score")
    total = None
    if a is not None and g is not None and c is not None:
        try:
            total = int(a) + int(g) + int(c)
        except Exception:
            total = None
    return (a, c, g, None, total)


def _read_jsonl(path: str) -> List[dict]:
    items: List[dict] = []
    if not os.path.exists(path):
        return items
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                items.append(rec)
            except Exception:
                continue
    return items


def aggregate_dataset(ds_dir: str) -> Dict[str, Optional[float]]:
    # 汇总该数据集三类的所有条目
    samples: List[Tuple[Optional[int], Optional[int], Optional[int], Optional[int], Optional[int]]] = []
    for fname in ("attributes_eval.jsonl", "events_eval.jsonl", "relations_eval.jsonl"):
        path = os.path.join(ds_dir, fname)
        recs = _read_jsonl(path)
        for r in recs:
            eva = r.get("evaluation")
            samples.append(_extract_scores(eva if isinstance(eva, dict) else {}))

    acc = _safe_mean([x for x, *_ in samples if x is not None])
    indep = _safe_mean([ind for _, ind, *_ in samples if ind is not None])
    gran = _safe_mean([gr for *_, gr, _, _ in samples if gr is not None])
    relev = _safe_mean([rv for *_, rv, _ in samples if rv is not None])
    total = _safe_mean([ts for *_, ts in samples if ts is not None])

    return {
        "n_items": float(len(samples)),
        "avg_accuracy": acc,
        "avg_independence": indep,
        "avg_granularity": gran,
        "avg_relevancy": relev,
        "avg_total_score": total,
    }


def write_excel(summary_rows: List[Dict[str, Optional[float]]]) -> bool:
    try:
        from openpyxl import Workbook
        from openpyxl.utils import get_column_letter
    except Exception:
        return False

    wb = Workbook()
    ws = wb.active
    ws.title = "summary"
    headers = [
        "dataset",
        "n_items",
        "avg_accuracy",
        "avg_independence",
        "avg_granularity",
        "avg_relevancy",
        "avg_total_score",
    ]
    ws.append(headers)
    for row in summary_rows:
        ws.append([
            row.get("dataset"),
            row.get("n_items"),
            row.get("avg_accuracy"),
            row.get("avg_independence"),
            row.get("avg_granularity"),
            row.get("avg_relevancy"),
            row.get("avg_total_score"),
        ])

    # 简单自适应列宽
    for col_idx in range(1, len(headers) + 1):
        col = get_column_letter(col_idx)
        max_len = max(len(str(ws.cell(row=r, column=col_idx).value or "")) for r in range(1, ws.max_row + 1))
        ws.column_dimensions[col].width = min(40, max(10, max_len + 2))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    wb.save(OUTPUT_XLSX)
    return True


def write_csv(summary_rows: List[Dict[str, Optional[float]]]) -> None:
    import csv
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset",
            "n_items",
            "avg_accuracy",
            "avg_independence",
            "avg_granularity",
            "avg_relevancy",
            "avg_total_score",
        ])
        for row in summary_rows:
            writer.writerow([
                row.get("dataset"),
                row.get("n_items"),
                row.get("avg_accuracy"),
                row.get("avg_independence"),
                row.get("avg_granularity"),
                row.get("avg_relevancy"),
                row.get("avg_total_score"),
            ])


def write_html_xls(summary_rows: List[Dict[str, Optional[float]]]) -> None:
    # 生成可被Excel打开的HTML表格（.xls）
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    headers = [
        "dataset",
        "n_items",
        "avg_accuracy",
        "avg_independence",
        "avg_granularity",
        "avg_relevancy",
        "avg_total_score",
    ]
    def td(v):
        return f"<td>{'' if v is None else v}</td>"
    rows_html = []
    rows_html.append("<tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>")
    for r in summary_rows:
        rows_html.append("<tr>" + "".join(td(r.get(h)) for h in headers) + "</tr>")
    html = "".join([
        "<html><head><meta charset='utf-8'></head><body>",
        "<table border='1'>",
        *rows_html,
        "</table>",
        "</body></html>",
    ])
    with open(OUTPUT_XLS, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    if not os.path.isdir(RESULTS_ROOT):
        print(f"not found: {RESULTS_ROOT}")
        return
    datasets = [d for d in os.listdir(RESULTS_ROOT) if os.path.isdir(os.path.join(RESULTS_ROOT, d))]
    rows: List[Dict[str, Optional[float]]] = []
    for ds in datasets:
        ds_dir = os.path.join(RESULTS_ROOT, ds)
        agg = aggregate_dataset(ds_dir)
        agg["dataset"] = ds
        rows.append(agg)
    ok = write_excel(rows)
    if not ok:
        write_csv(rows)
        write_html_xls(rows)
    print("done")


if __name__ == "__main__":
    main()