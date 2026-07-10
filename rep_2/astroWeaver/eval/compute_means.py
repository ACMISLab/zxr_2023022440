import json
import statistics
from pathlib import Path

datasets = ["ds3.1_output", "GPT5-MINI_output", "llama-4-scout_output"]
item_types = ["attributes", "events", "relations"]
dims = ["accuracy", "independence", "granularity", "relevancy"]

base = Path(__file__).resolve().parent
human_dir = base / "human-eval"
results_dir = base / "results"

def read_lines(p: Path):
    try:
        with p.open("r", encoding="utf-8") as f:
            return [ln.rstrip("\n") for ln in f]
    except Exception:
        return []

def mean_or_none(arr):
    return statistics.mean(arr) if arr else None

def fmt(v):
    return "{:.3f}".format(v) if isinstance(v, (int, float)) else "None"

def compute_human_means(ds: str):
    file = human_dir / f"{ds}_blind_eval.jsonl"
    by = {t: {d: [] for d in dims} for t in item_types}
    for line in read_lines(file):
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        t = obj.get("item_type") or (obj.get("item") or {}).get("item_type")
        sc = (obj.get("evaluation") or {}).get("scores") or {}
        if t in by:
            for d in dims:
                v = sc.get(d)
                if isinstance(v, (int, float)):
                    by[t][d].append(v)
    return {t: {d: mean_or_none(by[t][d]) for d in dims} for t in item_types}

def compute_llm_means(ds: str):
    out = {}
    for t in item_types:
        file = results_dir / ds / f"{t}_eval.jsonl"
        agg = {d: [] for d in dims}
        for line in read_lines(file):
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            sc = (obj.get("evaluation") or {}).get("scores") or {}
            for d in dims:
                v = sc.get(d)
                if isinstance(v, (int, float)):
                    agg[d].append(v)
        out[t] = {d: mean_or_none(agg[d]) for d in dims}
    return out

def avg_across_types(means):
    res = {}
    for d in dims:
        pool = []
        for t in item_types:
            v = means.get(t, {}).get(d)
            if isinstance(v, (int, float)):
                pool.append(v)
        res[d] = mean_or_none(pool)
    return res

def main():
    for ds in datasets:
        human = compute_human_means(ds)
        llm = compute_llm_means(ds)
        print("Dataset:", ds)
        for t in item_types:
            h = human.get(t, {})
            l = llm.get(t, {})
            print(" ", t, "human", ", ".join([f"{d}=" + fmt(h.get(d)) for d in dims]))
            print(" ", " " * len(t), "llm  ", ", ".join([f"{d}=" + fmt(l.get(d)) for d in dims]))
        h_all = avg_across_types(human)
        l_all = avg_across_types(llm)
        print("  overall human", ", ".join([f"{d}=" + fmt(h_all[d]) for d in dims]))
        print("  overall llm  ", ", ".join([f"{d}=" + fmt(l_all[d]) for d in dims]))
        print()

if __name__ == "__main__":
    main()

