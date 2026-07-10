import argparse
import concurrent.futures
import json
import os
import sys
import time
import traceback

from tqdm import tqdm
from treeQA.tree_class.logicTree import LogicTree

# --- Global Counter ---
_global_token_counter = 0


def answerQuestion(query):
    """Processes a single question. (Same as before)"""
    global _global_token_counter
    _global_token_counter = 0

    start_time_total = time.perf_counter()

    logic_init_time = 0
    self_adaptive_time = 0
    final_reasoning_time = 0
    logic_init_tokens = 0
    self_adaptive_tokens = 0
    final_reasoning_tokens = 0
    total_tokens = 0

    processed_answer_tree = None
    fix_count = -1
    logic_tree = None
    final_answer_content = None

    try:
        tokens_before_init = 0

        # Stage 1
        start_time_init = time.perf_counter()
        json_data, token_count = LogicTree.logic_tree_init(query)
        logic_tree = LogicTree(json_data)
        end_time_init = time.perf_counter()

        logic_tree.tokenCount += token_count
        logic_init_time = end_time_init - start_time_init
        logic_init_tokens = logic_tree.tokenCount - tokens_before_init

        # Stage 2
        start_time_refine = time.perf_counter()
        logic_tree.check_and_refine_parallel(max_workers=4)
        end_time_refine = time.perf_counter()

        self_adaptive_time = end_time_refine - start_time_refine
        self_adaptive_tokens = logic_tree.tokenCount - logic_init_tokens

        # Stage 3
        start_time_update = time.perf_counter()
        logic_tree.update_final_answer()
        end_time_update = time.perf_counter()

        final_reasoning_time = end_time_update - start_time_update
        final_reasoning_tokens = logic_tree.tokenCount - self_adaptive_tokens

        processed_answer_tree, fix_count = logic_tree.to_json()
        total_tokens = logic_tree.tokenCount
        final_answer_content = logic_tree.data.get('answer')

    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        print(f"\n[Error] Processing '{query[:30]}...': {error_msg}", file=sys.stderr)
        processed_answer_tree = {"error": error_msg, "query": query, "status": "failed"}
        fix_count = -1
        if logic_tree:
            total_tokens = logic_tree.tokenCount

    metrics = {
        "final_answer": final_answer_content,
        "logic_init_time": logic_init_time,
        "self_adaptive_time": self_adaptive_time,
        "final_reasoning_time": final_reasoning_time,
        "logic_init_tokens": logic_init_tokens,
        "self_adaptive_tokens": self_adaptive_tokens,
        "final_reasoning_tokens": final_reasoning_tokens,
        "total_tokens": total_tokens,
        "total_processing_time": time.perf_counter() - start_time_total
    }

    return processed_answer_tree, fix_count, metrics


# --- Dataset config ---
SUPPORTED_DATASETS = ["2wiki", "webqsp", "advhotpotqa", "qald-en", "musique", "test", "astrorag"]
DATASET_FILE_MAP = {
    "2wiki": "dataset/2wikiMultihopQA/dev_sampled.json",
    "webqsp": "dataset/webqsp/WebQSP.json",
    "advhotpotqa": "dataset/advhotpot/hotpotadv_dev.json",
    "qald-en": "dataset/qald_10_en/qald_10-en.json",
    "musique": "dataset/musique/sampled_musique.json",
    "test": "dataset/temp/sample_data.json",
    "astrorag": "dataset/AstroRAG-600/astroRAG600_test_fixed.json",
}
NUM_THREADS = 2
OUTPUT_DIR = "result"


# --- 核心修改 1: 加载已处理的“问题文本”而不是 ID ---
def load_processed_questions(output_path):
    """Loads QUESTIONS of already processed items to avoid duplicates based on content."""
    processed_questions = set()
    count = 0
    if os.path.exists(output_path):
        try:
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    try:
                        data = json.loads(line)
                        # 读取 question 字段并去除首尾空格
                        if 'question' in data and data['question']:
                            processed_questions.add(data['question'].strip())
                            count += 1
                    except json.JSONDecodeError:
                        pass
        except Exception as e:
            print(f"Warning: Could not read processed file. Error: {e}", file=sys.stderr)
    print(f"Found {count} already processed questions in {output_path}")
    return processed_questions


def extract_data(item, dataset_name):
    """Extracts id, question, and original answer."""
    try:
        if dataset_name == "2wiki":
            return item.get('_id'), item.get('question'), item.get('answer')
        elif dataset_name == "webqsp":
            q_id = item.get('QuestionId')
            question = item.get('ProcessedQuestion', item.get('RawQuestion'))
            answers = item.get('Parses', [{}])[0].get('Answers', [])
            original_answer = [ans.get('EntityName', ans.get('AnswerArgument')) for ans in answers]
            original_answer = [ans for ans in original_answer if ans]
            return q_id, question, original_answer
        elif dataset_name == "advhotpotqa":
            return item.get('qas_id'), item.get('question'), item.get('answer')
        elif dataset_name == "qald-en":
            q_id = f"qald_index_{item.get('__index__', 'unknown')}"
            question_data = item.get('question', [])
            question = ""
            if isinstance(question_data, list):
                for q_entry in question_data:
                    if isinstance(q_entry, dict) and q_entry.get('language') == 'en':
                        question = q_entry.get('string')
                        break
            elif isinstance(question_data, str):
                question = question_data
            answer_dict = item.get('answer', {})
            original_answer = list(answer_dict.values()) if isinstance(answer_dict, dict) else []
            original_answer = list(set(filter(None, original_answer)))
            return q_id, question, original_answer
        elif dataset_name == "musique":
            ans = item.get('answer', '')
            ans_aliases = item.get('answer_aliases', [])
            original_answer = [ans] + ans_aliases if ans else ans_aliases
            return item.get('id'), item.get('question'), list(set(filter(None, original_answer)))
        elif dataset_name == "test":
            return item.get('id'), item.get('format_q'), item.get('std_ans')
        elif dataset_name == "astrorag":
            # 保持字段回退机制
            q_text = item.get('question_rewrite')
            if not q_text:
                q_text = item.get('question')

            # 保持原始 ID (因为我们现在靠问题去重，ID重复也没关系)
            item_id = str(item.get('id'))
            return item_id, q_text, item.get('gold_answer')
        else:
            raise ValueError(f"Unknown dataset format logic: {dataset_name}")
    except Exception as e:
        return None, None, None


def process_item_task(item_id, question_text, original_answer):
    processed_answer_tree, fix_count, metrics = answerQuestion(question_text)
    return item_id, question_text, original_answer, processed_answer_tree, fix_count, metrics


def process_dataset(dataset_name, dataset_file_path, output_file_path):
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)

    # --- 核心修改 2: 加载问题集合 ---
    processed_questions = load_processed_questions(output_file_path)

    try:
        with open(dataset_file_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            if dataset_name == "webqsp" and isinstance(raw_data, dict) and "Questions" in raw_data:
                data = raw_data["Questions"]
            elif isinstance(raw_data, list):
                data = raw_data
            else:
                print(f"Error: Expected list/dict structure", file=sys.stderr);
                sys.exit(1)
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr);
        sys.exit(1)

    print(f"Processing dataset '{dataset_name}'...")
    print(f"Using {NUM_THREADS} threads.")

    items_to_process_args = []
    skipped_processed = 0
    skipped_invalid = 0

    # 用于本次运行内部去重（防止源数据本身就有完全重复的行）
    questions_in_this_run = set()

    print("\n--- Pre-processing Data ---")
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            skipped_invalid += 1;
            continue

        item['__index__'] = i
        item_id, question_text, original_answer = extract_data(item, dataset_name)

        if item_id is None or question_text is None:
            skipped_invalid += 1;
            continue

        # 规范化问题文本用于比较
        q_check = question_text.strip()

        # --- 核心修改 3: 使用问题文本判断是否跳过 ---
        if q_check in processed_questions:
            skipped_processed += 1
            continue

        if q_check in questions_in_this_run:
            skipped_processed += 1
            continue

        items_to_process_args.append((item_id, question_text, original_answer))
        questions_in_this_run.add(q_check)

    print(f"Total items in dataset: {len(data)}")
    print(f"Skipped (Already Processed by Question Match): {skipped_processed}")
    print(f"Skipped (Invalid): {skipped_invalid}")
    print(f"Ready to process: {len(items_to_process_args)}")
    print("----------------------------\n")

    if not items_to_process_args:
        print("No new items to process.")
        return

    with open(output_file_path, 'a', encoding='utf-8') as outfile:
        future_to_item = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
            for args in items_to_process_args:
                future = executor.submit(process_item_task, *args)
                future_to_item[future] = args

            print(f"Submitting {len(future_to_item)} questions for processing...")

            for future in tqdm(concurrent.futures.as_completed(future_to_item), total=len(future_to_item),
                               desc=f"Processing {dataset_name}", unit="question"):
                item_id_ref, q_text_ref, orig_ans_ref = future_to_item[future]
                try:
                    item_id, q_text, orig_ans, processed_ans_tree, fix_cnt, metrics = future.result()
                    result = {
                        "id": item_id,
                        "question": q_text,
                        "original_answer": orig_ans,
                        "processed_answer": processed_ans_tree,
                        "fix_count": fix_cnt,
                        **metrics
                    }
                    outfile.write(json.dumps(result, ensure_ascii=False) + '\n')
                    outfile.flush()
                except Exception as exc:
                    print(f'\n[Critical Error] Thread crashed for ID {item_id_ref}: {exc}', file=sys.stderr)
                    error_result = {
                        "id": item_id_ref,
                        "question": q_text_ref,
                        "original_answer": orig_ans_ref,
                        "processed_answer": {"error": str(exc), "status": "thread_crash"},
                        "fix_count": -1,
                        "final_answer": None,
                        "logic_init_time": 0, "self_adaptive_time": 0, "final_reasoning_time": 0,
                        "logic_init_tokens": 0, "self_adaptive_tokens": 0, "final_reasoning_tokens": 0,
                        "total_tokens": 0
                    }
                    outfile.write(json.dumps(error_result, ensure_ascii=False) + '\n')
                    outfile.flush()

    print(f"\nFinished processing {dataset_name}. Results appended to {output_file_path}")


# --- Main Function (Same as before) ---
def process_single_question(question):
    print(f"Processing single question: \"{question}\"")
    processed_answer_tree, fix_count, metrics = answerQuestion(question)
    print("\n--- Processing Result ---")
    if isinstance(processed_answer_tree, dict) and processed_answer_tree.get("status") == "failed":
        print(f"Error: {processed_answer_tree.get('error')}")
    else:
        print(f"Fix Count: {fix_count}")
    print(processed_answer_tree)
    print(f"Final Answer is:        {metrics['final_answer']}")
    print("------------------------------------------")


def main():
    project_root = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Process QA datasets.")
    subparsers = parser.add_subparsers(dest='mode', required=True)

    parser_dataset = subparsers.add_parser('dataset')
    parser_dataset.add_argument('--dataset_name', choices=SUPPORTED_DATASETS, required=True)
    parser_dataset.add_argument('--output_filename', type=str, required=True)

    parser_single = subparsers.add_parser('single')
    parser_single.add_argument('--question', type=str, required=True)

    args = parser.parse_args()

    if args.mode == 'dataset':
        dataset_key = args.dataset_name
        if dataset_key not in DATASET_FILE_MAP:
            print(f"Error: Path undefined.", file=sys.stderr);
            sys.exit(1)
        relative_dataset_path = DATASET_FILE_MAP[dataset_key]
        dataset_file_path = os.path.join(project_root, relative_dataset_path)
        output_file_path = os.path.join(project_root, OUTPUT_DIR, args.output_filename)

        if not os.path.isfile(dataset_file_path):
            print(f"Error: Dataset file not found.", file=sys.stderr);
            sys.exit(1)

        process_dataset(args.dataset_name, dataset_file_path, output_file_path)

    elif args.mode == 'single':
        process_single_question(args.question)


if __name__ == "__main__":
    main()