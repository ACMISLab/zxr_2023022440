import json
import concurrent.futures
from tqdm import tqdm
from openpyxl import Workbook, load_workbook

from model.modelChoose import getModelResponse


cot_prompt = """Q: What state is home to the university that is represented in sports by George Washington Colonials men's basketball?
A: First, the education institution has a sports team named George Washington Colonials men's basketball in is George Washington University , Second, George Washington University is in Washington D.C. The answer is {Washington, D.C.}.

Q: Who lists Pramatha Chaudhuri as an influence and wrote Jana Gana Mana?
A: First, Bharoto Bhagyo Bidhata wrote Jana Gana Mana. Second, Bharoto Bhagyo Bidhata lists Pramatha Chaudhuri as an influence. The answer is {Bharoto Bhagyo Bidhata}.

Q: Who was the artist nominated for an award for You Drive Me Crazy?
A: First, the artist nominated for an award for You Drive Me Crazy is Britney Spears. The answer is {Jason Allen Alexander}.

Q: What person born in Siegen influenced the work of Vincent Van Gogh?
A: First, Peter Paul Rubens, Claude Monet and etc. influenced the work of Vincent Van Gogh. Second, Peter Paul Rubens born in Siegen. The answer is {Peter Paul Rubens}.

Q: What is the country close to Russia where Mikheil Saakashvii holds a government position?
A: First, China, Norway, Finland, Estonia and Georgia is close to Russia. Second, Mikheil Saakashvii holds a government position at Georgia. The answer is {Georgia}.

Q: What drug did the actor who portrayed the character Urethane Wheels Guy overdosed on?
A: First, Mitchell Lee Hedberg portrayed character Urethane Wheels Guy. Second, Mitchell Lee Hedberg overdose Heroin. The answer is {Heroin}."""



def get_existing_ids(output_file):
    """从已有的结果文件中获取所有已存在的ID"""
    existing_ids = set()
    try:
        workbook = load_workbook(output_file)
        sheet = workbook.active
        for row in sheet.iter_rows(min_row=2, values_only=True):  # 从第二行开始读取
            if row[0] is not None:
                existing_ids.add(row[0])
    except FileNotFoundError:
        pass  # 如果文件不存在，则返回空集合
    return existing_ids

def getAnswer(question):
    res=getModelResponse("",question)
    return res
def getLogicAnswer(question):
    logic_treeprompt = f"""You are an intelligent assistant who is good at analyzing and reasoning, and your task is to construct a logic tree to break down and reason step by step according to the complex questions posed by the user, and finally arrive at the answer.

    **Rules for constructing a logic tree:**

    1. **Root:** the user's main Question.
    2. **Sub-nodes:** Each sub-node contains a **Sub-question** and a **Specific Hypothesis Answer** based on your own knowledge.
        * **Sub-questions:** are used to guide reasoning and information retrieval, and each sub-question should address only a single entity or relationship.
        * **Concrete Hypothesis Answer:** is a **concrete answer** to a sub-question given by your own knowledge, rather than an abstract or broad hypothesis.This answer should be the one that the model considers most likely, even though it may not be correct,and the answer should also be richly detailed.
    3. **Construction principles:** The construction of the logic tree follows the pyramid principle:
        * **Conclusion first:** The hypothetical answer of a parent node should be a generalization of the information of its children.
        * **Correspondence between top and bottom:** The information of a child node should support the hypothetical answer of the parent node.
        * **MECE Principle: ** Child nodes at the same level should be independent of each other and try to cover all possibilities.
        * **Logical progression:** The generation of child nodes should follow a certain logical order (e.g., time, cause and effect, etc.).

    * **Reasoning steps:**

    1. **Question Decomposition & Hypothesis Generation:** Based on the information (question or statement) in the current node, propose a simpler sub-question and give a **specific hypothetical answer** based on your own knowledge base.
    2. **Answer Synthesis:** When the logic tree is constructed, synthesize and reason out the final answer based on the information from all nodes.

    **Output Format:**

    Please strictly follow the following JSON format for output:

    ```json
    {{
      "input_question":"<main_question>",
      "logic_tree": {{
          "children": [
            {{
              "sub_question":"<subquestion1>",
              "hypothesis_answer":"<specific hypothesis answer 1>",
              "children": [
                {{
                  "sub_question":"<sub-sub-question 1.1>",
                  "hypothesis_answer": "<specific hypothetical answer 1.1>",
                  "children": [
                    {{
                      "sub_question":"<children_subquestion 1.1.1>",
                      "hypothesis_answer":"<specific hypothetical answer 1.1.1>"
                    }}
                  ]
                }}
              ]
            }}
          ]
        }},
      "answer": "<final answer>"
    }}
    ```

    Caveats:


    Each hypothetical answer must be a concrete, verifiable answer, not an abstract hypothesis.

    Ensure that the logic tree construction process follows the pyramid principle.

    The output should be concise and intuitive, with the lowest level question or hypothesis containing only the least granular information.

    Please just output json format content, do not output any analysis.

    Now the user question is:{question}"""
    res=getModelResponse(logic_treeprompt,"Now begin:")
    res=res.replace("```json","").replace("```","")
    return res

def append_to_xlsx(results, output_file):
    """将结果追加到XLSX文件中"""
    try:
        # 检查文件是否存在
        try:
            workbook = load_workbook(output_file)
            sheet = workbook.active
        except FileNotFoundError:
            workbook = Workbook()
            sheet = workbook.active
            # 写入表头
            sheet.append(["id", "processed_question", "answer", "response"])

        # 写入数据
        for result in results:
            sheet.append([
                result["id"],
                result["processed_question"],
                result["answer"],
                result["response"]
            ])

        workbook.save(output_file)
    except Exception as e:
        print(f"保存到XLSX时发生错误: {e}")


def append_to_txt(results, output_file):
    """将中间结果追加到TXT文件中"""
    with open(output_file, 'a', encoding='utf-8') as txtfile:
        for result in results:
            txtfile.write(json.dumps(result, ensure_ascii=False, indent=4))
            txtfile.write('\n')


def process_json(input_file, final_result_file, max_workers=10, batch_size=10):
    existing_ids = get_existing_ids(final_result_file)  # 加载已有ID
    print(f"已有ID数量: {len(existing_ids)}")

    with open(input_file, 'r', encoding='utf-8') as file:
        input_data = json.load(file)

    all_results = []  # 保存所有结果

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for i, entry in enumerate(input_data):
            question_id = entry['qas_id']
            if question_id in existing_ids:  # 跳过已存在的ID
                print(f"跳过已存在的ID: {question_id}")
                continue
            question = entry['question']
            future = executor.submit(getAnswer, question)
            futures[future] = (i, entry)

        total_entries = i
        with tqdm(total=total_entries, desc="Processing questions") as pbar:
            for future in concurrent.futures.as_completed(futures):
                index, entry = futures[future]
                try:
                    result = future.result()
                    new_entry = {
                        "id": entry["qas_id"],
                        "processed_question": entry["question"],
                        "answer": entry["answer"],
                        "response": result
                    }
                    all_results.append(new_entry)
                    # 定期保存
                    if len(all_results) % batch_size == 0:
                        append_to_xlsx(all_results, final_result_file)
                        all_results.clear()
                except Exception as exc:
                    print(f'生成 {entry["qas_id"]} 问题的答案时发生错误: {exc}')
                finally:
                    pbar.update(1)


    if all_results:
        append_to_xlsx(all_results, final_result_file)
    print(f"处理完成，最终结果已保存至 {final_result_file}")


# 输入文件路径
input_filepath = r'/wikiQA/dataset/advhotpot/hotpotadv_simple.json'

# 最终结果文件路径
final_result_filepath = r'C:\Users\Administrator\Desktop\astroQuery\wikiQA\result\hotpotadv_dev\advhotpot_gpt3.5_direct.xlsx'

# 处理JSON数据
process_json(input_filepath, final_result_filepath)

print(f"处理完成，结果已保存至 {final_result_filepath}")
