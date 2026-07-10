import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
from modelscope.fileio.format.jsonplus import json_loads
from tqdm import tqdm

from EL.relik import entityLinking
from VectorDB.chromaStella import queryRelation
from VectorDB.chromaOrigin import queryRelation_origin
from model.modelChoose import get_DeepSeek_Response, get_qwen14b_ali, get_gpt_response, get_deepseekV3
from wikiQA.getOnehopResult import load_property_data

proxies={
    "http": "http://127.0.0.1:7890",
    "https": "http://127.0.0.1:7890",
}

def safe_request(url, params, my_proxies, max_retries=3):
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; MyBot/2.0; +https://www.example.com/bot_info)"
    }
    response = requests.get(url, params=params, proxies=my_proxies, headers=headers)
    response.raise_for_status()  # 如果响应状态码不是200，则抛出HTTPError
    return response.json()

def getAllRelationOfQID(QID, property_data):
    # 1. 构造查询：获取 QID 所指向的关系（QID -> 关系）
    sparql_query_pointed = f"""
    SELECT DISTINCT ?property ?propertyLabel WHERE {{
      wd:{QID} ?property ?target.
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "[AUTO_LANGUAGE],en". }}
    }}
    """

    # 2. 构造查询：获取指向 QID 的关系（关系 -> QID）
    sparql_query_pointing = f"""
    SELECT DISTINCT ?property ?propertyLabel WHERE {{
      ?item ?property wd:{QID}.
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "[AUTO_LANGUAGE],en". }}
    }}
    LIMIT 20 OFFSET 0
    """

    # 3. 设置请求头和请求体
    url = "https://query.wikidata.org/sparql"
    params = {
        'format': 'json'
    }

    # 4. 发送请求获取 QID 所指向的关系（QID -> 关系）
    params['query'] = sparql_query_pointed

    try:
        response_pointed = safe_request(url, params, proxies)
    except Exception as e:
        print(e)
        response_pointed=[]

    # 5. 发送请求获取指向 QID 的关系（关系 -> QID）
    params['query'] = sparql_query_pointing
    try:
        response_pointing =  safe_request(url, params, proxies)
    except Exception as e:
        print(e)
        response_pointing=[]
    pointed_relations = {}
    if response_pointed:
        # 6. 处理 QID 所指向的关系
        data_pointed = response_pointed

        for item in data_pointed['results']['bindings']:
            property_uri = item['property']['value']
            # 过滤，只保留以 "http://www.wikidata.org/prop/P" 开头的属性
            if 'wikidata' in property_uri:
                # 提取以 P 开头的属性 ID（如 P7033）
                property_id = property_uri.split('/')[-1]
                # 如果该 PID 在文件中查到，保存其 label
                if property_id in property_data:
                    pointed_relations[property_id] = property_data[property_id]["label"]
    pointing_relations = {}
    if response_pointing:
        # 7. 处理指向 QID 的关系
        data_pointing = response_pointing

        for item in data_pointing['results']['bindings']:
            property_uri = item['property']['value']
            # 过滤，只保留以 "http://www.wikidata.org/prop/P" 开头的属性
            if 'wikidata' in property_uri:
                # 提取以 P 开头的属性 ID（如 P7033）
                property_id = property_uri.split('/')[-1]
                # 如果该 PID 在文件中查到，保存其 label
                if property_id in property_data:
                    pointing_relations[property_id] = property_data[property_id]["label"]

    # 8. 返回结果，包含 ID 和 label
    return {
        "pointing_relations": pointing_relations,  # 返回字典形式，包含ID和label
        "pointed_relations": pointed_relations  # 返回字典形式，包含ID和label
    }

def llmForRelationGeneralization(query):
    generateCandidateRelation = f"""
        Task:
Based on the given user query, infer all possible relationships and categories that might be relevant. These relationships will be used for SPARQL queries, so ensure that every potential relationship is comprehensively included.
Your task is to output a list of all relationships along with their definitions.
General Output Format Example:
User query: "What books did J.K. Rowling write in 2005?"
Expected output:
['written by': 'The action of creating written content, especially books, by an author.', 
 'publication year of': 'The year in which a book was published or made available to the public.']
Do not include any additional explanations or analysis.
The current user query is: "{query}"
            """
    relaQuery= get_deepseekV3(prompt=generateCandidateRelation, query=""""Now,please begin:""")
    print(relaQuery)
    return relaQuery

def load_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

def process_row_Embedding(jsonitem, output_file):
    Entity_id = jsonitem['GoldenEntity']
    relaQuery = llmForRelationGeneralization(jsonitem['Question'])
    retrieve_relation_List = set()
    if not Entity_id:
        print(f"QId为空{Entity_id}")
        return None
    relaJson = getAllRelationOfQID(Entity_id, load_property_data(r'C:\Users\Administrator\Desktop\astroQuery\astroKVB\new_props.json'))

    if relaJson != {}:
        pointing_relations_pid = []
        pointed_relations_pid = []
        for item in relaJson["pointing_relations"]:
            pointing_relations_pid.append(relaJson["pointing_relations"][item])
        for item in relaJson["pointed_relations"]:
            pointed_relations_pid.append(relaJson["pointed_relations"][item])

        pointed_relations, pointedRIDList = queryRelation(relaQuery, pointed_relations_pid, top_k=10)
        for item in pointedRIDList:
            retrieve_relation_List.add(item)
        pointing_relations, pointingRIDList = queryRelation(relaQuery, pointing_relations_pid, top_k=10)

        for item in pointingRIDList:
            retrieve_relation_List.add(item)
        result = {
            'GoldenEntity': jsonitem['GoldenEntity'],
            'Relation': jsonitem['Relation'],
            'RetrieveRelations': list(retrieve_relation_List)
        }
        print(result)
        # 实时写入结果
        with open(output_file, 'a') as f:
            json.dump(result, f)
            f.write('\n')
        return result
    else:
        return None

def process_row_llm(jsonitem, output_file):
    Entity_id = jsonitem['GoldenEntity']
    retrieve_relation_List = set()
    if not Entity_id:
        print(f"QId为空{Entity_id}")
        return None
    relaJson = getAllRelationOfQID(Entity_id, load_property_data(
        r'C:\Users\Administrator\Desktop\astroQuery\astroKVB\new_props.json'))
    if relaJson != {}:
        prompt_get_top6_entities=f"""
        现在请根据问题，从两个后续列表中分别选出3个最可能的关系，并且最相关的关系排在最前面。
            Question:{jsonitem['Question']}
            list1:{relaJson["pointing_relations"]}
            list2:{relaJson["pointed_relations"]}
        请注意你只需输出关系的id即可，请不要输出其他内容。
        参考输出json格式为：
        ["P400", "P1441", "P178", "P156", "P155", "P123"]
        """
        top6_entities=get_deepseekV3(prompt_get_top6_entities,"现在请开始输出：")

        top6_entities=top6_entities.replace("```json","").replace("```","")
        try:
            json_data = json.loads(top6_entities)
        except json.JSONDecodeError:
            print("JSON格式错误")
            return None
        for item in json_data:
            retrieve_relation_List.add(item)
        result = {
            'GoldenEntity': jsonitem['GoldenEntity'],
            'Relation': jsonitem['Relation'],
            'RetrieveRelations': list(retrieve_relation_List)
        }
        # 实时写入结果
        with open(output_file, 'a') as f:
            json.dump(result, f)
            f.write('\n')
        return result
    else:
        return None
def process_row_combine(jsonitem, output_file):
    Entity_id = jsonitem['GoldenEntity']
    relaQuery = llmForRelationGeneralization(jsonitem['Question'])
    retrieve_relation_List = set()
    if not Entity_id:
        print(f"QId为空{Entity_id}")
        return None
    relaJson = getAllRelationOfQID(Entity_id, load_property_data(
        r'C:\Users\Administrator\Desktop\astroQuery\astroKVB\new_props.json'))
    if relaJson != {}:
        pointing_relations_pid = []
        pointed_relations_pid = []
        for item in relaJson["pointing_relations"]:
            pointing_relations_pid.append(relaJson["pointing_relations"][item])
        for item in relaJson["pointed_relations"]:
            pointed_relations_pid.append(relaJson["pointed_relations"][item])

        pointed_relations, pointedRIDList = queryRelation(relaQuery, pointed_relations_pid, top_k=10)
        for item in pointedRIDList:
            retrieve_relation_List.add(item)
        pointing_relations, pointingRIDList = queryRelation(relaQuery, pointing_relations_pid, top_k=10)

        for item in pointingRIDList:
            retrieve_relation_List.add(item)
        new_relaJson= {}
        filted_relaJson= {}
        for item in relaJson["pointing_relations"]:
            new_relaJson[item]= relaJson["pointing_relations"][item]
        for item in relaJson["pointed_relations"]:
            new_relaJson[item]= relaJson["pointed_relations"][item]
        for item in retrieve_relation_List:
            filted_relaJson[item]= new_relaJson[item]
        if filted_relaJson != {}:
            prompt_get_top6_entities = f"""
            现在请根据问题，从后续列表中选出6个最可能的关系，并且最相关的关系排在最前面。
                Question:{jsonitem['Question']}
                list:{filted_relaJson}
            请注意你只需输出关系的id即可，请不要输出其他内容。
            参考输出json格式为：
            ["P400", "P1441", "P178", "P156", "P155", "P123"]
            """
            top6_entities = get_deepseekV3(prompt_get_top6_entities, "现在请开始输出：")
            top6_entities = top6_entities.replace("```json", "").replace("```", "")
            print("Chosed"+top6_entities)
            try:
                json_data = json.loads(top6_entities)
            except json.JSONDecodeError:
                print("JSON格式错误")
                return None
            new_items=set()
            for item in json_data:
                new_items.add(item)
            result = {
                'GoldenEntity': jsonitem['GoldenEntity'],
                'Relation': jsonitem['Relation'],
                'RetrieveRelations': list(new_items)
            }
            # 实时写入结果
            with open(output_file, 'a') as f:
                json.dump(result, f)
                f.write('\n')
            return result
    else:
        return None

if __name__ == '__main__':
    output_file = './test_result/el_new_llm_combine.jsonl'
    jsonData = load_json(r'C:\Users\Administrator\Desktop\astroQuery\wikiQA\component_test\test_result\el_wQ.json')

    # 使用 ThreadPoolExecutor 并行处理
    with ThreadPoolExecutor(max_workers=30) as executor:
        futures = {executor.submit(process_row_Embedding, item, output_file): item for item in jsonData}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing"):
            future.result()  # 这里不需要再存储结果，因为已经实时写入了

    print("Processing completed.")