import concurrent
import json
import threading
import time
from asyncio import Queue
from concurrent.futures import ThreadPoolExecutor, as_completed

from LLMs.models import getModelResponse
from entitylinking.ELModels import llmForEntityExtract, llmForEntityFilter
from treeQA.astro600Utills import ChromaKnowledgeBase, LogicTree

from treeQA.tree_class.infoBox import infoBox
from treeQA.wikidataUtills import get_wikipedia_title_from_qid, HEADERS, searchWikiID

from treeQA.wikipediaUtills import getWikipediaResultByNV, getWikipediaResultDirect
from treeQA_Config import Chroma_store, article_top_k, RLTop_k



import requests


thread_local = threading.local()
def safe_request(url, params, my_proxies, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = requests.get(url,headers=HEADERS,params=params,proxies=my_proxies)
            response.raise_for_status()  # 如果响应状态码不是200，则抛出HTTPError
            return response.json()
        except (requests.exceptions.ProxyError, requests.exceptions.ConnectionError) as e:
            if attempt < (max_retries - 1):  # i.e. if it's not the last retry
                print(f"Request failed: {e}. Retrying ({attempt + 1}/{max_retries})...")
                time.sleep(2 ** attempt)  # 指数退避
            else:
                raise  # 如果所有重试都失败了，就抛出最后一次异常
    return None  # 如果没有异常抛出，返回None


# 获取wikipedia文本信息
def fetch_wikipedia_text(QID, query, top_k):
    #print("#########QID#########:")

    QID=searchWikiID(QID, 'en',1)
    #print(QID)
    label = get_wikipedia_title_from_qid(QID[0]['id'])
    #print("label,query:")
    #print(label,query)
    if Chroma_store:
        return getWikipediaResultByNV(label, query,top_k=top_k)
    return getWikipediaResultDirect(label, query,top_k=top_k)

def fetch_astroRAG600_text(query, top_k):

    kb = ChromaKnowledgeBase(persist_path=r"C:\Users\Administrator\Desktop\TreeQA\treeQA\chroma_db")
    # print("Query is:")
    # print(query)
    return kb.query(query, top_k)



def getQueryInfo(query, myInfoBox, logicTree, top_k=RLTop_k, source='neo4j'):
    """
    获取查询信息，支持 Wikidata 和 Neo4j 切换，并结合向量数据库进行实体链接增强。
    :param source: 'wikidata' 或 'neo4j'，默认为 'neo4j'
    """
    if source == 'wikidata':
        from entitylinking.ELModels import  linkEntity
        from treeQA.wikidataUtills import relationLinking, getWikidataEntity
    else:
        from entitylinking.astroEL import EntityQueryService
        from treeQA.astro600Utills import relationLinking, getWikidataEntity

    # 定义向量数据库查询任务
    def query_vector_db(search_query):
        try:
            # 使用提供的配置初始化服务
            # 注意：在生产环境中，建议将 Service 初始化放在全局或单例中，避免每次请求都重新加载 DB
            db_path = r'C:\Users\Administrator\Desktop\astroWeaver\data\vectordb'
            api_url = 'http://210.40.16.205:31909'
            collection_name = 'entities'

            service = EntityQueryService(
                vector_db_path=db_path,
                embedding_api_url=api_url,
                collection_name=collection_name
            )
            # 查询相似实体
            return service.query_similar_entities(search_query, top_k=3)
        except Exception as e:
            print(f"Vector DB Query Error: {e}")
            return []

    with ThreadPoolExecutor() as executor:
        # Step 1: Parallel entity extraction
        entity_extract_future = executor.submit(llmForEntityExtract, query, logicTree)
        entity_names=entity_extract_future.result()
        # --- 新增：向量数据库实体检索任务 ---
        # 仅在 Neo4j 模式或需要增强链接时启用
        vector_db_future = None
        json_data=[]
        if source == 'neo4j':
            for entity_name in entity_names:
                vector_db_future = executor.submit(query_vector_db, entity_name)
                vector_results = vector_db_future.result()
                for res in vector_results:
                    # 将向量库返回的格式转换为 linkEntity 的格式
                    # VectorDB: {'id': '...', 'metadata': {'canonical_name': '...', 'original_term': '...'}}
                    # Target: {'text': '...', 'wikidata': '...', 'definition': '...'}
                    metadata = res.get('metadata', {})
                    canonical_name = metadata.get('canonical_name', res.get('id'))
                    original_term = metadata.get('original_term', '')

                    # 避免重复添加（简单的ID检查）
                    if not any(item['wikidata'] == res['id'] for item in json_data):
                        json_data.append({
                            'text': canonical_name,
                            'wikidata': res.get('id'),
                            'definition': f"Entity from VectorDB. Original term: {original_term}"
                        })
        # ----------------------------------
        else:
            entity_linking_future = executor.submit(linkEntity, query)
            entity_linking_result = entity_linking_future.result()
            json_data = json.loads(entity_linking_result)


        entities = entity_extract_future.result()

        # Step 2: Parallel fetching of Entity Info (Wikidata or Neo4j)
        # 注意：这里假设 getWikidataEntity 函数内部已经适配了 source 或者 ID 格式
        entity_results_future = executor.submit(getWikidataEntity, entities)
        entity_results = entity_results_future.result()

        # Merge entity linking results
        for entityLinkingItem in json_data:
            # 避免消耗过多tokens只保留实体定义的第一句话
            definition = entityLinkingItem.get('definition', '')
            first_sentence_end = definition.find('.')
            first_sentence = definition[:first_sentence_end + 1] if first_sentence_end != -1 else definition

            entity_results[entityLinkingItem['wikidata']] = {
                'text': entityLinkingItem['text'],
                'wikidata': entityLinkingItem['text'],
                'definition': first_sentence
            }

        # Step 3: Filter entities
        entityIDs = llmForEntityFilter(entity_results, query, logicTree)

        # Save filtered results
        retrieve_QID = []
        itemInfo_filtered = []
        for entityID in entityIDs:
            if entityID and entityID in entity_results:
                retrieve_QID.append(entityID)
                itemInfo_filtered.append(entity_results[entityID])

        # Step 4: Parallel retrieval of graph content and Wikipedia text

        # 调用 relationLinking (假设该函数已适配 Neo4j/Wikidata)
        retrieve_relation_future = executor.submit(relationLinking, entityIDs, query, entity_results, myInfoBox, top_k,
                                                   logicTree)
        # --- 获取astroRAG600文本 ---
        if source == 'neo4j':
            #print(query)
            futures = [executor.submit(fetch_astroRAG600_text, query, top_k=article_top_k)]
            #print("Get astroRAG 600 text step1!")
            for future in as_completed(futures):
                try:
                    text = future.result()
                    # print("Get astroRAG 600 text!")
                    # print(text)
                    if text:
                        myInfoBox.addText(text)

                except Exception as e:
                    print(f"Error fetching astroRAG600 text: {e}")
        # --- 获取wikipedia文本 ---
        else:
            futures = [executor.submit(fetch_wikipedia_text, QID, query, top_k=article_top_k) for QID in retrieve_QID]
            for future in as_completed(futures):
                try:
                    text = future.result()
                    if text:
                        myInfoBox.addText(text)
                except Exception as e:
                    print(f"Error fetching Wikipedia text: {e}")

        # ----------------------------------------------------

        # 等待关系链接完成并获取结果
        retrieve_relation_List = retrieve_relation_future.result() if retrieve_relation_future else []

    return retrieve_QID, list(retrieve_relation_List)

if __name__ == '__main__':
    query = 'Redshift of Aldebaran?'
    infoBox=infoBox()
    jsonData = {
        'question': query,
        'subQuestions': [
            {
                'question': 'What is the redshift of Aldebaran?',
                'answer': 'The redshift of Aldebaran is 0.01.'
            }
        ]
    }
    lt = LogicTree( jsonData)
    retrieve_QID, retrieve_relation_List = getQueryInfo(query,infoBox,lt,5,"neo4j")
    print(infoBox.textInfo)
    print(infoBox.graphInfo)
    print(retrieve_QID)
    print(retrieve_relation_List)

