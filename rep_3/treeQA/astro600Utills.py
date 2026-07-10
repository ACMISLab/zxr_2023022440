import json
import asyncio
from neo4j import AsyncGraphDatabase

# ================= 项目依赖导入 =================
from LLMs.models import getModelResponse
from treeQA.tree_class.embeddingModels import treeQAEmbeddings
from treeQA.tree_class.infoBox import infoBox

try:
    from treeQA.tree_class.logicTree import LogicTree
except ImportError:
    print("Warning: Using local LogicTree definition.")


    class LogicTree:
        def __init__(self, data):
            self.data = data
            self.tokenCount = 0

# ================= 配置区域 =================
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "123456789"

NODE_ID_KEY = "id"
NODE_NAME_KEY = "name"
GENERIC_REL_TYPE = "RELATED_TO"
REL_TYPE_PROP = "type"
# ===========================================

# ================= 全局异步环境 =================
try:
    loop = asyncio.get_event_loop()
except RuntimeError:
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

driver = AsyncGraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def run_async(coro):
    if loop.is_running():
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return future.result()
    return loop.run_until_complete(coro)


def close_resources():
    run_async(driver.close())


# ---------------------------------------------------------------------------
# 1. 基础查询功能
# ---------------------------------------------------------------------------

async def searchEntityID_Async(query, limit=2):
    cql = f"""
    MATCH (n)
    WHERE toLower(n.{NODE_NAME_KEY}) CONTAINS toLower($search_text)
    RETURN n.{NODE_ID_KEY} as id, n.{NODE_NAME_KEY} as label, n.definition as description
    LIMIT $limit
    """
    results = []
    try:
        async with driver.session() as session:
            result = await session.run(cql, search_text=query, limit=limit)
            async for record in result:
                results.append({
                    "id": record["id"],
                    "label": record["label"],
                    "description": record.get("description", "")
                })
    except Exception as e:
        print(f"Search Error: {e}")
    return results


def searchWikiID(query, language='en', limit=2):
    return run_async(searchEntityID_Async(query, limit))


async def getEntityInfo_Async(entityLabels):
    results = {}
    for item in entityLabels:
        search_res = await searchEntityID_Async(item)
        if search_res:
            for tempItem in search_res:
                eid = tempItem.get('id')
                label = tempItem.get('label')
                description = tempItem.get('description')
                if label:
                    results[eid] = {'text': label, 'wikidata': eid, 'definition': description}
    return results


def getWikidataEntity(entityLabels):
    return run_async(getEntityInfo_Async(entityLabels))


# ---------------------------------------------------------------------------
# 2. 关系获取功能
# ---------------------------------------------------------------------------

async def getAllRelationOfID_Async(node_id):
    cql_props = f"""
    MATCH (n {{ {NODE_ID_KEY}: $id }})
    RETURN [key IN keys(n) WHERE NOT key IN $excluded] AS prop_keys
    """

    cql_pointed_edges = f"""
    MATCH (n {{ {NODE_ID_KEY}: $id }})-[r:{GENERIC_REL_TYPE}]->(m)
    WHERE r.{REL_TYPE_PROP} IS NOT NULL
    RETURN DISTINCT r.{REL_TYPE_PROP} as rel_type
    """

    cql_pointing_edges = f"""
    MATCH (m)-[r:{GENERIC_REL_TYPE}]->(n {{ {NODE_ID_KEY}: $id }})
    WHERE r.{REL_TYPE_PROP} IS NOT NULL
    RETURN DISTINCT r.{REL_TYPE_PROP} as rel_type
    """

    pointed_map = {}
    pointing_map = {}
    excluded_keys = [NODE_ID_KEY, NODE_NAME_KEY, "definition", "elementId", "labels"]

    async with driver.session() as session:
        # A. 属性
        result_props = await session.run(cql_props, id=node_id, excluded=excluded_keys)
        record_props = await result_props.single()
        if record_props:
            for k in record_props["prop_keys"]:
                pointed_map[k] = "PROPERTY"

        # B. 出边
        result_pointed = await session.run(cql_pointed_edges, id=node_id)
        async for record in result_pointed:
            r_type = record["rel_type"]
            pointed_map[r_type] = "RELATION"

        # C. 入边
        result_pointing = await session.run(cql_pointing_edges, id=node_id)
        async for record in result_pointing:
            r_type = record["rel_type"]
            pointing_map[r_type] = "RELATION"

    return {
        "pointing_relations": pointing_map,
        "pointed_relations": pointed_map
    }


def getAllRelationOfQID(QID, property_data=None):
    return run_async(getAllRelationOfID_Async(QID))


# ---------------------------------------------------------------------------
# 3. 关系值获取功能 (关键修复：独立 Session)
# ---------------------------------------------------------------------------

def format_edge_value(target_name, edge_props):
    if not edge_props:
        return target_name
    ignore_props = {REL_TYPE_PROP, "source_id", "elementId", "id"}
    context_parts = []
    for k, v in edge_props.items():
        if k not in ignore_props and v:
            context_parts.append(f"{k}: {v}")
    if context_parts:
        return f"{target_name} ({', '.join(context_parts)})"
    return target_name


# 修复：移除 session 参数，内部创建 session
async def fetch_node_property(entity_code, prop_key):
    #print(f"   [DEBUG] Fetching PROPERTY: {prop_key} for ID: {entity_code}")
    cql = f"""
    MATCH (n {{ {NODE_ID_KEY}: $id }})
    WHERE n.`{prop_key}` IS NOT NULL
    RETURN n.`{prop_key}` as val
    """
    try:
        # 每个并发任务使用独立的 session
        async with driver.session() as session:
            result = await session.run(cql, id=entity_code)
            record = await result.single()
            if record:
                val = str(record["val"])
                #print(f"   [DEBUG] -> Found Value: {val[:50]}...")
                return val

    except Exception as e:
        print(f"   [DEBUG] Error fetching property {prop_key}: {e}")
    return None


# 修复：移除 session 参数，内部创建 session
async def fetch_edge_relation(entity_code, rel_type, pointing):
    direction = "INCOMING" if pointing else "OUTGOING"
    #print(f"   [DEBUG] Fetching RELATION ({direction}): {rel_type} for ID: {entity_code}")

    if not pointing:
        cql = f"""
        MATCH (n {{ {NODE_ID_KEY}: $id }})-[r:{GENERIC_REL_TYPE}]->(m)
        WHERE r.{REL_TYPE_PROP} = $rel_type
        RETURN m.{NODE_NAME_KEY} as target_name, properties(r) as edge_props
        LIMIT 10
        """
    else:
        cql = f"""
        MATCH (m)-[r:{GENERIC_REL_TYPE}]->(n {{ {NODE_ID_KEY}: $id }})
        WHERE r.{REL_TYPE_PROP} = $rel_type
        RETURN m.{NODE_NAME_KEY} as target_name, properties(r) as edge_props
        LIMIT 10
        """

    try:
        # 每个并发任务使用独立的 session
        async with driver.session() as session:
            result = await session.run(cql, id=entity_code, rel_type=rel_type)
            values = []
            async for record in result:
                target = record["target_name"]
                props = record["edge_props"]
                values.append(format_edge_value(target, props))

            if values:
                res_str = "; ".join(values)
                #print(f"   [DEBUG] -> Found Relations: {res_str[:50]}...")
                return res_str

    except Exception as e:
        print(f"   [DEBUG] Error fetching edge {rel_type}: {e}")
    return None


async def getAnswerOfRelation(json_data, relation_meta_map):
    updated_entities = {}
    # 修复：这里不再创建 session，而是让子任务自己管理
    tasks = []

    for entity_code, entity in json_data.items():
        entity_meta = relation_meta_map.get(entity_code, {})
        pointed_meta = entity_meta.get("pointed_relations", {})

        for relation in entity['pointed_relations']:
            rel_id = relation['id']
            rel_type = pointed_meta.get(rel_id)

            if rel_type == "PROPERTY":
                # 调用时不传 session
                task = asyncio.create_task(fetch_node_property(entity_code, rel_id))
                tasks.append((entity_code, relation, task))
            elif rel_type == "RELATION":
                task = asyncio.create_task(fetch_edge_relation(entity_code, rel_id, pointing=False))
                tasks.append((entity_code, relation, task))
            else:
                print(f"   [WARNING] Unknown type for relation '{rel_id}'. Meta says: {rel_type}")

        for relation in entity['pointing_relations']:
            rel_id = relation['id']
            task = asyncio.create_task(fetch_edge_relation(entity_code, rel_id, pointing=True))
            tasks.append((entity_code, relation, task))

    for entity_code, relation, task in tasks:
        relation_value = await task
        if relation_value:
            relation.update({'value': relation_value})

        if entity_code not in updated_entities:
            updated_entities[entity_code] = json_data[entity_code]

    return updated_entities


def getRelationValue(json_data, relation_meta_map):
    return run_async(getAnswerOfRelation(json_data, relation_meta_map))


# ---------------------------------------------------------------------------
# 4. 核心逻辑
# ---------------------------------------------------------------------------

def load_property_data(file_path): return {}


def relationLinking(entityIDs, question, itemInfo, myInfoBox, top_k, logicTree):
    InfoByEntity = {}
    retrieve_relation_List = set()
    RELATION_META_MAP = {}

    for QId in entityIDs:
        if not QId: continue
        if QId not in InfoByEntity: InfoByEntity[QId] = {}

        relaJson = getAllRelationOfQID(QId)
        RELATION_META_MAP[QId] = relaJson

        #print(f"[DEBUG] All Relations for {QId}: {list(relaJson['pointed_relations'].keys())[:5]}...")

        if relaJson != {}:
            prompt_get_top6_rela = f"""
            现在请根据info，从两个后续列表中分别选出{top_k}个最可能与之相关的关系，并且最相关的关系排在最前面。
                info:{question}
                pointed_relations:{list(relaJson["pointed_relations"].keys())}
                pointing_relations:{list(relaJson["pointing_relations"].keys())}
            请注意你只需输出关系的id即可，请不要输出其他内容。
            参考输出json格式为：
            {{
                "pointed_relations":["relation_A", "relation_B"],
                "pointing_relations":["relation_C"]
            }}
            Please just output json format content, do not output any analysis text.
            """

            top6_entities, tokenCount = getModelResponse(prompt_get_top6_rela, "Now begin output：")
            logicTree.tokenCount += tokenCount

            top6_entities = top6_entities.replace("```json", "").replace("```", "").strip()
            try:
                json_data = json.loads(top6_entities)
            except:
                json_data = {"pointed_relations": [], "pointing_relations": []}

            pointed_relations = []
            pointing_relations = []

            for item in json_data.get("pointed_relations", []):
                if item in relaJson["pointed_relations"]:
                    pointed_relations.append({"id": item, "label": item})
                    retrieve_relation_List.add(item)
            for item in json_data.get("pointing_relations", []):
                if item in relaJson["pointing_relations"]:
                    pointing_relations.append({"id": item, "label": item})
                    retrieve_relation_List.add(item)

            if QId in itemInfo:
                InfoByEntity[QId]['label'] = itemInfo[QId]['text']
                InfoByEntity[QId]['definition'] = itemInfo[QId].get('definition', '')
            else:
                InfoByEntity[QId]['label'] = QId
                InfoByEntity[QId]['definition'] = ""

            InfoByEntity[QId]['pointed_relations'] = pointed_relations
            InfoByEntity[QId]['pointing_relations'] = pointing_relations
            print(f"Linking {len(pointed_relations) + len(pointing_relations)} relations for {QId}!")

    try:
        answersInfo = getRelationValue(InfoByEntity, RELATION_META_MAP)
    except Exception as e:
        answersInfo = InfoByEntity
        print(f"Error in getRelationValue: {e}")
        import traceback
        traceback.print_exc()

    infos = {
        "pointed": [],
        "pointing": []
    }

    for item in answersInfo:
        entityName = InfoByEntity[item]['label']

        for pointed_relation in answersInfo[item]["pointed_relations"]:
            if "value" in pointed_relation:
                triple = {
                    "head": entityName,
                    "relation": pointed_relation["label"],
                    "tail": pointed_relation["value"]
                }
                infos["pointed"].append(triple)
            else:
                print(f"   [DEBUG] Missing value for relation: {pointed_relation['label']}")

        for pointing_relation in answersInfo[item]["pointing_relations"]:
            if "value" in pointing_relation:
                triple = {
                    "head": pointing_relation["value"],
                    "relation": pointing_relation["label"],
                    "tail": entityName
                }
                infos["pointing"].append(triple)

    myInfoBox.addGraph(json_array=infos)
    return retrieve_relation_List


def get_wikipedia_title_from_qid(qid, language='en'):
    res = searchWikiID(qid, limit=1)
    if res: return res[0]['label']
    return None


import chromadb
import json
import os
import numpy as np
from typing import Union, TypeVar, Protocol, List

# ================= 1. 你的自定义 Embedding 定义 =================
from chromadb.api.types import Images
from chromadb import Documents, Embeddings

# 假设你的项目结构中有这个模块，如果路径不同请修改 import
try:
    from embedding.embeddingModel import getEmbeddings
except ImportError:
    print("警告: 未找到 'embedding.embeddingModel' 模块。")
    print("请确保你的项目中存在该文件，或者在此处替换为临时的 mock 函数以供测试。")


    # 为了防止代码直接崩溃，这里定义一个 Mock 函数 (仅用于演示，实际运行时请确保上面的 import 成功)
    def getEmbeddings(texts):
        # 返回随机向量用于测试流程 (假设维度为 768)
        return [np.random.rand(768).tolist() for _ in texts]

# Define Embeddable as a union of Documents and Images
Embeddable = Union[Documents, Images]

# D is a type variable that can be either Documents or Images
D = TypeVar("D", bound=Embeddable, contravariant=True)


# Define the EmbeddingFunction protocol
class EmbeddingFunction(Protocol[D]):
    def __call__(self, input: D) -> Embeddings:
        ...


class treeQAEmbeddings(EmbeddingFunction[Documents]):
    def __call__(self, input: Documents) -> Embeddings:
        # Convert input to list if it's a single document (string)
        if isinstance(input, str):
            input = [input]  # Ensure it's in list format
        elif not isinstance(input, list):
            raise ValueError("Input should be a list of strings or a single string.")

        # 调用你外部定义的 getEmbeddings
        return getEmbeddings(input)


# ================= 2. ChromaDB 管理类 =================

class ChromaKnowledgeBase:
    def __init__(self, collection_name="wiki_data", persist_path="./chroma_db"):
        """
        初始化 ChromaDB，使用自定义的 treeQAEmbeddings
        """
        self.client = chromadb.PersistentClient(path=persist_path)

        # 实例化你提供的自定义 Embedding 函数类
        self.custom_ef = treeQAEmbeddings()

        # 创建或获取集合
        # 注意：这里传入 embedding_function=self.custom_ef
        # metadata={"hnsw:space": "cosine"} 确保计算余弦距离
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.custom_ef,
            metadata={"hnsw:space": "cosine"}
        )

    def split_text(self, text, max_tokens=500):
        """
        按大约 500 tokens 切分文本。
        粗略估算：1 token ≈ 4 chars -> 500 tokens ≈ 2000 chars
        """
        if not text:
            return []

        chunk_size = max_tokens * 4
        chunks = []

        # 简单的切分逻辑
        for i in range(0, len(text), chunk_size):
            chunks.append(text[i:i + chunk_size])

        return chunks

    def ingest_from_file(self, file_path):
        """
        读取指定 JSON 文件并存入 ChromaDB
        """
        if not os.path.exists(file_path):
            print(f"错误：找不到文件 {file_path}")
            return

        print(f"正在读取文件: {file_path} ...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)
        except Exception as e:
            print(f"读取文件失败: {e}")
            return

        documents = []
        metadatas = []
        ids = []

        print(f"加载成功，开始处理 {len(json_data)} 条数据...")

        for key, content in json_data.items():
            # 1. 提取标题 (逻辑：取 _wikidata 前的内容，或者前30字符)
            if "_wikidata" in content:
                title = content.split("_wikidata")[0].strip()
            else:
                title = content.split("_")[0].strip()

            # 2. 切分文本 (限制 500 tokens)
            chunks = self.split_text(content, max_tokens=500)

            for idx, chunk in enumerate(chunks):
                # 构造唯一 ID
                chunk_id = f"{key}_{idx}"

                documents.append(chunk)
                ids.append(chunk_id)
                metadatas.append({
                    "title": title,
                    "original_id": key,
                    "chunk_index": idx
                })

        # 3. 批量写入
        if documents:
            print(f"正在调用自定义 Embedding 模型并存入数据库 (共 {len(documents)} 个切片)...")
            # 为了避免一次性请求过大导致 API 报错，建议分批处理
            batch_size = 5  # 根据你的 getEmbeddings 性能调整，通常 API 限制较大
            total_docs = len(documents)

            for i in range(0, total_docs, batch_size):
                end = min(i + batch_size, total_docs)
                print(f"处理批次 {i} 到 {end} ...")
                self.collection.add(
                    documents=documents[i:end],
                    metadatas=metadatas[i:end],
                    ids=ids[i:end]
                )

            print("数据入库完成！")
        else:
            print("文件中没有有效数据。")

    def query(self, query_text, top_k=3):
        """
        查询接口
        返回格式严格匹配: [{"id":..., "title":..., "content":..., "similarity":...}]
        """
        # 执行查询 (Chroma 会自动调用 treeQAEmbeddings 处理 query_text)
        results = self.collection.query(
            query_texts=[query_text],
            n_results=top_k
        )

        formatted_results = []

        # 检查是否有结果
        if not results['ids'] or not results['ids'][0]:
            return []

        # 格式化结果
        count = len(results['ids'][0])
        for i in range(count):
            # Chroma 返回的是 Cosine Distance
            # Similarity = 1 - Distance
            distance = results['distances'][0][i]
            similarity = 1 - distance

            item = {
                "id": results['ids'][0][i],
                "title": results['metadatas'][0][i].get("title", "Unknown"),
                "content": results['documents'][0][i],
                "similarity": float(similarity)
            }
            formatted_results.append(item)
        print("#####################")
        print(f"{query_text}:get {len(formatted_results)} results.")
        return formatted_results


# ================= 主程序入口 =================

if __name__ == "__main__":
    # 1. 初始化知识库 (会自动加载 treeQAEmbeddings)
    kb = ChromaKnowledgeBase()

    # # 2. 指定文件路径
    # json_file_path = r"C:\Users\Administrator\Downloads\self_rag_corpus.json"
    #
    # # 3. 数据入库
    # # 第一次运行时取消注释下面这行。数据持久化后，以后可以注释掉。
    # kb.ingest_from_file(json_file_path)

    # 4. 测试查询
    test_query = "What is the rotation frequency, in rotations per day, of asteroid 2006 RH120?"
    print(f"\n正在查询: {test_query}")

    # 获取结果
    search_results = kb.query(test_query, top_k=2)

    # 5. 打印结果 (验证格式)
    print("\n=== 查询结果 ===")
    for res in search_results:
        print(res)