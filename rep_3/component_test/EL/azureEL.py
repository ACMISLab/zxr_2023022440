import aiohttp
import asyncio
import os
from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential
from aiohttp import ClientTimeout



# Azure 配置信息
language_key = os.getenv('AZURE_LANGUAGE_KEY', '')
language_endpoint = os.getenv('AZURE_LANGUAGE_ENDPOINT', 'https://el.cognitiveservices.azure.com/')

# 代理配置
PROXY_URL = "http://127.0.0.1:7890"  # 替换为你的代理地址


# Azure 客户端认证
def authenticate_client():
    ta_credential = AzureKeyCredential(language_key)
    text_analytics_client = TextAnalyticsClient(
        endpoint=language_endpoint,
        credential=ta_credential)
    return text_analytics_client


client = authenticate_client()


# 异步获取 Wikidata ID（支持代理）
async def get_wikidata_id_with_proxy(wikipedia_url, retries=3, delay=5):
    """
    从 Wikipedia URL 获取对应的 Wikidata ID，支持代理。

    参数:
    - wikipedia_url (str): Wikipedia 页面 URL。
    - retries (int): 最大重试次数。
    - delay (int): 每次重试之间的间隔时间（秒）。

    返回:
    - str: Wikidata 实体 ID 或 None（如果多次重试失败）。
    """
    for attempt in range(retries):
        try:
            async with aiohttp.ClientSession(
                    timeout=ClientTimeout(total=30),
                    connector=aiohttp.TCPConnector(ssl=False)  # 禁用 SSL 验证（视需求开启）
            ) as session:
                async with session.get(
                        f"https://www.wikidata.org/w/api.php",
                        params={
                            "action": "wbgetentities",
                            "sites": "enwiki",
                            "titles": wikipedia_url.split("/")[-1],
                            "format": "json",
                        },
                        proxy=PROXY_URL  # 使用代理
                ) as response:
                    data = await response.json()
                    entities = data.get("entities", {})
                    return next(iter(entities.keys()), None)
        except Exception as e:
            print(f"Attempt {attempt + 1} failed for {wikipedia_url}: {e}")
            if attempt < retries - 1:
                await asyncio.sleep(delay)
    return None


# 主函数：提取实体并获取 Wikidata ID
async def extract_entities_with_proxy(text):
    try:
        documents = [text]
        result = client.recognize_linked_entities(documents=documents)[0]

        entities = []
        tasks = []

        for entity in result.entities:
            tasks.append(get_wikidata_id_with_proxy(entity.url))
            entities.append({
                "text": entity.name,
                "Wikipedia URL": entity.url,
                "definition": [match.text for match in entity.matches],
                "wikidata": None
            })

        wikidata_ids = await asyncio.gather(*tasks)
        for entity, wikidata_id in zip(entities, wikidata_ids):
            entity["wikidata"] = wikidata_id

        return entities

    except Exception as err:
        raise RuntimeError(f"Error extracting entities: {err}")


# 示例调用
if __name__ == "__main__":
    input_text = """To Catch a Predator was devoted to impersonating people below the age of consent for which in North America varies by what?"""

    entities = asyncio.run(extract_entities_with_proxy(input_text))
    for entity in entities:
        print(entity)
       # print(f"Name: {entity['Name']}, Wikidata ID: {entity['Wikidata ID']}, Text: {entity['Text']}")
