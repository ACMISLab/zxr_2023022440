import json
import os

import requests
# 清除代理环境变量
os.environ.pop('HTTP_PROXY', None)
os.environ.pop('HTTPS_PROXY', None)
def entityLinking(query):
    # URL 和查询参数
    url = 'http://210.40.16.205:34156/api/relik'
    params = {
        'text': query,
        'is_split_into_words': 'false',
        'retriever_batch_size': '32',
        'reader_batch_size': '32',
        'return_windows': 'false',
        'use_doc_topic': 'false',
        'annotation_type': 'char',
        'relation_threshold': '0.5'
    }

    # 设置请求头
    headers = {
        'accept': 'application/json'
    }

    # 发送 GET 请求
    response = requests.get(url, params=params, headers=headers)

    # 输出响应内容
    #print(response.json())
    # 遍历 JSON 数据中的每个条目
    # 遍历响应中的每个项目
    candidates_info=[]
    for item in response.json():
        # 检查'candidates'键是否存在并且是字典类型
        if 'candidates' in item and isinstance(item['candidates'], dict) and 'span' in item['candidates']:
            # 遍历每个候选者
            for candidate in item['candidates']['span'][0][0]:
                # 提取需要的信息
                text = candidate.get('text', 'N/A')
                wikidata = candidate.get('metadata', {}).get('wikidata', 'N/A')
                definition = candidate.get('metadata', {}).get('definition', 'N/A')

                # 将提取的信息添加到列表中
                candidates_info.append({
                    'text': text,
                    'wikidata': wikidata,
                    'definition': definition
                })

    # 返回JSON格式的数据
    return json.dumps(candidates_info, ensure_ascii=False, indent=4)

#print(entityLinking("pulsar"))
#如果响应是 JSON 格式，则打印出来


