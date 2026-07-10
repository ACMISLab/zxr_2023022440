import requests
import json
import yaml
import os

def load_config():
    """加载配置文件"""
    config_path = os.path.join('configs', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def test_bochaai_connection():
    """测试bochaai API连接"""
    config = load_config()
    api_key = config['api_keys']['X_API_KEY']
    
    url = "https://api.bochaai.com/v1/web-search"
    
    payload = json.dumps({
        "query": "天空为什么是蓝色的？",
        "summary": True,
        "count": 3
    })
    
    headers = {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': 'application/json'
    }
    
    print("正在测试API连接...")
    try:
        response = requests.post(url, headers=headers, data=payload, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if data.get("code") == 200 and "data" in data:
            print("API连接成功!")
            print(f"查询: '天空为什么是蓝色的？'")
            
            # 提取搜索结果
            web_pages = data["data"].get("webPages", {}).get("value", [])
            print(f"获取到 {len(web_pages)} 个搜索结果")
            
            # 显示第一个结果的标题和摘要
            if web_pages:
                first_result = web_pages[0]
                print("\n第一个搜索结果:")
                print(f"标题: {first_result.get('name', 'N/A')}")
                print(f"URL: {first_result.get('url', 'N/A')}")
                print(f"摘要: {first_result.get('snippet', 'N/A')[:150]}...")
            
            return True
        else:
            print(f"API返回错误: {data.get('msg', '未知错误')}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"请求失败: {e}")
        return False
    except json.JSONDecodeError:
        print("无法解析API响应")
        return False
    except Exception as e:
        print(f"发生未知错误: {e}")
        return False

if __name__ == "__main__":
    test_bochaai_connection()