import streamlit as st
import dashscope
from http import HTTPStatus
import json
import pandas as pd
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# ===========================================
# 配置区域
# ===========================================
DEFAULT_API_KEY = "REDACTED_API_KEY"
MODEL_NAME = "deepseek-v3.2"
MAX_WORKERS = 20  # 线程数量


# ===========================================
# 核心功能函数
# ===========================================

def call_qwen_sync(prompt, api_key):
    """同步调用阿里云模型 (用于多线程内部)"""
    dashscope.api_key = api_key
    messages = [
        {'role': 'system', 'content': "You are an expert data analyst. Extract atomic, simple facts."},
        {'role': 'user', 'content': prompt}
    ]
    try:
        response = dashscope.Generation.call(
            model=MODEL_NAME,
            messages=messages,
            result_format='message',
        )
        if response.status_code == HTTPStatus.OK:
            return response.output.choices[0]['message']['content']
        else:
            return f"Error: {response.code} - {response.message}"
    except Exception as e:
        return f"Exception: {str(e)}"


def translate_to_chinese(text, api_key):
    """翻译功能 (仅用于样本测试)"""
    dashscope.api_key = api_key
    prompt = f"Translate the following sentence into simple, direct Chinese:\n\n{text}"
    messages = [
        {'role': 'system', 'content': "You are a professional translator."},
        {'role': 'user', 'content': prompt}
    ]
    try:
        response = dashscope.Generation.call(
            model=MODEL_NAME,
            messages=messages,
            result_format='message',
        )
        if response.status_code == HTTPStatus.OK:
            return response.output.choices[0]['message']['content']
        else:
            return "Translation Error"
    except Exception as e:
        return f"Translation Exception: {str(e)}"


def parse_facts(response_text):
    """解析结果"""
    lines = response_text.strip().split('\n')
    facts = []
    for line in lines:
        clean_line = line.strip()
        if clean_line.startswith('-') or clean_line.startswith('*'):
            clean_line = clean_line[1:].strip()
        if len(clean_line) > 5:
            facts.append(clean_line)
    return facts[:3]


def get_extraction_prompt(text):
    """获取抽取提示词 (原子化 + 指代消解 + 绝对时间)"""
    return (
        f"Read the following text and extract exactly 3 **atomic** and **simple** factual statements.\n"
        f"CRITICAL REQUIREMENTS:\n"
        f"1. **One Detail Per Sentence**: Do NOT combine multiple facts. Keep sentences short. (e.g., 'X was discovered by Y' is better than 'X was discovered by Y in Z on date D').\n"
        f"2. **Resolve Pronouns**: Replace 'It', 'The body', 'He' with the specific entity name (e.g., 'Belopolskya').\n"
        f"3. **No Relative Time**: Use specific dates or absolute context (e.g., 'on September 13, 1923' instead of '8 nights later').\n"
        f"4. Format: A simple list with dashes (-).\n\n"
        f"Text:\n{text}"
    )


def process_segment_task(args):
    """单个任务的处理函数 (用于线程池)"""
    index, text, api_key = args
    prompt = get_extraction_prompt(text)
    result_text = call_qwen_sync(prompt, api_key)

    extracted_facts = []
    if "Error" not in result_text and "Exception" not in result_text:
        facts = parse_facts(result_text)
        for fact in facts:
            extracted_facts.append({
                "ID": index + 1,
                "Fact": fact
            })
    return extracted_facts


# ===========================================
# Streamlit 界面逻辑
# ===========================================

st.set_page_config(page_title="智能事实抽取助手", layout="wide")

st.title("🌌 天文文本事实抽取系统 (多线程极速版)")
st.markdown(f"当前模型: **{MODEL_NAME}** | 线程数: **{MAX_WORKERS}** | 目标: **1500** 条事实")

# 侧边栏
with st.sidebar:
    st.header("设置")
    api_key = st.text_input("DashScope API Key", value=DEFAULT_API_KEY, type="password")
    max_facts_limit = st.number_input("最大事实数量限制", value=1500, step=100)

    st.divider()
    if st.button("生成测试用 JSON 文件"):
        test_data = [
                        "Belopolskya (minor planet designation: 1004 Belopolskya) is a dark Cybele asteroid. It was named for Russian astrophysicist Aristarkh Belopolsky.",
                        "Belopolskya was discovered on 5 September 1923. Eight nights later, the body was independently discovered by Karl Reinmuth.",
                        "It orbits the Sun at a distance of 3.1–3.7 AU once every 6 years. Its orbit has an eccentricity of 0.09."
                    ] * 50  # 增加数据量以测试多线程
        with open("test_data.json", "w", encoding="utf-8") as f:
            json.dump(test_data, f, ensure_ascii=False, indent=2)
        st.success("已生成 'test_data.json'")

# 主界面
uploaded_file = st.file_uploader("上传 JSON 文件", type=["json"])

if uploaded_file is not None:
    try:
        file_content = json.load(uploaded_file)
        st.success(f"文件读取成功！共包含 {len(file_content)} 段文本。")

        if 'extracted_data' not in st.session_state:
            st.session_state.extracted_data = []
        if 'is_processing' not in st.session_state:
            st.session_state.is_processing = False
        if 'sample_facts' not in st.session_state:
            st.session_state.sample_facts = []

        col1, col2 = st.columns([1, 4])
        with col1:
            sample_btn = st.button("✨ 抽取10个样本并翻译", disabled=st.session_state.is_processing)
            start_btn = st.button("🚀 开始全量抽取 (多线程)", type="primary", disabled=st.session_state.is_processing)

        # ==========================
        # 样本测试逻辑 (单线程，带翻译)
        # ==========================
        if sample_btn:
            st.session_state.is_processing = True
            st.session_state.sample_facts = []
            progress_text = st.empty()

            facts_collected = 0
            for i, text_segment in enumerate(file_content):
                if facts_collected >= 10: break
                progress_text.text(f"正在分析第 {i + 1} 段文本...")

                original_cn = translate_to_chinese(text_segment, api_key)
                prompt = get_extraction_prompt(text_segment)
                result_text = call_qwen_sync(prompt, api_key)

                if "Error" not in result_text:
                    facts = parse_facts(result_text)
                    for fact in facts:
                        fact_cn = translate_to_chinese(fact, api_key)
                        st.session_state.sample_facts.append({
                            "原文 (English)": text_segment,
                            "原文 (中文翻译)": original_cn,
                            "抽取的事实 (English)": fact,
                            "抽取的事实 (中文翻译)": fact_cn
                        })
                        facts_collected += 1
                        if facts_collected >= 10: break

            progress_text.empty()
            st.session_state.is_processing = False

        if st.session_state.sample_facts:
            st.subheader("🔮 样本抽取效果对照表")
            st.dataframe(pd.DataFrame(st.session_state.sample_facts), use_container_width=True)

        # ==========================
        # 全量抽取逻辑 (多线程)
        # ==========================
        st.divider()
        st.subheader("📋 实时抽取结果监控")
        progress_bar = st.progress(0)
        status_text = st.empty()
        metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
        table_placeholder = st.empty()

        if start_btn:
            st.session_state.is_processing = True
            st.session_state.extracted_data = []

            total_facts = 0
            processed_segments = 0

            # 准备任务列表
            tasks = []
            for i, text in enumerate(file_content):
                tasks.append((i, text, api_key))

            # 开启线程池
            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                # 提交所有任务
                # 注意：这里我们提交所有任务，但在获取结果时如果达到数量限制会提前停止
                futures = [executor.submit(process_segment_task, task) for task in tasks]

                # 实时获取结果
                for future in as_completed(futures):
                    if total_facts >= max_facts_limit:
                        # 达到目标，停止处理后续结果
                        # 注意：已提交的线程可能还在运行，但我们不再收集结果
                        executor.shutdown(wait=False, cancel_futures=True)
                        break

                    try:
                        result_facts = future.result()
                        if result_facts:
                            # 将新事实加入总列表
                            # 截断以防止超出太多
                            remaining_slots = max_facts_limit - total_facts
                            facts_to_add = result_facts[:remaining_slots]

                            st.session_state.extracted_data.extend(facts_to_add)
                            total_facts += len(facts_to_add)

                        processed_segments += 1

                        # UI 更新逻辑 (每处理5个任务更新一次，避免界面卡顿)
                        if processed_segments % 5 == 0 or total_facts >= max_facts_limit:
                            progress = min(total_facts / max_facts_limit, 1.0)
                            progress_bar.progress(progress)
                            status_text.text(
                                f"多线程处理中... 已完成 {processed_segments} 个段落 | 获取 {total_facts} 条事实")

                            metrics_col1.metric("已处理段落", processed_segments)
                            metrics_col2.metric("已抽取事实", total_facts)
                            metrics_col3.metric("剩余目标", max(0, max_facts_limit - total_facts))

                            # 更新表格
                            df = pd.DataFrame(st.session_state.extracted_data)
                            table_placeholder.dataframe(df.tail(10), use_container_width=True)

                    except Exception as e:
                        print(f"Task Error: {e}")

            st.session_state.is_processing = False
            st.success(f"✅ 抽取完成！共获取 {len(st.session_state.extracted_data)} 条事实。")
            final_df = pd.DataFrame(st.session_state.extracted_data)
            table_placeholder.dataframe(final_df, use_container_width=True)

    except Exception as e:
        st.error(f"处理出错: {e}")

# 下载区域
if 'extracted_data' in st.session_state and st.session_state.extracted_data:
    st.divider()
    df_download = pd.DataFrame(st.session_state.extracted_data)
    csv = df_download.to_csv(index=False).encode('utf-8')
    st.download_button("下载 CSV", csv, "facts.csv", "text/csv")
    json_str = df_download.to_json(orient="records", force_ascii=False, indent=2)
    st.download_button("下载 JSON", json_str, "facts.json", "application/json")