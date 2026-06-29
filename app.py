import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import streamlit as st
import os
import tempfile
from openai import OpenAI
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# ========== 页面配置 ==========
st.set_page_config(
    page_title="📚 智能文档问答助手",
    page_icon="📚",
    layout="wide"
)

# ========== 标题 ==========
st.title("📚 智能文档问答助手")
st.markdown("上传你的PDF文档，向AI提问任何关于文档的问题")

# ========== 初始化session状态 ==========
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []  # 存储对话历史
if 'retriever' not in st.session_state:
    st.session_state.retriever = None  # 存储检索器
if 'api_key' not in st.session_state:
    st.session_state.api_key = ""  # 存储API Key

# ========== 侧边栏：配置区 ==========
with st.sidebar:
    st.header("⚙️ 配置")

    # API Key输入
    api_key = st.text_input(
        "DeepSeek API Key",
        type="password",
        placeholder="输入你的API密钥...",
        help="在 platform.deepseek.com 获取",
        value=st.session_state.api_key
    )
    if api_key:
        st.session_state.api_key = api_key

    # 文件上传
    uploaded_file = st.file_uploader(
        "上传PDF文档",
        type=['pdf'],
        help="支持PDF格式"
    )

    # 初始化按钮
    if st.button("🚀 初始化系统", type="primary"):
        if not api_key:
            st.error("❌ 请先输入API Key")
        elif not uploaded_file:
            st.error("❌ 请先上传PDF文档")
        else:
            with st.spinner("🔄 正在加载文档和模型（首次约需2分钟）..."):
                try:
                    # 设置环境变量
                    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
                    os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

                    # 配置Embedding模型
                    Settings.embed_model = HuggingFaceEmbedding(
                        model_name="shibing624/text2vec-base-chinese"
                    )
                    Settings.text_splitter = SentenceSplitter(
                        chunk_size=500,
                        chunk_overlap=50
                    )

                    # 保存上传的文件到临时文件
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
                        tmp.write(uploaded_file.getvalue())
                        tmp_path = tmp.name

                    # 加载文档并创建索引
                    loader = SimpleDirectoryReader(input_files=[tmp_path])
                    documents = loader.load_data()
                    index = VectorStoreIndex.from_documents(documents)

                    # 创建检索器
                    st.session_state.retriever = index.as_retriever(similarity_top_k=3)

                    # 清空历史对话
                    st.session_state.chat_history = []

                    # 删除临时文件
                    os.unlink(tmp_path)

                    st.success("✅ 系统初始化成功！可以开始提问了")
                    st.info(f"📄 已加载 {len(documents)} 个文档片段")

                except Exception as e:
                    st.error(f"❌ 初始化失败：{str(e)}")

# ========== 主界面：聊天区 ==========
st.markdown("---")

# 显示聊天历史
chat_container = st.container()
with chat_container:
    if not st.session_state.chat_history:
        st.info("💡 上传文档并初始化后，在这里输入问题开始对话")
    else:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
                # 如果有来源信息，显示在下方
                if "sources" in msg:
                    with st.expander("📌 查看引用来源"):
                        for src in msg["sources"]:
                            st.caption(f"第{src['page']}页: {src['preview']}...")

# ========== 底部输入框 ==========
# 只在系统初始化后才启用
if st.session_state.retriever is not None:
    prompt = st.chat_input("请输入你的问题...")
    if prompt:
        # 显示用户消息
        with st.chat_message("user"):
            st.write(prompt)
        st.session_state.chat_history.append({"role": "user", "content": prompt})

        # 生成回答
        with st.chat_message("assistant"):
            with st.spinner("🔍 检索中..."):
                try:
                    # 1. 检索相关文档
                    nodes = st.session_state.retriever.retrieve(prompt)

                    # 2. 构建上下文
                    context_parts = []
                    sources = []
                    for node in nodes:
                        text = node.node.text
                        page = node.node.metadata.get('page_label', '未知')
                        context_parts.append(f"【来源 第{page}页】\n{text}")
                        sources.append({
                            "page": page,
                            "preview": text[:100].replace('\n', ' ')
                        })
                    context = "\n\n".join(context_parts)

                    # 3. 构建消息（包含历史）
                    messages = [
                        {"role": "system", "content": "你是一个专业的文档问答助手，回答要准确、简洁、有依据。"}
                    ]
                    # 加入最近3轮对话历史
                    for msg in st.session_state.chat_history[-6:]:  # 最近3轮（每轮有user和assistant）
                        messages.append({"role": msg["role"], "content": msg["content"]})
                    # 加入当前问题
                    messages.append({"role": "user", "content": f"【参考资料】\n{context}\n\n【我的问题】\n{prompt}"})

                    # 4. 调用DeepSeek
                    client = OpenAI(
                        api_key=st.session_state.api_key,
                        base_url="https://api.deepseek.com/v1"
                    )
                    response = client.chat.completions.create(
                        model="deepseek-v4-flash",
                        messages=messages,
                        temperature=0.3
                    )

                    answer = response.choices[0].message.content
                    st.write(answer)

                    # 保存回答和来源到历史
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:
                    st.error(f"❌ 生成回答失败：{str(e)}")
else:
    st.chat_input("请先在左侧初始化系统", disabled=True)