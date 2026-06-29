# ========== 1. 导入 ==========
import os
from openai import OpenAI  # 直接调用DeepSeek API

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# ========== 2. 配置 ==========
API_KEY = "sk-e101abc17f4c428f8501351cffde8f49"

# 设置嵌入模型
Settings.embed_model = HuggingFaceEmbedding(
    model_name="shibing624/text2vec-base-chinese"
)

# 设置文本分割器
Settings.text_splitter = SentenceSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# ========== 3. 加载文档 ==========
print("📖 正在加载PDF文档...")
loader = SimpleDirectoryReader(input_files=["test.pdf"])
documents = loader.load_data()
print(f"✅ 加载完成，共 {len(documents)} 个文档片段")

# ========== 4. 创建向量索引 ==========
print("🧠 正在创建向量索引...")
index = VectorStoreIndex.from_documents(documents)
print("✅ 索引创建完成！")

# ========== 5. 创建检索器 ==========
retriever = index.as_retriever(similarity_top_k=3)

# ========== 6. 初始化DeepSeek客户端 ==========
client = OpenAI(
    api_key=API_KEY,
    base_url="https://api.deepseek.com/v1"
)

# ========== 7. 多轮对话（手动实现记忆） ==========
print("\n🤖 AI助手已就绪！你可以开始提问了（输入 'exit' 退出）")

# 存储对话历史
conversation_history = []

while True:
    question = input("\n👤 你：")
    if question.lower() in ['exit', 'quit', '退出']:
        print("👋 再见！")
        break

    # 步骤1：检索相关文档片段
    print("🔍 检索中...")
    nodes = retriever.retrieve(question)
    context_parts = []
    for i, node in enumerate(nodes):
        text = node.node.text
        page = node.node.metadata.get('page_label', '未知')
        context_parts.append(f"【来源 {i + 1} 第{page}页】\n{text}")
    context = "\n\n".join(context_parts)

    # 步骤2：构建消息列表（包含历史记录）
    messages = [
        {"role": "system", "content": "你是一个专业的文档问答助手，回答要准确、简洁、有依据。请基于提供的参考资料回答问题。"}
    ]

    # 加入最近3轮对话历史（让AI有上下文记忆）
    for hist_q, hist_a in conversation_history[-3:]:
        messages.append({"role": "user", "content": hist_q})
        messages.append({"role": "assistant", "content": hist_a})

    # 加入当前问题和参考资料
    messages.append({"role": "user", "content": f"【参考资料】\n{context}\n\n【我的问题】\n{question}"})

    # 步骤3：调用DeepSeek
    print("🤖 思考中...")
    response = client.chat.completions.create(
        model="deepseek-v4-flash",  # DeepSeek模型名
        messages=messages,
        temperature=0.3
    )

    answer = response.choices[0].message.content
    print(f"\n🤖 AI：{answer}")

    # 步骤4：保存本轮对话到历史
    conversation_history.append((question, answer))