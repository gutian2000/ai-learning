# ========== 1. 导入（适配新版v0.14）==========
import os

from llama_index.core.indices.vector_store.retrievers import retriever

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 使用清华镜像
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core import Document
from openai import OpenAI 

# ========== 2. 配置 ==========
API_KEY = "sk-e101abc17f4c428f8501351cffde8f49"  # ⚠️ 改成你的真实密钥

# 设置嵌入模型（用于将文本转为向量）
Settings.embed_model = HuggingFaceEmbedding(
    model_name="shibing624/text2vec-base-chinese"
)

# 设置文本分割器
Settings.text_splitter = SentenceSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# 设置LLM（用DeepSeek API）
# Settings.llm = OpenAI(
#     model="deepseek-v4-flash",
#     api_key="sk-e101abc17f4c428f8501351cffde8f49",
#     api_base="https://api.deepseek.com/v1",
#     temperature=0.3
# )

# ========== 3. 加载文档 ==========
print("📖 正在加载PDF文档...")
# 确保 D:\ai_learning\test.pdf 存在
loader = SimpleDirectoryReader(input_files=["test.pdf"])
documents = loader.load_data()
print(f"✅ 加载完成，共 {len(documents)} 个文档片段")

# ========== 4. 创建向量索引 ==========
print("🧠 正在创建向量索引（首次运行需下载模型，约2分钟）...")
index = VectorStoreIndex.from_documents(documents)
print("✅ 索引创建完成！")

# ========== 5. 创建问答引擎 ==========
retriever = index.as_retriever(similarity_top_k=3)  # 检索最相关的3个片段

# ========== 6. 提问 ==========
question = "这个文档主要讲了什么内容？"
print(f"\n❓ 问题：{question}")

print("🔍 正在检索相关文档片段...")
nodes = retriever.retrieve(question)

# 组合上下文
context_parts = []
for i, node in enumerate(nodes):
    text = node.node.text
    page = node.node.metadata.get('page_label', '未知')
    context_parts.append(f"【来源 {i+1} 第{page}页】\n{text}")
context = "\n\n".join(context_parts)

# 调用DeepSeek
print("🤖 正在调用DeepSeek API生成回答...")
client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com/v1")
response = client.chat.completions.create(
    model="deepseek-v4-flash",
    messages=[
        {"role": "system", "content": "你是一个严谨的文档问答助手。请基于提供的参考资料回答问题。"},
        {"role": "user", "content": f"【参考资料】\n{context}\n\n【我的问题】\n{question}"}
    ],
    temperature=0.3
)

# 输出结果
print("\n" + "="*50)
print("📝 最终回答：")
print(response.choices[0].message.content)
print("="*50)