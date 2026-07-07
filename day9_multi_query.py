"""
Day 9: Multi-Query Retrieval（多角度查询改写）
原理：让 LLM 把用户问题生成 3 个不同角度的查询，分别检索后合并去重
"""
import os
from load_key import *  # 一行搞定，自动设置所有环境变量
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.retrievers import MultiQueryRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers import ContextualCompressionRetriever
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

if "DASHSCOPE_API_KEY" not in os.environ:
    raise RuntimeError("请先 export DASHSCOPE_API_KEY=***")

# ============== 加载向量库（复用 Day 8 的） ==============
print("=" * 60)
print("Step 1: 加载 bge-m3 向量库")
print("=" * 60)

bge_embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)
vectorstore = Chroma(
    persist_directory=r"D:\RAGfile\rag_learning\chroma_db_bge",
    embedding_function=bge_embeddings,
)
print("  ✓ 向量库加载完成")

# ============== LLM ==============
llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# ============== Multi-Query Retriever ==============
print("\n" + "=" * 60)
print("Step 2: Multi-Query Retriever")
print("=" * 60)

# MultiQueryRetriever 内部会自动让 LLM 生成多个查询
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=llm,
)

print("  ✓ Multi-Query Retriever 组装完成")
print("    (内部会用 LLM 把你的问题生成 3 个不同角度的查询)")

# 加 Reranker 精排
compressor = CrossEncoderReranker(
    model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3"),
    top_n=4,
)
retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=multi_query_retriever,
)
print("  ✓ + Reranker 精排")

# ============== 问答 Prompt ==============
template = """你是专业的产品技术助理。基于下面资料回答用户问题。

【要求】
1. 严格基于资料回答，不要编造
2. 资料没有就说"资料中没有提到"
3. 引用处用 [1][2] 编号标注

【资料】
{context}

【问题】
{question}

【回答】"""
prompt = ChatPromptTemplate.from_template(template)

def ask(question, verbose=False):
    if verbose:
        # 调试模式：让 MultiQueryRetriever 把生成的多个查询打印出来
        from langchain.retrievers.multi_query import logger as mq_logger
        import logging
        logging.basicConfig()
        logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.INFO)

    docs = retriever.invoke(question)

    context_parts = []
    citations = []
    for i, doc in enumerate(docs, 1):
        fname = os.path.basename(doc.metadata.get("source", "?"))
        page = doc.metadata.get("page", "?")
        context_parts.append(f"[{i}] {fname} 第{page}页\n{doc.page_content}")
        citations.append(f"  [{i}] {fname} 第{page}页")
    context = "\n\n".join(context_parts)
    response = llm.invoke(prompt.format(context=context, question=question))
    return f"{response.content}\n\n【参考资料】\n" + "\n".join(citations)

# ============== 问答循环 ==============
print("\n" + "=" * 60)
print("🚀 Day 9 RAG 系统就绪！")
print("=" * 60)
print("试试这些'答不上来'类型的问题：")
print("  - 老板让我给 10 人会议室配一套，怎么选？")
print("  - 我们公司想从 Jabra 换到你们的方案")
print("  - 客户说摄像头卡顿怎么办？")
print("  - 个人直播入门有什么推荐？")

while True:
    q = input("\n💬 你的问题（quit 退出 / v 切换调试模式）: ").strip()
    if not q or q.lower() in ("quit", "exit", "q"):
        break
    print("思考中...")
    try:
        result = ask(q)
        print(result)
    except Exception as e:
        print(f"❌ 出错: {e}")
    print("-" * 60)