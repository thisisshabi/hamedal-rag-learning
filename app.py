"""
Nearity 产品技术问答系统（最终版）
启动: streamlit run app.py
"""
import os
import sys

# === 一行加载 API Key 和环境变量（永久方案）===
sys.path.insert(0, r"D:\RAGfile\rag_learning")
from load_key import *  # 必须在所有 langchain 导入之前

import streamlit as st
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.retrievers import MultiQueryRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

# ============== 缓存 ==============
@st.cache_resource
def load_retriever():
    bge_embeddings = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = Chroma(
        persist_directory=r"D:\RAGfile\rag_learning\chroma_db_bge",
        embedding_function=bge_embeddings,
    )

    llm = ChatOpenAI(
        model="qwen-plus",
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

    base_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    multi_query_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever, llm=llm,
    )
    compressor = CrossEncoderReranker(
        model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3"),
        top_n=4,
    )
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=multi_query_retriever,
    )

@st.cache_resource
def load_llm():
    return ChatOpenAI(
        model="qwen-plus",
        api_key=os.environ["DASHSCOPE_API_KEY"],
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )

# ============== 界面 ==============
st.set_page_config(page_title="Nearity 问答", page_icon="🎙️", layout="wide")
st.title("🎙️ Nearity 产品技术问答系统")
st.caption("基于 RAG (bge-m3 + Reranker + Multi-Query)")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "citations" in msg:
            with st.expander("📚 查看参考资料"):
                for c in msg["citations"]:
                    st.markdown(f"- {c}")

if question := st.chat_input("请输入你的问题..."):
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        with st.spinner("检索中..."):
            try:
                retriever = load_retriever()
                llm = load_llm()
                docs = retriever.invoke(question)

                context_parts = []
                citations = []
                for i, doc in enumerate(docs, 1):
                    fname = os.path.basename(doc.metadata.get("source", "?"))
                    page = doc.metadata.get("page", "?")
                    context_parts.append(f"[{i}] {fname} 第{page}页\n{doc.page_content}")
                    citations.append(f"[{i}] {fname} 第{page}页")
                context = "\n\n".join(context_parts)

               template = """你是产品技术助理。回答前先思考。

【思考步骤】
1. 先从资料中提取与问题相关的关键事实
2. 列出这些事实的来源 [1][2] 等
3. 基于这些事实组织答案
4. 资料没有的信息绝对不要补充

【思考区】
相关事实：（这里先写从资料提取的事实）

【资料】
{context}

【问题】{question}

【基于事实的最终答案】"""