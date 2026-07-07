"""
Day 8: bge-m3 + Reranker 命令行版（永久 API Key 版）
"""
import sys
sys.path.insert(0, r"D:\RAGfile\rag_learning")
from load_key import *  # 自动设置 API Key

import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document
from pptx import Presentation

# 加载文档
print("加载文档...")
pdf_dir = r"D:\RAGfile\rag_learning\docs"
all_docs = []
for fname in sorted(os.listdir(pdf_dir)):
    fpath = os.path.join(pdf_dir, fname)
    if fname.lower().endswith(".pdf"):
        try:
            loader = PyPDFLoader(fpath)
            all_docs.extend(loader.load())
        except:
            pass
    elif fname.lower().endswith(".pptx"):
        try:
            prs = Presentation(fpath)
            for i, slide in enumerate(prs.slides):
                slide_text = f"[Slide {i+1}]\n"
                has_content = False
                for shape in slide.shapes:
                    if shape.has_text_frame:
                        for para in shape.text_frame.paragraphs:
                            line = "".join(run.text for run in para.runs).strip()
                            if line:
                                slide_text += line + "\n"
                                has_content = True
                if has_content:
                    all_docs.append(Document(page_content=slide_text, metadata={"source": fpath, "page": i}))
        except:
            pass

chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(all_docs)
print(f"  共 {len(chunks)} chunks")

# bge-m3
bge_embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

# 构建向量库
bge_dir = r"D:\RAGfile\rag_learning\chroma_db_bge"
if os.path.exists(bge_dir):
    shutil.rmtree(bge_dir)

print("构建向量库...")
vectorstore = Chroma.from_documents(
    documents=chunks, embedding=bge_embeddings, persist_directory=bge_dir,
)

# Reranker
compressor = CrossEncoderReranker(
    model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3"),
    top_n=4,
)
retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 20}),
)

# LLM
llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

template = """你是专业的产品技术助理。基于下面资料回答用户问题。
严格基于资料，资料没有就说"资料中没有提到"。

【资料】
{context}

【问题】
{question}

【回答】"""
prompt = ChatPromptTemplate.from_template(template)

def ask(question):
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

print("\n🚀 系统就绪！")
while True:
    q = input("\n💬 问题（quit 退出）: ").strip()
    if not q or q.lower() in ("quit", "exit", "q"):
        break
    print("思考中...")
    print(ask(q))
    print("-" * 60)