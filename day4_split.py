import os
from load_key import *  # 一行搞定，自动设置所有环境变量
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. 加载 PDF
pdf_path = r"D:\RAGfile\rag_learning\docs\test.pdf"
loader = PyPDFLoader(pdf_path)
pages = loader.load()

print(f"原始 PDF: {len(pages)} 页")

# 2. 切成小块
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # 每块最多 500 字
    chunk_overlap=50,    # 相邻块重叠 50 字
)

chunks = text_splitter.split_documents(pages)
print(f"切分后: {len(chunks)} 个 chunk")

# 3. 看几个 chunk 长什么样
print("\n" + "=" * 60)
print("第 1 个 chunk：")
print("=" * 60)
print(chunks[0].page_content)
print("\n元数据:", chunks[0].metadata)

print("\n" + "=" * 60)
print(f"第 {len(chunks)//2} 个 chunk（中间那个）：")
print("=" * 60)
print(chunks[len(chunks)//2].page_content)
print("\n元数据:", chunks[len(chunks)//2].metadata)