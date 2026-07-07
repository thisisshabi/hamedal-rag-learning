import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from load_key import *  # 一行搞定，自动设置所有环境变量
# 1. 加载 docs 文件夹下所有 PDF
pdf_dir = r"D:\RAGfile\rag_lea
rning\docs"
all_docs = []

for fname in os.listdir(pdf_dir):
    if fname.lower().endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(pdf_dir, fname))
        pages = loader.load()
        all_docs.extend(pages)
        print(f"✓ 已加载: {fname} ({len(pages)} 页)")

print(f"\n总共加载了 {len(all_docs)} 页")

# 2. 切分
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(all_docs)

print(f"切分后: {len(chunks)} 个 chunk")
print("\n各 chunk 来自哪份资料：")
for i, chunk in enumerate(chunks[:10]):  # 只看前 10 个
    fname = os.path.basename(chunk.metadata.get('source', '?'))
    page = chunk.metadata.get('page', '?')
    print(f"  [{i+1}] {fname} 第 {page} 页")