import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma

# ============== 1. 加载所有 PDF ==============
pdf_dir = r"D:\RAGfile\rag_learning\docs"
all_docs = []

for fname in os.listdir(pdf_dir):
    if fname.lower().endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(pdf_dir, fname))
        pages = loader.load()
        all_docs.extend(pages)
        print(f"✓ {fname} ({len(pages)} 页)")

print(f"\n总共 {len(all_docs)} 页")

# ============== 2. 切分 ==============
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)
chunks = text_splitter.split_documents(all_docs)
print(f"切分后: {len(chunks)} 个 chunk")

# ============== 3. 创建 Embedding 模型 ==============
print("\n初始化 Embedding 模型...")
embeddings = DashScopeEmbeddings(
    model="text-embedding-v3",
    dashscope_api_key=os.environ["DASHSCOPE_API_KEY"],
)

# 先测试一下 embedding 能不能用
test_vec = embeddings.embed_query("test")
print(f"✓ Embedding 测试成功，向量维度: {len(test_vec)}")

# ============== 4. 构建向量库 ==============
print(f"\n开始构建向量库（176 个 chunk 转成向量，需要几分钟）...")
print("第一次运行会下载模型（~200MB），请耐心等待...\n")

persist_dir = r"D:\RAGfile\rag_learning\chroma_db"

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=persist_dir,
)

print(f"✓ 向量库构建完成！")
print(f"  保存位置: {persist_dir}")

# ============== 5. 测试检索 ==============
print("\n" + "=" * 60)
print("检索测试（试试用语义搜索找产品信息）")
print("=" * 60)

test_queries = [
    "What is the video quality of VM33?",
    "全景会议摄像机的分辨率是多少",
    "AI noise cancellation microphone",
]

for q in test_queries:
    print(f"\n问题: {q}")
    results = vectorstore.similarity_search(q, k=3)
    for i, doc in enumerate(results, 1):
        fname = os.path.basename(doc.metadata.get("source", "?"))
        page = doc.metadata.get("page", "?")
        print(f"  [{i}] {fname} 第 {page} 页")
        print(f"      {doc.page_content[:120].strip()}...")