import os
from load_key import *  # 一行搞定，自动设置所有环境变量
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.schema import Document
from pptx import Presentation

pdf_dir = r"D:\RAGfile\rag_learning\docs"
all_docs = []

print("=" * 60)
print("Step 1: 加载所有文档")
print("=" * 60)

for fname in sorted(os.listdir(pdf_dir)):
    fpath = os.path.join(pdf_dir, fname)
    if fname.lower().endswith(".pdf"):
        try:
            loader = PyPDFLoader(fpath)
            all_docs.extend(loader.load())
            print(f"  ✓ {fname}")
        except Exception as e:
            print(f"  ❌ {fname}: {e}")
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
                    if shape.has_table:
                        for row in shape.table.rows:
                            for cell in row.cells:
                                if cell.text.strip():
                                    slide_text += cell.text.strip() + " | "
                            slide_text += "\n"
                            has_content = True
                if has_content:
                    all_docs.append(Document(page_content=slide_text, metadata={"source": fpath, "page": i}))
            print(f"  ✓ PPTX: {fname}")
        except Exception as e:
            print(f"  ❌ PPTX {fname}: {e}")

print(f"\n共 {len(all_docs)} 个片段")

# 切分
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(all_docs)
print(f"切分后: {len(chunks)} chunks")

# 删除旧库
old_dir = r"D:\RAGfile\rag_learning\chroma_db"
if os.path.exists(old_dir):
    shutil.rmtree(old_dir)
    print(f"✓ 旧库已删除")

# 构建新库
print(f"\n构建向量库（{len(chunks)} chunks → 需要 3-5 分钟）...")
embeddings = DashScopeEmbeddings(
    model="text-embedding-v3",
    dashscope_api_key=os.environ["DASHSCOPE_API_KEY"],
)

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=old_dir,
)
print(f"✓ 新库完成！")

# 测试
print("\n测试 3 个查询：")
for q in ["VM33 video resolution", "10 人会议室方案", "A21S 与 Jabra 对比"]:
    results = vectorstore.similarity_search(q, k=3)
    print(f"\n  Q: {q}")
    for i, doc in enumerate(results, 1):
        fname = os.path.basename(doc.metadata.get("source", "?"))
        page = doc.metadata.get("page", "?")
        print(f"    [{i}] {fname} 第{page}页")