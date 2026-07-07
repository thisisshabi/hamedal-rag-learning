from langchain_community.document_loaders import PyPDFLoader
import sys
from load_key import *  # 一行搞定，自动设置所有环境变量
# 1. 选一个 PDF 试试
pdf_path = r"D:\RAGfile\rag_learning\docs\test.pdf"      # ✅ 正确
# 注意：Windows 路径前面加 r，\ 改成 \ 或者用 /

# 2. 用 PyPDFLoader 加载
loader = PyPDFLoader(pdf_path)
pages = loader.load()

# 3. 看看到底读出了什么
print(f"一共加载了 {len(pages)} 页")
print("=" * 60)
print("第 1 页内容预览：")
print("=" * 60)
print(pages[0].page_content[:500])  # 只打印前 500 字
print("=" * 60)
print("第 1 页的元数据：")
print(pages[0].metadata)