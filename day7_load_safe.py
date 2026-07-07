import os
from load_key import *  # 一行搞定，自动设置所有环境变量
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPowerPointLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from pptx import Presentation

pdf_dir = r"D:\RAGfile\rag_learning\docs"
all_docs = []
failed_files = []

print("=" * 60)
print("安全模式加载：每个文件独立 try-except")
print("=" * 60)

for fname in sorted(os.listdir(pdf_dir)):
    fpath = os.path.join(pdf_dir, fname)

    if fname.lower().endswith(".pdf"):
        # PyPDFLoader 是最稳的，不会段错误
        try:
            loader = PyPDFLoader(fpath)
            pages = loader.load()
            all_docs.extend(pages)
            print(f"  ✓ PDF: {fname} ({len(pages)} 页)")
        except Exception as e:
            failed_files.append((fname, f"PyPDFLoader: {e}"))
            print(f"  ❌ PDF {fname} 失败: {e}")

    elif fname.lower().endswith(".pptx"):
        # PPTX 用 python-pptx 自己提取，完全不依赖 unstructured
        try:
            prs = Presentation(fpath)
            texts = []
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
                    # 也提取表格里的文字
                    if shape.has_table:
                        for row in shape.table.rows:
                            for cell in row.cells:
                                cell_text = cell.text.strip()
                                if cell_text:
                                    slide_text += cell_text + " | "
                            slide_text += "\n"
                            has_content = True
                if has_content:
                    texts.append(Document(
                        page_content=slide_text,
                        metadata={"source": fpath, "page": i}
                    ))
            all_docs.extend(texts)
            print(f"  ✓ PPTX: {fname} ({len(texts)} slides)")
        except Exception as e:
            failed_files.append((fname, f"PPTX: {e}"))
            print(f"  ❌ PPTX {fname} 失败: {e}")

print(f"\n总共加载: {len(all_docs)} 个文档片段")
if failed_files:
    print(f"失败: {len(failed_files)} 个文件")
    for f, err in failed_files:
        print(f"  - {f}: {err}")

# 切分
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(all_docs)
print(f"\n切分后: {len(chunks)} 个 chunk")