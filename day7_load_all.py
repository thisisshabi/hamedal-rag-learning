import os
from load_key import *  # 一行搞定，自动设置所有环境变量
from langchain_community.document_loaders import PyPDFLoader, UnstructuredPowerPointLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

pdf_dir = r"D:\RAGfile\rag_learning\docs"
all_docs = []

for fname in os.listdir(pdf_dir):
    fpath = os.path.join(pdf_dir, fname)
    if fname.lower().endswith(".pdf"):
        loader = PyPDFLoader(fpath)
        docs = loader.load()
        all_docs.extend(docs)
        print(f"✓ PDF: {fname} ({len(docs)} 页)")
    elif fname.lower().endswith(".pptx"):
        try:
            loader = UnstructuredPowerPointLoader(fpath, mode="paged")
            docs = loader.load()
            all_docs.extend(docs)
            print(f"✓ PPTX: {fname} ({len(docs)} 页)")
        except Exception as e:
            # 备用方案：python-pptx
            print(f"⚠ UnstructuredPowerPointLoader 失败，尝试备用: {e}")
            try:
                from pptx import Presentation
                prs = Presentation(fpath)
                from langchain.schema import Document
                texts = []
                for i, slide in enumerate(prs.slides):
                    slide_text = f"[Slide {i+1}]\n"
                    for shape in slide.shapes:
                        if shape.has_text_frame:
                            for para in shape.text_frame.paragraphs:
                                for run in para.runs:
                                    if run.text.strip():
                                        slide_text += run.text + "\n"
                    if len(slide_text) > len(f"[Slide {i+1}]\n"):
                        texts.append(Document(
                            page_content=slide_text,
                            metadata={"source": fpath, "page": i}
                        ))
                all_docs.extend(texts)
                print(f"✓ PPTX(备用): {fname} ({len(texts)} 页)")
            except Exception as e2:
                print(f"❌ {fname} 加载彻底失败: {e2}")

print(f"\n总共加载了 {len(all_docs)} 页/slide")

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(all_docs)
print(f"切分后: {len(chunks)} 个 chunk")