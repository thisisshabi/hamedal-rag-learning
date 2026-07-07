"""
Day 11: RAGAS 评估（永久 API Key 版）
"""
import sys
sys.path.insert(0, r"D:\RAGfile\rag_learning")
from load_key import *

import os
import json
from datasets import load_from_disk
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.retrievers import MultiQueryRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# 加载测试集
print("加载测试集...")
dataset = load_from_disk(r"D:\RAGfile\rag_learning\eval\test_dataset")
print(f"  ✓ {len(dataset)} 条")

# 加载 RAG
print("加载 RAG 系统...")
bge_embeddings = HuggingFaceBgeEmbeddings(
    model_name="BAAI/bge-m3", model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True},
)
vectorstore = Chroma(persist_directory=r"D:\RAGfile\rag_learning\chroma_db_bge", embedding_function=bge_embeddings)
llm = ChatOpenAI(model="qwen-plus", api_key=os.environ["DASHSCOPE_API_KEY"],
                  base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
multi_query_retriever = MultiQueryRetriever.from_llm(retriever=base_retriever, llm=llm)
compressor = CrossEncoderReranker(model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3"), top_n=4)
retriever = ContextualCompressionRetriever(base_compressor=compressor, base_retriever=multi_query_retriever)

template = """你是专业的产品技术助理。基于下面资料回答用户问题。严格基于资料，资料没有就说"资料中没有提到"。

【资料】
{context}

【问题】
{question}

【回答】"""
prompt = ChatPromptTemplate.from_template(template)

def answer_one(question):
    docs = retriever.invoke(question)
    contexts = [doc.page_content for doc in docs]
    context_str = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    response = llm.invoke(prompt.format(context=context_str, question=question))
    return {"answer": response.content, "contexts": contexts}

# 跑 RAG
print("跑 RAG...")
answers, contexts_list = [], []
for i, q in enumerate(dataset["question"]):
    print(f"  [{i+1}/{len(dataset)}] {q[:30]}...")
    result = answer_one(q)
    answers.append(result["answer"])
    contexts_list.append(result["contexts"])

eval_dataset = dataset.add_column("answer", answers)
eval_dataset = eval_dataset.add_column("contexts", contexts_list)

# RAGAS 评估
print("RAGAS 评估（5-10 分钟）...")
ragas_llm = LangchainLLMWrapper(ChatOpenAI(model="qwen-plus", api_key=os.environ["DASHSCOPE_API_KEY"],
                                            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"))
ragas_embeddings = LangchainEmbeddingsWrapper(bge_embeddings)

result = evaluate(eval_dataset,
                   metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
                   llm=ragas_llm, embeddings=ragas_embeddings)
# RAGAS 0.2+ 用 to_pandas() 获取结果
import pandas as pd

print("\n🎯 评估结果：")
df = result.to_pandas()

# 打印每个指标的平均分
for col in df.columns:
    if df[col].dtype in ['float64', 'int64', 'float32', 'int32']:
        avg = df[col].mean()
        print(f"  {col:25s}  {avg:.3f}")

# 保存到 JSON
import json
result_dict = {}
for col in df.columns:
    if df[col].dtype in ['float64', 'int64', 'float32', 'int32']:
        result_dict[col] = float(df[col].mean())

with open(r"D:\RAGfile\rag_learning\eval\scores.json", "w", encoding="utf-8") as f:
    json.dump(result_dict, f, ensure_ascii=False, indent=2)
print(f"\n  ✓ 已保存到 eval/scores.json")
print(f"\n  详细数据：")
print(df.to_string())