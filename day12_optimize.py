"""
Day 12: 优化 Prompt，提升 Faithfulness 和 Answer Relevancy
核心策略：
1. 更严格的 Prompt 模板
2. 让 LLM 提取关键事实后再回答（Chain-of-Thought）
3. 测试不同的 prompt 策略
"""
import sys
sys.path.insert(0, r"D:\RAGfile\rag_learning")
from load_key import *

import os
import json
import pandas as pd
from datasets import load_from_disk
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.retrievers import MultiQueryRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

# 加载 RAG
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

# ============== 4 种不同的 Prompt 策略 ==============
PROMPTS = {
    "v1_基础版": """你是产品技术助理。基于下面资料回答问题。
资料：{context}
问题：{question}
回答：""",

    "v2_严格版": """你是产品技术助理。**严格遵循**以下规则：

【铁律】
1. 只能使用资料中明确出现的信息
2. 资料没提就说"资料中没有提到"
3. 不要补充资料之外的任何信息（包括常识）
4. 引用处用 [1][2] 编号标注

【资料】
{context}

【问题】{question}

【回答】""",

    "v3_思考版": """你是产品技术助理。回答前先思考。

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

【基于事实的最终答案】""",

    "v4_结构化版": """你是产品技术助理。请按以下格式回答：

【回答格式】
- 一句话直接回答问题
- 列出 2-4 个关键点（每点用 [编号] 引用资料）
- 末尾写"参考资料：[1][2]"

【严守规则】
- 资料没有的不要编
- 不要补充常识或推测
- 引用编号必须对应资料中实际出现的位置

【资料】
{context}

【问题】{question}

【回答】""",
}

def answer_with_prompt(prompt_template, question):
    docs = retriever.invoke(question)
    context = "\n\n".join(
        f"[{i+1}] {os.path.basename(d.metadata.get('source', '?'))} 第{d.metadata.get('page', '?')}页\n{d.page_content}"
        for i, d in enumerate(docs)
    )
    response = llm.invoke(ChatPromptTemplate.from_template(prompt_template).format(
        context=context, question=question
    ))
    return response.content

# ============== 在测试集上跑 4 种 Prompt 对比 ==============
dataset = load_from_disk(r"D:\RAGfile\rag_learning\eval\test_dataset")
questions = dataset["question"]

print("=" * 60)
print("Day 12: 对比 4 种 Prompt 策略")
print("=" * 60)

# 缓存检索结果（避免每次重复检索）
print("\nStep 1: 预检索所有问题的 context...")
contexts_cache = {}
for i, q in enumerate(questions):
    docs = retriever.invoke(q)
    contexts_cache[q] = [d.page_content for d in docs]
    print(f"  [{i+1}/{len(questions)}] {q[:30]}...")

# 跑 4 种 prompt
results_by_prompt = {}
for prompt_name, prompt_tpl in PROMPTS.items():
    print(f"\nStep 2: 跑 prompt '{prompt_name}'...")
    answers = []
    for i, q in enumerate(questions):
        context = "\n\n".join(f"[{j+1}] {c}" for j, c in enumerate(contexts_cache[q]))
        response = llm.invoke(ChatPromptTemplate.from_template(prompt_tpl).format(
            context=context, question=q
        ))
        answers.append(response.content)
    results_by_prompt[prompt_name] = answers

# ============== 用 RAGAS 评估 ==============
print("\n" + "=" * 60)
print("Step 3: RAGAS 评估每种 Prompt")
print("=" * 60)

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

ragas_llm = LangchainLLMWrapper(ChatOpenAI(model="qwen-plus", api_key=os.environ["DASHSCOPE_API_KEY"],
                                            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"))
ragas_emb = LangchainEmbeddingsWrapper(bge_embeddings)

all_scores = {}
for prompt_name, answers in results_by_prompt.items():
    print(f"\n  评估 {prompt_name}...")
    eval_data = dataset.add_column("answer", answers)
    eval_data = eval_data.add_column("contexts", [contexts_cache[q] for q in questions])

    result = evaluate(eval_data, metrics=[faithfulness, answer_relevancy], llm=ragas_llm, embeddings=ragas_emb)
    df = result.to_pandas()
    scores = {col: float(df[col].mean()) for col in df.columns if df[col].dtype in ['float64', 'float32']}
    all_scores[prompt_name] = scores
    print(f"    Faithfulness: {scores.get('faithfulness', 0):.3f}")
    print(f"    Answer Relevancy: {scores.get('answer_relevancy', 0):.3f}")

# ============== 输出对比结果 ==============
print("\n" + "=" * 60)
print("🎯 4 种 Prompt 策略对比")
print("=" * 60)
print(f"\n{'Prompt':<15} {'Faithfulness':<15} {'Answer Relevancy':<15}")
print("-" * 50)
for name, scores in all_scores.items():
    f = scores.get('faithfulness', 0)
    r = scores.get('answer_relevancy', 0)
    print(f"{name:<15} {f:<15.3f} {r:<15.3f}")

# 保存
with open(r"D:\RAGfile\rag_learning\eval\prompt_comparison.json", "w", encoding="utf-8") as f:
    json.dump(all_scores, f, ensure_ascii=False, indent=2)
print(f"\n✓ 结果已保存到 eval/prompt_comparison.json")