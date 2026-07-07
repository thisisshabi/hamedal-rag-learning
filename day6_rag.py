import os
from load_key import *  # 一行搞定，自动设置所有环境变量
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

# ============== 1. 加载已有向量库 ==============
print("【1/3】加载向量库...")
persist_dir = r"D:\RAGfile\rag_learning\chroma_db"
embeddings = DashScopeEmbeddings(
    model="text-embedding-v3",
    dashscope_api_key=os.environ["DASHSCOPE_API_KEY"],
)
vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)

# 创建检索器：每次返回最相关的 4 个 chunk
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
print("✓ 向量库加载完毕")

# ============== 2. 准备 LLM ==============
print("【2/3】连接大模型...")
llm = ChatOpenAI(
    model="qwen-plus",
    api_key=os.environ["DASHSCOPE_API_KEY"],
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
print("✓ 大模型连接成功")

# ============== 3. 定义 Prompt ==============
print("【3/3】构建问答系统...")

template = """你是一个专业的产品技术助理。请基于下面提供的资料回答用户的问题。

【回答要求】
1. 只能根据提供的资料回答，不要编造资料里没有的内容
2. 如果资料里没有答案，请直接说"资料中没有提到这个问题"
3. 回答要简洁、结构化，必要时列出关键点
4. 回答末尾必须注明引用了哪些资料（编号格式）

【资料】
{context}

【用户问题】
{question}

【你的回答】"""

prompt = ChatPromptTemplate.from_template(template)
print("✓ 问答系统就绪\n")

# ============== 4. 问答函数 ==============
def ask(question: str):
    # 1) 检索相关资料
    docs = retriever.invoke(question)

    # 2) 把资料格式化成带编号的文本
    context_parts = []
    citations = []
    for i, doc in enumerate(docs, 1):
        fname = os.path.basename(doc.metadata.get("source", "未知"))
        page = doc.metadata.get("page", "?")
        context_parts.append(
            f"[{i}] 来源: {fname} 第 {page} 页\n{doc.page_content}"
        )
        citations.append(f"  [{i}] {fname} 第 {page} 页")

    context = "\n\n".join(context_parts)

    # 3) 调用 LLM 生成回答
    response = llm.invoke(prompt.format(context=context, question=question))
    answer = response.content

    # 4) 拼接引用
    return f"{answer}\n\n【参考资料】\n" + "\n".join(citations)

# ============== 5. 交互式问答循环 ==============
print("=" * 60)
print("🚀 Nearity 产品技术问答系统已启动！")
print("=" * 60)
print("试试这些问题：")
print("  - VM33 的视频分辨率是多少？")
print("  - What is the AI noise cancellation feature?")
print("  - C50 和 A21S 有什么区别？")
print("  - 适用于 30 人会议室的解决方案")
print("输入 'quit' 退出\n")

while True:
    q = input("💬 你的问题: ").strip()
    if not q or q.lower() in ("quit", "exit", "q"):
        print("\n再见！")
        break
    print("\n🤔 思考中...\n")
    try:
        result = ask(q)
        print("💡 回答：")
        print(result)
        print("-" * 60)
    except Exception as e:
        print(f"❌ 出错了: {e}")
        print("-" * 60)