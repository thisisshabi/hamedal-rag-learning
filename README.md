# RAG 学习项目（12 天从零到一）


12 天时间从零搭建 RAG 系统。

## 项目背景

实习期间发现产品查询效率低。花了 12 天业余时间从零学习 RAG 技术。

## 12 天学习路线

| Day | 主题 | 关键技术 |
|---|---|---|
| 1-2 | 环境准备 | Python + LangChain + 通义千问 API |
| 3 | 加载 PDF | PyPDFLoader |
| 4 | 文本切分 | RecursiveCharacterTextSplitter |
| 5 | Embedding + 向量库 | ChromaDB + text-embedding-v3 |
| 6 | 完整 RAG 流程 | LCEL, PromptTemplate |
| 7 | 多格式支持 | PPTX, 多 PDF 批量处理 |
| 8 | bge-m3 + Reranker | HuggingFace BGE 系列 |
| 9 | 查询改写 | MultiQueryRetriever |
| 10 | Streamlit Web UI | Web 应用部署 |
| 11 | RAGAS 评估 | 4 大指标量化效果 |
| 12 | Prompt 优化 | 4 种策略对比 |

## 评估数据

用 RAGAS 在 10 题测试集上评估：

| 指标 | 分数 |
|---|---|
| Context Precision | 0.87 |
| Context Recall | 0.87 |
| Faithfulness | 0.81 |
| Answer Relevancy | 0.71 |

## 技术栈

- LLM: 通义千问 qwen-plus
- Embedding: BAAI/bge-m3
- Reranker: BAAI/bge-reranker-v2-m3
- 向量数据库: Chroma
- Web UI: Streamlit
- 评估框架: RAGAS

## 快速开始

环境要求：Python 3.10+，8GB+ 内存，通义千问 API Key

```bash
git clone https://github.com/thisisshabi/hamedal-rag-learning.git
cd hamedal-rag-learning
pip install -r requirements.txt
python day7_load_safe.py
python day7_rebuild.py
streamlit run app.py
```

## 关键学习心得

1. Chunking 决定 RAG 上限
2. Reranker 提升巨大
3. 评估至关重要
4. Multi-Query 解决业务映射
5. Prompt 决定 LLM 输出质量

## 踩过的坑

1. bge-m3 卡住：设置 HF_HUB_OFFLINE=1
2. ChromaDB 段错误：换用 PyPDFLoader + python-pptx
3. API Key 泄露：用 .gitignore 过滤

## 联系我

- 作者: 葛镕畅
- 邮箱: 18857870755@163.com
- GitHub: github.com/thisisshabi
- 实习公司: 杭州蛙声科技有限公司（Hamedal）

## License

MIT
