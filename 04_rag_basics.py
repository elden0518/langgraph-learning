"""
=====================================================================
04 —— RAG 基础（检索增强生成）
=====================================================================

📖 本 Demo 学什么？
  RAG = Retrieval-Augmented Generation（检索增强生成）
  解决的核心问题：LLM 不知道你的私有知识！

  举个例子：
    你公司有 100 份内部文档（产品手册、HR 政策、技术文档...）
    用户问"新员工入职流程是什么？"—— LLM 训练数据里没有这个信息
    RAG 就是让 LLM 先查你的文档，再基于查到的内容回答

🎯 RAG 管道 5 步：
  ┌───────────────┐    ┌───────────────┐    ┌───────────────┐    ┌───────────────┐    ┌───────────────┐
  │ 1. Document   │───▶│ 2. Text Split │───▶│ 3. Embeddings │───▶│ 4. VectorStore│───▶│ 5. Retrieval  │
  │    Loaders    │    │               │    │   文本→向量    │    │   存向量+检索  │    │     Chain     │
  │ 加载文档       │    │ 切分成小块      │    │               │    │               │    │ 检索+LLM 回答  │
  └───────────────┘    └───────────────┘    └───────────────┘    └───────────────┘    └───────────────┘

🎯 本 Demo 特点：
  不用 Chroma / Qdrant / Milvus 等向量库！
  自己实现一个简易 TF-IDF 检索器 → 100% 能跑，无外部依赖

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/04_rag_basics.py

💡 RAG 的核心矛盾：
  Chunk 太大 → 噪声多，检索不准
  Chunk 太小 → 上下文丢了，LLM 看不懂
  Overlap   → 相邻 chunk 留重叠（比如 20%），防止句意断裂
"""

from __future__ import annotations
import math
import re
from collections import Counter

from llm import get_llm
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.prompts import ChatPromptTemplate


# =====================================================================
# 1️⃣  准备语料 —— 模拟公司内部文档
# =====================================================================
print("=" * 60)
print("1️⃣  准备语料")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 Document 是 LangChain 的文档标准格式：
#   page_content —— 文档正文（字符串）
#   metadata     —— 元数据（dict，比如来源、标题、日期等）
#
# 生产环境用真正的 Loader：
#   from langchain_community.document_loaders import PyPDFLoader
#   loader = PyPDFLoader("公司介绍.pdf")
#   docs = loader.load()
# ---------------------------------------------------------------------

company_docs = [
    Document(page_content=(
        "智创科技是一家专注于 AI 大模型的创业公司，成立于 2021 年。"
        "公司位于北京中关村，目前有员工约 200 人。"
        "主要产品包括智创大模型 1.0 和智创代码助手。"
    ), metadata={"source": "公司介绍.md"}),

    Document(page_content=(
        "智创科技的核心价值观：第一是用户至上，一切以解决用户真实痛点为出发点。"
        "第二是技术创新，我们持续投入大模型研究，每年发表顶会论文数十篇。"
        "第三是开放协作，我们相信好的产品来自跨团队的紧密配合。"
    ), metadata={"source": "价值观.md"}),

    Document(page_content=(
        "新员工入职流程：第一天上午 HR 报到、领取电脑和门禁。"
        "下午参加新员工培训，了解公司文化和规章制度。"
        "第二天开始由 Mentor 带领熟悉业务，一周后正式进入项目组。"
        "试用期三个月，期间有两次 Mentor 一对一 review。"
    ), metadata={"source": "HR手册.md"}),

    Document(page_content=(
        "智创大模型 1.0 技术参数：参数量 7B，支持中英双语，"
        "上下文窗口 32K tokens，训练数据涵盖 2024 年之前的公开数据。"
        "推理速度约 150 tokens/s (A100)，支持函数调用和 JSON 模式。"
        "开源协议为 Apache 2.0，可商用。"
    ), metadata={"source": "技术白皮书.md"}),

    Document(page_content=(
        "公司福利：五险一金全额缴纳，每年 15 天年假。"
        "每月 2000 元餐补，500 元交通补贴。"
        "年度体检、健身房会员。弹性工作时间，核心工作时间 10:00-16:00。"
        "每年一次出国旅游机会。"
    ), metadata={"source": "福利政策.md"}),
]

print(f"📄 加载了 {len(company_docs)} 份文档")
for d in company_docs:
    print(f"  - {d.metadata['source']}: {d.page_content[:40]}...")
print()


# =====================================================================
# 2️⃣  Text Splitter —— 切分
# =====================================================================
print("=" * 60)
print("2️⃣  文本切分")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 为什么要切分？
#   LLM 有上下文窗口限制（比如 32K tokens），整个文档塞进去会超出
#   把长文档切成小块 chunk，检索时只取最相关的几块
#
# RecursiveCharacterTextSplitter 是"递归切分"：
#   先尝试按 \n\n 切 → 太大就按 \n 切 → 再不行按空格 → 再不行硬切
#   这样能尽量保持语义完整
#
# 参数说明：
#   chunk_size=200   → 每个块最多 200 字符（demo 用字符近似 token）
#   chunk_overlap=50 → 相邻块重叠 50 字符，防止句意被切断
# ---------------------------------------------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,      # 每个 chunk 最大字符数
    chunk_overlap=50,    # 相邻 chunk 重叠字符数（防切断）
    length_function=len, # 用 len() 算长度（生产用 token 数）
)

chunks = splitter.split_documents(company_docs)
print(f"切分后得到 {len(chunks)} 个 chunk")
for i, c in enumerate(chunks[:5]):
    print(f"  [{i}] {c.page_content[:60]}... (source={c.metadata['source']})")
print()


# =====================================================================
# 3️⃣  Embeddings + VectorStore —— 自定义 TF-IDF 检索器
# =====================================================================
print("=" * 60)
print("3️⃣  Embeddings + VectorStore")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 什么是 Embeddings？
#   把一段文本变成一个数字向量（比如 [0.23, -0.15, 0.87, ...]）
#   意思相近的文本 → 向量距离近（cosine similarity 高）
#   
#   生产环境用：
#     from langchain_community.embeddings import HuggingFaceEmbeddings
#     embeddings = HuggingFaceEmbeddings(model_name="bge-large-zh")
#
# 💡 为什么不用 Chroma / Milvus？
#   你的 mify 端点可能没配 embedding 模型，demo 里用自定义 TF-IDF
#   TF-IDF 是传统文本检索方法，效果不如 embedding 但 100% 能跑
#   理解原理后，换 embedding 向量库只是换个 Retriever 而已
# ---------------------------------------------------------------------

class TfIdfRetriever:
    """
    简易 TF-IDF 检索器
    
    原理：
      - TF (Term Frequency)    = 词在文档中出现的频率
      - IDF (Inverse Doc Freq) = 词在所有文档中有多稀有（越稀有越重要）
      - TF-IDF = TF × IDF      = 综合打分
      - 对 query 也做同样处理，然后和每个文档算相似度
      - 选 top-K 相关的文档
    
    这是信息检索领域的经典方法，比 embedding 简单，不需要神经网络。
    """
    
    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.doc_tokens = []
        self.doc_count = len(docs)
        
        # 统计每个 token 在多少个文档里出现（算 IDF 用）
        self.idf = {}
        for d in docs:
            tokens = self._tokenize(d.page_content)
            self.doc_tokens.append(tokens)
            for t in set(tokens):
                self.idf[t] = self.idf.get(t, 0) + 1
        
        # 计算每个 token 的 IDF 值
        # IDF(t) = log((总文档数 + 1) / (包含 t 的文档数 + 1)) + 1
        for t in self.idf:
            self.idf[t] = math.log((self.doc_count + 1) / (self.idf[t] + 1)) + 1

    def _tokenize(self, text: str) -> list[str]:
        """中文按单字切，英文按词切"""
        tokens = re.findall(r'[\u4e00-\u9fa5]+|[a-zA-Z]+', text.lower())
        result = []
        for t in tokens:
            if re.match(r'[\u4e00-\u9fa5]+', t):
                # 中文：把连续汉字拆成单字
                result.extend(list(t))
            else:
                result.append(t)
        return result

    def _score(self, query: str, doc_tokens: list[str]) -> float:
        """计算 query 和某个文档的 TF-IDF 相似度"""
        q_tokens = self._tokenize(query)
        tf = Counter(doc_tokens)   # 文档里每个词的出现次数
        score = 0.0
        for qt in set(q_tokens):
            if qt in tf:
                # TF × IDF
                score += self.idf.get(qt, math.log(self.doc_count + 1)) * tf[qt]
        return score

    def invoke(self, query: str) -> list[Document]:
        """检索最相关的 top-3 文档"""
        scored = [(self._score(query, dt), i) for i, dt in enumerate(self.doc_tokens)]
        scored.sort(reverse=True)
        top = [self.docs[i] for s, i in scored[:3] if s > 0]
        return top or self.docs[:3]

retriever = TfIdfRetriever(chunks)
print("✅ TF-IDF 检索就绪")

# 测试检索效果
print("\n测试检索:")
query = "公司有什么福利？"
results = retriever.invoke(query)
print(f"  '{query}' → 找到 {len(results)} 条")
for r in results:
    print(f"    → [{r.metadata['source']}] {r.page_content[:50]}...")
print()


# =====================================================================
# 4️⃣  完整 RAG 问答链
# =====================================================================
print("=" * 60)
print("4️⃣  RAG 问答")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 RAG 问答 = 检索 + LLM 回答
#
# 完整流程：
#   用户提问 → 检索相关文档 → 拼成 context → 塞进 prompt → LLM 回答
#
# Prompt 里必须说"依据上下文回答"！
# 不然 LLM 会胡编（幻觉）
# ---------------------------------------------------------------------

llm = get_llm(temperature=0)  # RAG 问答要确定性

# 设计 RAG 专用的 prompt
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "你是一个基于内部文档的问答助手。"
        "请严格依据提供的上下文回答，不要编造信息。"
        "如果上下文里没有答案，就说'文档中没有相关信息'。"
    )),
    ("human", "上下文:\n{context}\n\n问题: {question}"),
])

def format_docs(docs):
    """把 Document 列表拼成一个字符串（作为 prompt 的 context）"""
    return "\n\n".join(
        f"[{d.metadata.get('source', '未知')}]: {d.page_content}" for d in docs
    )

# ---------------------------------------------------------------------
# 💡 RAG LCEL 管道解析：
#   RunnableLambda(lambda q: {...})  —— 输入是 question（字符串）
#     ↓ 产出 {"context": "...", "question": "..."}
#   rag_prompt                        —— 把模板变量填进去
#     ↓ 产出 messages 列表
#   llm                               —— LLM 回答
#     ↓ 产出 AIMessage
#   StrOutputParser()                 —— 取 .content 变成纯字符串
# ---------------------------------------------------------------------
rag_chain = (
    RunnableLambda(lambda q: {"context": format_docs(retriever.invoke(q)), "question": q})
    | rag_prompt
    | llm
    | StrOutputParser()
)

# 测试几个问题
questions = [
    "智创科技成立于哪一年？",
    "公司有哪些福利？",
    "智创大模型的参数量是多少？",
    "新员工入职第一天要做什么？",
    "公司附近有什么好吃的？",  # 文档里没有这个信息，应该说"不知道"
]

for q in questions:
    answer = rag_chain.invoke(q)
    print(f"Q: {q}")
    print(f"A: {answer}\n")

print("\n✅ 全部完成！")
print("\n💡 RAG 关键记忆点:")
print("  - Split 决定质量：chunk 太大噪声多，太小上下文丢了")
print("  - Overlap 防切断：相邻 chunk 留重叠避免句意断裂")
print("  - Embedding 决定检索准不准：中文用 bge，英文用 text-embedding-3")
print("  - Prompt 里必须明确说'依据上下文回答'，不然 LLM 会胡编")
print("  - 加 source 元数据 → 回答时可以引用出处，可信度 +100%")
print("  - 生产向量库：Milvus / Qdrant / PgVector，别用 Chroma 当生产")
