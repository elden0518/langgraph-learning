"""
=====================================================================
01 —— LangChain 核心概念（一）
=====================================================================

📖 本 Demo 学什么？
  LangChain 是 LangGraph 的"地基"。本文件一次性讲透 6 个最核心的概念，
  这些概念是后面所有 LangGraph demo 的基础。

🎯 6 个核心概念一览：
  ┌──────────────────┬────────────────────────────────────────────┐
  │ 概念              │ 一句话解释                                 │
  ├──────────────────┼────────────────────────────────────────────┤
  │ 1. ChatModel      │ 聊天模型，接收消息列表，返回 AIMessage       │
  │ 2. Messages       │ SystemMessage / HumanMessage / AIMessage    │
  │ 3. PromptTemplate │ 提示词模板，用 {变量} 占位，运行时填入         │
  │ 4. OutputParser   │ 把 LLM 输出的文本解析成你要的格式（JSON/Pydantic）│
  │ 5. LCEL           │ 管道操作符 |，左边输出 = 右边输入              │
  │ 6. Runnable       │ invoke(同步) / stream(流式) / batch(批量)     │
  └──────────────────┴────────────────────────────────────────────┘

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/01_langchain_basics.py

💡 先看这个！
  如果你之前从没接触过 LangChain，强烈建议按顺序看：
  01（本文件）→ 02（记忆）→ 03（工具）→ 04（RAG）→ 然后上 LangGraph
"""

# ---------------------------------------------------------------------
# 📦 导入说明
# ---------------------------------------------------------------------

# 从公共模块导入 LLM 配置，所有 demo 都这么做
from llm import get_llm

# 三种基础消息类型：这是 LangChain 的"通用语言"
# SystemMessage  —— 给模型的指令（比如"你是翻译官"） 
# HumanMessage   —— 用户发的消息
# AIMessage      —— 模型回复的消息 
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
 
# ChatPromptTemplate —— 提示词模板，支持多角色消息
from langchain_core.prompts import ChatPromptTemplate

# OutputParser —— 把 LLM 的文本输出解析成结构化数据
# StrOutputParser       → 直接拿字符串（最常用）
# PydanticOutputParser  → 解析成 Pydantic 对象（类型安全）
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser

# Pydantic —— 定义数据结构的库，OutputParser 用它来约束 LLM 输出
from pydantic import BaseModel, Field


# =====================================================================
# 1️⃣  ChatModel —— 最基础的调用
# =====================================================================
print("=" * 60)
print("1️⃣  ChatModel 直接调用")
print("=" * 60)

# 创建 LLM 实例。temperature=0.7 表示有一定创造性
# 不传参默认也是 0.7
llm = get_llm(temperature=0.7)

# ---------------------------------------------------------------------
# 💡 调用方式 1：直接传字符串（最简单）
# ---------------------------------------------------------------------
response = llm.invoke("写一句赞美程序员的话")

# response 是 AIMessage 对象，不是纯字符串！
# 要用 response.content 才是真正的文本内容
print(type(response))       # <class 'langchain_core.messages.ai.AIMessage'>
print("response:", response)
print("content:", response.content[:80])
print()


# =====================================================================
# 2️⃣  Messages —— 多轮对话
# =====================================================================
print("=" * 60)
print("2️⃣  多轮消息对话")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 三种消息类型的角色分工：
#   SystemMessage —— 设定角色/规则（模型会严格遵守）
#   HumanMessage  —— 用户的问题
#   AIMessage     —— 模型之前的回答（多轮时需要）
#
# 多轮对话 = 把历史消息拼成一个列表，一次性传给 LLM
# 没有 Messages 列表，LLM 每次都当新对话处理（无状态！）
# ---------------------------------------------------------------------
messages = [
    # 第 1 条放 SystemMessage（可选但推荐），定义模型角色
    SystemMessage(content="你是一位幽默的程序员导师，回答总是带点冷笑话。"),
    # 用户的问题
    HumanMessage(content="帮我解释一下什么是递归"),
]

# 把列表传进去，LLM 会结合上下文回答
response = llm.invoke(messages)
print(response.content[:200])
print()


# =====================================================================
# 3️⃣  PromptTemplate —— 模板化提示词
# =====================================================================
print("=" * 60)
print("3️⃣  ChatPromptTemplate")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 为什么要用模板？
#   硬编码提示词 → 换个话题就得改代码
#   用模板 {变量} → 只换变量值，提示词结构不变
#
# ChatPromptTemplate.from_messages() 支持两种写法：
#   方式 A: [("system", "..."), ("human", "...")]  ← 推荐，直观
#   方式 B: [SystemMessage(...), HumanMessage(...)] ← 也能用
# ---------------------------------------------------------------------
prompt = ChatPromptTemplate.from_messages([
    # 角色设定，{role} / {style} / {topic} 都是占位变量
    ("system", "你是一位{role}，擅长用{style}的方式讲解{topic}。"),
    # 用户消息，{thing} 是占位变量
    ("human", "给我讲个关于{thing}的例子"),
])

# 查看模板需要哪些输入变量
print("模板输入变量:", prompt.input_variables)

# format_messages() 把占位符替换成实际值，得到可传给 LLM 的消息列表
formatted = prompt.format_messages(
    role="资深架构师", style="通俗易懂", topic="设计模式", thing="单例模式"
)
print("格式化后:", formatted)
print()


# =====================================================================
# 4️⃣  OutputParser —— 结构化输出
# =====================================================================
print("=" * 60)
print("4️⃣  OutputParser")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 问题：LLM 默认返回自由文本，我想要固定格式怎么办？
#
# 方案：Pydantic + PydanticOutputParser
#   1. 先定义你想要的数据结构（Pydantic 类）
#   2. parser.get_format_instructions() 自动生成格式说明
#   3. 把格式说明塞进 prompt
#   4. parser 自动把 LLM 输出解析成 Pydantic 对象
# ---------------------------------------------------------------------

# 定义菜谱的数据结构
class Recipe(BaseModel):
    """一个菜谱的结构化描述"""
    name: str = Field(description="菜名")
    ingredients: list[str] = Field(description="食材列表")
    steps: list[str] = Field(description="烹饪步骤")
    difficulty: int = Field(description="难度 1-5")

# 创建解析器，绑定到 Recipe 结构
parser = PydanticOutputParser(pydantic_object=Recipe)

# 关键！parser 会自动生成一段"请按以下 JSON 格式返回..."的提示
format_instructions = parser.get_format_instructions()

# 把格式说明塞进 prompt，让 LLM 知道要按什么格式回答
prompt_with_format = ChatPromptTemplate.from_messages([
    ("system", "你是一位厨师。请按以下格式返回菜谱:\n{format_instructions}"),
    ("human", "做一道关于{food}的菜"),
])

# ---------------------------------------------------------------------
# 💡 LCEL 管道语法：| 就是串联
#   prompt_with_format → llm → parser
#   数据从左流到右，每一步的输出是下一步的输入
# ---------------------------------------------------------------------
chain = prompt_with_format | llm | parser

# 调用链：同时传入模板变量
recipe = chain.invoke({"food": "西红柿鸡蛋", "format_instructions": format_instructions})
print(f"菜名: {recipe.name}")
print(f"食材: {recipe.ingredients}")
print(f"步骤: {recipe.steps}")
print(f"难度: {recipe.difficulty}")
print()


# =====================================================================
# 5️⃣  LCEL —— LangChain Expression Language（管道语法）
# =====================================================================
print("=" * 60)
print("5️⃣  LCEL 管道（最核心的语法糖）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 LCEL 是什么？
#   就是用 Unix 管道 | 把多个 Runnable 串起来：
#     PromptTemplate | LLM | OutputParser
#
# 为什么这很重要？
#   1. 一行代码 = 一整条链，比传统的链式调用优雅 10 倍
#   2. 每个环节都可以单独替换/测试
#   3. 链本身也是 Runnable，支持 invoke/stream/batch
#
# 还可以做更复杂的操作（后面 demo 会见到）：
#   - RunnableParallel：并行执行
#   - RunnablePassthrough：透传输入
#   - RunnableLambda：任意 Python 函数
# ---------------------------------------------------------------------

# StrOutputParser 把 AIMessage 转成纯字符串
joke_chain = (
    ChatPromptTemplate.from_template("讲一个关于{topic}的冷笑话")
    | llm
    | StrOutputParser()
)

# 调用链，就像调用一个函数
result = joke_chain.invoke({"topic": "Python"})
print(result[:150])
print()


# =====================================================================
# 6️⃣  Runnable 的三种调用方式
# =====================================================================
print("=" * 60)
print("6️⃣  invoke / stream / batch")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 Runnable 是什么？
#   LangChain 里几乎所有东西都是 Runnable（链、模型、工具...）
#   每个 Runnable 都支持三种调用方式：
#
#   ┌──────────┬──────────┬───────────────────────────────┐
#   │ 方法      │ 适用场景  │ 返回类型                       │
#   ├──────────┼──────────┼───────────────────────────────┤
#   │ invoke   │ 单个输入  │ 单个结果（阻塞等待）            │
#   │ stream   │ 单个输入  │ 结果的迭代器（逐字返回）        │
#   │ batch    │ 多个输入  │ 结果列表（批量并行执行）        │
#   └──────────┴──────────┴───────────────────────────────┘
# ---------------------------------------------------------------------

# 6a. invoke —— 单个输入同步调用（最常用）
single = joke_chain.invoke({"topic": "Java"})
print("invoke:", single[:80])

# 6b. stream —— 流式输出（逐字打印，长文本体验好 10 倍）
# LLM 的 token 一个一个返回，用户不用等完整回答
print("\nstream:", end=" ")
for chunk in joke_chain.stream({"topic": "Go"}):
    # chunk 就是一小段文本（通常是 1-2 个 token）
    print(chunk, end="", flush=True)
print()

# 6c. batch —— 批量并行调用（同时处理多个请求）
# LangChain 会自动并发执行，比循环 invoke 快很多
batch_results = joke_chain.batch([
    {"topic": "Rust"},
    {"topic": "JavaScript"},
    {"topic": "C++"},
])
print("\nbatch 结果:")
for i, r in enumerate(batch_results):
    print(f"  [{i}] {r[:60]}...")

print("\n✅ 全部完成！")
print("\n💡 关键记忆点:")
print("  - ChatModel 返回 AIMessage，.content 才是文本")
print("  - PromptTemplate 用 {变量} 占位，.format_messages() 填入")
print("  - LCEL 的 | 就是 Unix 管道，左边输出 = 右边输入")
print("  - OutputParser 让 LLM 返回你想要的结构（JSON → Pydantic）")
print("  - stream 对长文本体验好十倍，生产环境默认用它")
