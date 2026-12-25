"""
=====================================================================
02 —— 对话记忆（Memory）
=====================================================================

📖 本 Demo 学什么？
  大模型本身是"无状态"的 —— 每次调用都是一张白纸。
  Memory 就是帮你把历史对话存起来，下次调用时塞回去，让模型"记得"之前说过什么。

🚨 重要提示：
  LangChain 1.5+ 已废弃老的 ConversationBufferMemory 等类！
  现代做法直接用 LangGraph 的 Checkpointer 做持久化（见 09 号 demo）。
  本 demo 聚焦「现代做法」，老的 API 提一下就好。

🎯 本文件覆盖 4 种记忆方案：
  ┌────────────────────┬──────────────────────────────────────────────┐
  │ 方案                │ 适用场景                                      │
  ├────────────────────┼──────────────────────────────────────────────┤
  │ 1. 自己维护 messages │ 最简单、最透明、最常用                        │
  │ 2. trim_messages    │ 消息太多了智能截断，防 token 爆炸               │
  │ 3. 摘要压缩          │ 把老对话用 LLM 浓缩成一段摘要                   │
  │ 4. Checkpointer     │ LangGraph 生产级方案（详见 09）                │
  └────────────────────┴──────────────────────────────────────────────┘

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/02_memory.py
"""

# ---------------------------------------------------------------------
# 📦 导入
# ---------------------------------------------------------------------
from llm import get_llm
from langchain_core.messages import (
    AIMessage,       # AI 的回复消息
    HumanMessage,    # 用户的消息
    SystemMessage,   # 系统指令消息
    trim_messages,   # ✨ 核心工具：智能截断消息列表
)

# 创建 LLM，temperature=0.5 有点创造性但不会太放飞
llm = get_llm(temperature=0.5)


# =====================================================================
# 方式一：自己维护 messages 列表（最简单、最推荐）
# =====================================================================
print("=" * 60)
print("方式一：自己维护 messages（最简单、最推荐）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 核心思路：
#   messages 就是一个 Python list，每轮对话追加一条 HumanMessage + AIMessage
#   下一轮把整个 list 传给 LLM，它就"记得"之前的事了
#
# 优点：完全透明，想怎么改就怎么改
# 缺点：消息会无限增长 → 看方式二解决
# ---------------------------------------------------------------------

# 第 1 条永远放 SystemMessage（可选但强烈推荐）
messages = [SystemMessage(content="你是一位贴心的生活助理。")]

# ---- 第 1 轮对话 ----
messages.append(HumanMessage(content="我叫小明，在北京工作"))   # 用户说话
resp = llm.invoke(messages)                                    # LLM 回复
messages.append(AIMessage(content=resp.content))                # 把回复存起来
print(f"[助手] {resp.content[:100]}...")
print("-"*60)

# ---- 第 2 轮对话 ----
# 模型能"记得"前面说过小明在北京，因为 messages 列表里有历史
messages.append(HumanMessage(content="我住的城市今天天气怎么样？"))
resp = llm.invoke(messages)
messages.append(AIMessage(content=resp.content))
print(f"[助手] {resp.content[:100]}...")
print("-"*60)

print(f"\n当前 messages 数量: {len(messages)} 条")
print("💡 这种方式最透明，但消息会无限增长 → 看方式二解决")
print()


# =====================================================================
# 方式二：trim_messages —— 智能截断
# =====================================================================
print("=" * 60)
print("方式二：trim_messages —— 智能截断")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 为什么需要截断？
#   LLM 有上下文窗口限制（比如 32K tokens），消息太多会：
#     1. 超过窗口 → 报错
#     2. 即使不超，老消息被新消息挤出注意力 → 模型"忘了"早期对话
#
# trim_messages 会：
#   - 始终保留 SystemMessage
#   - 从最老的消息开始丢，直到不超限
#   - 不会切断一轮对话（start_on / end_on 控制边界）
# ---------------------------------------------------------------------

# 模拟 20 轮对话，消息会越来越长
long_messages = [SystemMessage(content="你是聊天机器人。")]
for i in range(1, 21):
    long_messages.append(HumanMessage(content=f"第{i}轮：我想问你一个关于人工智能的问题"))
    long_messages.append(AIMessage(content=f"第{i}轮回答：这是一个非常好的问题！让我详细回答..."))

print(f"原始消息数: {len(long_messages)} 条")

# ---------------------------------------------------------------------
# trim_messages 参数详解：
#   max_tokens=200       → 最多保留 200 token 的内容（会自动压缩）
#   token_counter=len    → 怎么算 token 数？这里用字符数近似（demo 简化）
#                          生产环境用 llm.get_num_tokens() 或 tiktoken
#   start_on="human"     → 从 human message 开始截断（别切在 ai message 中间）
#   end_on=("human","ai")→ 截断结束时停在完整对话边界
#   include_system=True  → system prompt 无论如何都保留！（极其重要）
#   allow_partial=False  → 不允许截断一条消息的中间
# ---------------------------------------------------------------------
trimmed = trim_messages(
    long_messages,
    max_tokens=200,          # 最多保留 200 token 的内容
    token_counter=len,        # 用字符数近似（生产用 llm.get_num_tokens）
    start_on="human",        # 从 human message 开始（别切断）
    end_on=("human", "ai"),  # 完整保留最后一条对话
    include_system=True,      # system prompt 始终保留
    allow_partial=False,
)

print(f"截断后: {len(trimmed)} 条")
for m in trimmed:
    print(f"  [{type(m).__name__[:4]}] {m.content[:30]}...")
print()


# =====================================================================
# 方式三：摘要压缩 —— 用 LLM 把旧对话浓缩成摘要
# =====================================================================
print("=" * 60)
print("方式三：自己写个摘要压缩器（生产级做法）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 截断 vs 摘要压缩：
#   截断 = 直接丢老消息（简单粗暴，可能丢重要信息）
#   摘要 = 让 LLM 把老对话浓缩成 2-3 句话（保留关键信息）
#
#   推荐做法：老消息 → 摘要，中间消息 → 原样，最近几轮 → 原样
# ---------------------------------------------------------------------

def compress_history(messages: list, keep_recent: int = 6) -> list:
    """
    把较老的对话用 LLM 压缩成一条摘要，只保留最近 keep_recent 条原样。
    
    参数:
        messages: 完整消息列表
        keep_recent: 保留最近几条原样（通常 4-8 条够了）
    
    返回:
        压缩后的消息列表
    """
    # 如果消息不多，没必要压缩
    if len(messages) <= keep_recent + 2:
        return messages

    # 把消息分成"老的"和"新的"两部分
    old_msgs = messages[:-keep_recent]   # 前半段（较老）
    recent_msgs = messages[-keep_recent:]  # 后半段（最近几轮）

    # 把老消息拼成一段文字，让 LLM 总结
    old_text = "\n".join(
        f"{type(m).__name__}: {m.content[:100]}" for m in old_msgs
    )
    summary_prompt = (
        "请把以下旧对话压缩成 2-3 句话的摘要，"
        "保留关键信息（人名、事实、决定），丢弃客套话：\n\n" + old_text
    )
    # 调用 LLM 生成摘要
    summary = llm.invoke([HumanMessage(content=summary_prompt)]).content

    # 重组：system + 摘要 + 最近几轮
    system = messages[0] if isinstance(messages[0], SystemMessage) else None
    new_messages = [SystemMessage(content=f"【历史摘要】{summary}")]
    if system:
        new_messages.insert(0, system)  # system 放在最前
    new_messages.extend(recent_msgs)
    return new_messages


# 模拟 15 轮
many = [SystemMessage(content="你是对话助手。")]
for i in range(1, 16):
    many.append(HumanMessage(content=f"我是用户，第{i}轮，我叫小明，住在北京，喜欢Python"))
    many.append(AIMessage(content=f"好的小明！第{i}轮，记住你了。有什么关于Python的问题吗？"))

print(f"压缩前: {len(many)} 条")
compressed = compress_history(many, keep_recent=4)
print(f"压缩后: {len(compressed)} 条")
for m in compressed:
    print(f"  [{type(m).__name__[:4]}] {m.content[:60]}...")

print()


# =====================================================================
# 方式四：LangGraph 的 Checkpointer（09 会详细讲）
# =====================================================================
print("=" * 60)
print("方式四：LangGraph Checkpoint（见 09 持久化 demo）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 这里先露个脸，09 号 demo 会完整讲
# Checkpointer 的优势：
#   - 自动持久化到 SQLite / Postgres，不怕进程重启
#   - 支持多会话（thread_id 区分）
#   - 可以回滚到任意历史状态
# ---------------------------------------------------------------------

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from operator import add

# 定义状态：只有一个 messages 字段
class ChatState(TypedDict):
    messages: Annotated[list, add]  # add = 自动追加，不覆盖

saver = MemorySaver()  # 内存版（重启就没了，demo 用）

def chat_node(state: ChatState) -> ChatState:
    """一个最简单的对话节点：把消息传给 LLM，把回复追加进 state"""
    resp = llm.invoke(state["messages"])
    return {"messages": [resp]}

g = StateGraph(ChatState)
g.add_node("chat", chat_node)
g.add_edge(START, "chat")
g.add_edge("chat", END)
# 编译时挂上 checkpointer，自动帮我们做持久化！
app = g.compile(checkpointer=saver)

# thread_id 是会话唯一标识，同一个 thread_id = 同一个会话的历史
config = {"configurable": {"thread_id": "demo-02"}}

# 多轮自动续上历史（checkpointer 帮我们存了）
app.invoke({"messages": [HumanMessage(content="我叫小明")]}, config=config)
app.invoke({"messages": [HumanMessage(content="我刚才说我叫什么？")]}, config=config)
final = app.invoke({"messages": [HumanMessage(content="再确认一次我的名字")]}, config=config)

print(f"💬 Agent 最终记得: {final['messages'][-1].content[:150]}")

print("\n✅ 全部完成！")
print("\n💡 现代记忆最佳实践:")
print("  - 简单场景 → 自己维护 messages + trim_messages")
print("  - 需要总结 → 自己写个 summary 函数（方式三）")
print("  - 生产级 → LangGraph + SqliteSaver/PostgresSaver（09）")
print("  - 老的 ConversationBufferMemory 等类已废弃，别再用了")
