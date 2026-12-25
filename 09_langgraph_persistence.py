"""
=====================================================================
09 —— Checkpointer 持久化
=====================================================================

📖 本 Demo 学什么？
  LangGraph 的 Checkpointer 是生产级 Agent 的基石。
  它帮你做 3 件大事：
  
  ┌────────────────────┬──────────────────────────────────────────┐
  │ 能力                │ 说明                                       │
  ├────────────────────┼──────────────────────────────────────────┤
  │ 1. 状态持久化        │ 把每次节点执行后的 State 自动存下来          │
  │ 2. 多会话隔离        │ 用 thread_id 区分不同会话的历史             │
  │ 3. 状态回滚          │ 可以回到任意历史 checkpoint，重新执行        │
  └────────────────────┴──────────────────────────────────────────┘

🎯 核心概念：
  thread_id —— 会话的唯一标识（类比数据库里的 session id）
  checkpoint —— 每次节点执行完存下来的 State 快照
  checkpoint_id —— 每个 checkpoint 有唯一 ID，用来定位历史

🎯 Checkpointer 实现：
  ┌───────────────┬──────────────────────┬─────────────────────────────┐
  │ 类              │ 后端                   │ 适用场景                     │
  ├───────────────┼──────────────────────┼─────────────────────────────┤
  │ MemorySaver    │ 内存                   │ 开发调试，demo               │
  │ SqliteSaver    │ SQLite (.db 文件)      │ 单机生产，轻量场景            │
  │ PostgresSaver  │ PostgreSQL             │ 多机分布式，高可用            │
  └───────────────┴──────────────────────┴─────────────────────────────┘

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/09_langgraph_persistence.py

💡 为什么要持久化？
  没持久化：进程重启 → 所有会话历史丢失 → 用户要重新开始
  有持久化：进程重启 → 从 SQLite 恢复 → 用户无感
  这就是为什么生产级 Agent 必须用 Checkpointer
"""

import os
from typing import TypedDict, Annotated
from operator import add

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_core.messages import HumanMessage, AIMessage

from llm import get_llm


# =====================================================================
# 1️⃣  准备一个简单的对话 Agent（带 Checkpointer）
# =====================================================================
print("=" * 60)
print("1️⃣  构建带 Checkpointer 的对话 Agent")
print("=" * 60)

class ChatState(TypedDict):
    messages: Annotated[list, add]

llm = get_llm(temperature=0)

def chat_node(state: ChatState) -> ChatState:
    """对话节点：把历史消息传给 LLM，返回回复"""
    resp = llm.invoke(state["messages"])
    print(f"  🤖 LLM: {resp.content[:60]}...")
    return {"messages": [resp]}

# 构造图
graph = StateGraph(ChatState)
graph.add_node("chat", chat_node)
graph.add_edge(START, "chat")
graph.add_edge("chat", END)

# ---------------------------------------------------------------------
# 💡 compile(checkpointer=xxx) —— 关键！
#   挂上 checkpointer 后，LangGraph 会自动在每次节点执行后存 State
#   同一个 thread_id 的多次 invoke 会自动续上之前的历史
# ---------------------------------------------------------------------

# 方式 1：MemorySaver（内存版，重启丢失）
memory_saver = MemorySaver()
agent_memory = graph.compile(checkpointer=memory_saver)

# 方式 2：SqliteSaver（持久化到文件，重启也在）
# ---------------------------------------------------------------------
# 💡 SqliteSaver 接收 sqlite3.Connection 或文件路径
#   ":memory:" 表示临时数据库，用文件路径就是真正持久化
# ---------------------------------------------------------------------
db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints.db")
sqlite_conn = SqliteSaver.from_conn_string(f"sqlite:///{db_path}")
agent_sqlite = graph.compile(checkpointer=sqlite_conn)

print(f"✅ 两个 Checkpointer 就绪:")
print(f"  - MemorySaver: 内存版")
print(f"  - SqliteSaver: {db_path}")
print()


# =====================================================================
# 2️⃣  多会话隔离 —— thread_id 的作用
# =====================================================================
print("=" * 60)
print("2️⃣  多会话隔离（thread_id）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 thread_id 是会话隔离的关键！
#   不同 thread_id = 不同会话，各自的历史独立存储
#   同一个 thread_id = 同一会话，多次 invoke 历史自动累积
# ---------------------------------------------------------------------

# 会话 A：小明
config_a = {"configurable": {"thread_id": "user-xiaoming"}}
print(f"🔵 会话 A (thread_id=user-xiaoming):")
agent_memory.invoke(
    {"messages": [HumanMessage(content="我叫小明，我喜欢 Python")]},
    config=config_a,
)
agent_memory.invoke(
    {"messages": [HumanMessage(content="我刚才说我喜欢什么？")]},
    config=config_a,
)

# 会话 B：小红（和会话 A 完全独立）
config_b = {"configurable": {"thread_id": "user-xiaohong"}}
print(f"\n🟢 会话 B (thread_id=user-xiaohong):")
agent_memory.invoke(
    {"messages": [HumanMessage(content="我叫小红，我喜欢 Go")]},
    config=config_b,
)
agent_memory.invoke(
    {"messages": [HumanMessage(content="我刚才说我喜欢什么？")]},
    config=config_b,
)

print("\n💡 两个会话的历史完全隔离！小明记得小明的事，小红记得小红的事")
print()


# =====================================================================
# 3️⃣  SqliteSaver 持久化验证
# =====================================================================
print("=" * 60)
print("3️⃣  SqliteSaver 持久化")
print("=" * 60)

# 用 SqliteSaver 做同样的测试
config_sqlite = {"configurable": {"thread_id": "persistent-demo"}}

print("📌 第一次调用（写入 SQLite）...")
agent_sqlite.invoke(
    {"messages": [HumanMessage(content="我叫持久化小明")]},
    config=config_sqlite,
)

print("📌 第二次调用（从 SQLite 读历史，自动续上）...")
agent_sqlite.invoke(
    {"messages": [HumanMessage(content="我刚才说我叫什么？")]},
    config=config_sqlite,
)

print(f"\n💾 数据库文件: {db_path}")
print(f"   这个文件里存了完整的会话历史，进程重启后依然存在")
print()


# =====================================================================
# 4️⃣  查看历史 + 状态回滚
# =====================================================================
print("=" * 60)
print("4️⃣  查看历史 + 状态回滚")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 Checkpointer 的隐藏大招：
#   get_state_history(config) → 拿到所有历史 checkpoint
#   get_state(config) → 拿到最新 checkpoint
#   回滚 = 把状态恢复到某个历史 checkpoint_id 然后继续执行
# ---------------------------------------------------------------------

# 先多跑几轮，产生足够多的 checkpoint
for i in range(3):
    agent_sqlite.invoke(
        {"messages": [HumanMessage(content=f"补充第 {i+1} 条信息：...")]},
        config=config_sqlite,
    )

# 取历史
history = list(sqlite_conn.get_state_history(config_sqlite))
print(f"📜 共有 {len(history)} 个 checkpoint:")
for i, h in enumerate(history):
    # h.config 里有 checkpoint_id，可以用来回滚
    last_msg_content = h.values["messages"][-1].content[:40] if h.values.get("messages") else "(空)"
    print(f"  [{i}] checkpoint_id={h.config['configurable'].get('checkpoint_id', '?')[:12]}... "
          f"→ {last_msg_content}")

# ---------------------------------------------------------------------
# 💡 状态回滚（回到更早的 checkpoint，重新执行）
# 实际使用场景：
#   - 用户觉得刚才回答不好，想重新来
#   - 代码逻辑有 bug，想回滚到 bug 之前的状态
#   - A/B 测试不同的处理方案
# ---------------------------------------------------------------------
if len(history) >= 2:
    # 回到倒数第 2 个 checkpoint
    rollback_target = history[-2]
    restore_config = rollback_target.config
    print(f"\n⏪ 回滚到 checkpoint [{len(history)-2}]...")
    # 直接用 restore_config 来 invoke，LangGraph 会从那个 checkpoint 继续
    restored = agent_sqlite.invoke(
        Command(resume="continue") if False else {},  # 普通 invoke 就行
        config=restore_config,
    )
    print(f"   ✅ 已回到历史状态，可继续执行")

print()


# =====================================================================
# 5️⃣  Cleanup —— 删除 demo 产生的 db 文件
# =====================================================================
print("=" * 60)
print("5️⃣  清理")
print("=" * 60)

try:
    sqlite_conn.close()
    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"🗑️  已删除 {db_path}")
except Exception as e:
    print(f"(清理时遇到异常，忽略: {e})")

print("\n✅ 全部完成！")
print("\n💡 Checkpointer 核心记忆点:")
print("  - compile(checkpointer=xxx) = 开启持久化")
print("  - thread_id 是会话隔离的关键（不同 thread_id = 不同历史）")
print("  - MemorySaver 开发用，SqliteSaver 轻量生产用，PostgresSaver 分布式用")
print("  - get_state_history() 看所有历史 checkpoint")
print("  - 状态回滚 = 用历史 checkpoint_id 的 config 继续 invoke")
print("  - 配合 interrupt() 实现跨进程审批（07 号 demo）")
