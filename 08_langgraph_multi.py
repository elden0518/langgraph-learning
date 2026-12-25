"""
=====================================================================
08 —— 多 Agent 协作（Supervisor 模式）
=====================================================================

📖 本 Demo 学什么？
  单个 Agent 能力有限。让多个 Agent 分工协作——每个 Agent 专长一件事，
  有一个 Supervisor（总监/调度员）负责分配任务、协调进度。

🎯 类比现实世界：
  一个创业团队：
    - 👨‍💼 Supervisor（老板）  → 决定谁做什么，汇总结果
    - 🔍 Researcher（研究员） → 上网查资料
    - 👨‍💻 Coder（程序员）     → 写代码
    - ✍️ Writer（写作者）     → 把结果写成报告

🎯 执行流程：
  ┌──────────┐
  │  USER    │
  └────┬─────┘
       │
       ▼
  ┌──────────────┐   决定给谁？  ┌───────────┐
  │  Supervisor  │──────────────▶│ Researcher│──┐
  └──────────────┘               └───────────┘  │
       │  ▲                                      │
       │  │ 结果回来                              │ 结果回来
       │  │                                      │
       │  │                  ┌──────────┐        │
       │  └──────────────────│  Coder   │◀───────┘
       │                     └──────────┘        │
       │  ▲                                      │
       │  │                                      │
       │  │                  ┌──────────┐        │
       │  └──────────────────│ Writer   │◀───────┘
       │                     └──────────┘
       ▼
    最终答案

🎯 本 Demo 的实现思路：
  - 每个 Agent 都是一个 LangGraph StateGraph
  - Supervisor 用条件边决定下一个该谁干活
  - 用一个统一的 State（包含 messages 和 next 字段）做协调

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/08_langgraph_multi.py

💡 多 Agent 适合什么场景？
  - 任务类型多样、需要不同专业能力
  - 需要并行（多个 Agent 同时干活）
  - 复杂工作流（A 的结果是 B 的输入）
  - 注意：多 Agent 不一定比单 Agent 好！简单任务别用多 Agent， overhead 大
"""

from typing import TypedDict, Annotated, Literal
from operator import add

from langgraph.graph import StateGraph, START, END

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from llm import get_llm


# =====================================================================
# 1️⃣  定义统一的 State
# =====================================================================
print("=" * 60)
print("1️⃣  定义 State 和各 Agent 的角色 prompt")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 多 Agent 共享的 State
#   messages  —— 所有 Agent 产生的消息都存这里（add reducer 自动追加）
#   next_agent —— Supervisor 决定的下一个该执行的 Agent 名字
#                 值可以是 "researcher" / "coder" / "writer" / "END"
# ---------------------------------------------------------------------

class MultiAgentState(TypedDict):
    messages: Annotated[list, add]
    next_agent: str

llm = get_llm(temperature=0)

# 每个 Agent 的 System Prompt（定义角色和能力范围）
ROLE_PROMPTS = {
    "supervisor": (
        "你是团队总监，负责给下属分配任务。"
        "你有三个下属：\n"
        "  - researcher: 上网查资料、收集信息\n"
        "  - coder: 写代码、调试、技术实现\n"
        "  - writer: 把结果整理成清晰的报告\n"
        "\n"
        "根据用户的需求，规划任务并决定第一步交给谁。\n"
        "如果任务已完成，就说 END。\n"
        "只输出一个 agent 名字（researcher/coder/writer/END），不要其他内容。"
    ),
    "researcher": (
        "你是一名资深研究员，擅长快速收集和整理信息。\n"
        "你的工作：根据 Supervisor 的指令，模拟'上网搜索'并整理关键信息。\n"
        "输出要简洁、有重点，适合交给 coder 或 writer 继续处理。"
    ),
    "coder": (
        "你是一名资深 Python 程序员。\n"
        "你的工作：根据 Supervisor 的指令和 researcher 提供的信息，编写高质量代码。\n"
        "代码要可运行、有注释、考虑边界情况。"
    ),
    "writer": (
        "你是一名技术写作者。\n"
        "你的工作：把 researcher 和 coder 的工作成果整合成一份清晰、易懂的报告。\n"
        "报告要有结构（标题、要点、代码块、总结）。"
    ),
}

print("✅ 定义了 4 个角色: supervisor / researcher / coder / writer")
print()


# =====================================================================
# 2️⃣  定义各 Agent 的节点函数
# =====================================================================
print("=" * 60)
print("2️⃣  定义各 Agent 节点")
print("=" * 60)

def create_agent_node(role: str):
    """
    工厂函数：根据角色名创建一个 Agent 节点函数
    
    💡 为什么用工厂？
      每个角色的节点逻辑几乎一样（调 LLM，加上自己的 system prompt），
      只是 prompt 不同。工厂函数避免重复代码。
    """
    system_prompt = SystemMessage(content=ROLE_PROMPTS[role])
    
    def agent_node(state: MultiAgentState) -> MultiAgentState:
        # 拼消息：system + 历史 messages
        msgs = [system_prompt] + state["messages"]
        resp = llm.invoke(msgs)
        print(f"  🤖 [{role.upper()}] 输出: {resp.content[:80]}...")
        
        # Supervisor 比较特殊：它还要决定 next_agent
        if role == "supervisor":
            next_val = resp.content.strip().lower()
            if next_val not in ("researcher", "coder", "writer", "end"):
                next_val = "end"
            return {
                "messages": [AIMessage(content=f"[Supervisor 分配给: {next_val}]")],
                "next_agent": next_val,
            }
        
        # 其他角色直接输出结果
        return {
            "messages": [AIMessage(content=f"[{role.upper()}]: {resp.content}")],
        }
    
    return agent_node

# 为每个角色创建节点函数
supervisor_node = create_agent_node("supervisor")
researcher_node = create_agent_node("researcher")
coder_node = create_agent_node("coder")
writer_node = create_agent_node("writer")

print("✅ 创建了 4 个 Agent 节点函数")
print()


# =====================================================================
# 3️⃣  组装 Supervisor 模式的图
# =====================================================================
print("=" * 60)
print("3️⃣  组装图（Supervisor 模式）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 Supervisor 模式的核心：
#   图的结构是一个"星型"：Supervisor 在中心，其他 Agent 是叶子
#   - START → supervisor
#   - supervisor → 条件边 → researcher / coder / writer / END
#   - researcher/coder/writer → 都回到 supervisor（让它重新分配）
# ---------------------------------------------------------------------

graph = StateGraph(MultiAgentState)

# 添加所有节点
graph.add_node("supervisor", supervisor_node)
graph.add_node("researcher", researcher_node)
graph.add_node("coder", coder_node)
graph.add_node("writer", writer_node)

# 入口
graph.add_edge(START, "supervisor")

# Supervisor 的条件路由
graph.add_conditional_edges(
    "supervisor",
    lambda s: s["next_agent"],
    {
        "researcher": "researcher",
        "coder": "coder",
        "writer": "writer",
        "end": END,
    },
)

# 其他 Agent 干完活 → 回到 Supervisor（让它决定下一步）
graph.add_edge("researcher", "supervisor")
graph.add_edge("coder", "supervisor")
graph.add_edge("writer", "supervisor")

multi_agent_app = graph.compile()

print("✅ 多 Agent 图组装完毕！")
print("  结构: START → supervisor → [researcher/coder/writer] → supervisor → ... → END")
print()


# =====================================================================
# 4️⃣  运行多 Agent 协作
# =====================================================================
print("=" * 60)
print("4️⃣  运行多 Agent 协作")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 测试一个需要多步协作的复杂任务
# 用户问"帮我分析 Python 和 Go 的优劣，并写一段性能对比代码"
# 理想流程：
#   Supervisor → Researcher（查资料）→ Coder（写代码）→ Writer（写报告）→ END
# ---------------------------------------------------------------------

user_task = (
    "帮我分析 Python 和 Go 在高并发场景下的优劣，"
    "并写一段简单的并发性能对比代码，最后整理成一份报告。"
)

print(f"\n🎯 用户任务: {user_task}")
print("─" * 60)

final_state = None
for state in multi_agent_app.stream(
    {"messages": [HumanMessage(content=user_task)], "next_agent": "supervisor"},
    stream_mode="values",
):
    final_state = state
    
# 最终报告在 writer 最后输出的 AIMessage 里
print("\n" + "─" * 60)
print("📝 最终报告（最后一条消息）:")
print("─" * 60)
print(final_state["messages"][-1].content[:300])

print("\n\n✅ 全部完成！")
print("\n💡 多 Agent 核心记忆点:")
print("  - 多 Agent = 多个专长 Agent + 一个 Supervisor 协调")
print("  - Supervisor 用条件边决定谁先做、谁后做")
print("  - 所有 Agent 共享同一份 State（messages 列表）")
print("  - 每个 Agent 干完活都回到 Supervisor，让它重新规划")
print("  - 多 Agent 不是银弹！简单任务用单 Agent 更快更准")
print("  - LangGraph 还有 Subgraph 模式（把一个图嵌进另一个图），见 10 号 demo")
