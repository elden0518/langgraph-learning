"""
=====================================================================
06 —— LangGraph Agent（ReAct 模式自动化）
=====================================================================

📖 本 Demo 学什么？
  03 号 demo 里我们手动实现了"工具调用循环"（ReAct 模式）。
  那有 5 步要写，还得自己管 messages、ToolMessage、迭代次数...

  LangGraph 把这个流程自动化了！核心武器：
    ✨ ToolNode —— 帮你执行工具、封装 ToolMessage、追加进 state

🎯 对比：
  ┌─────────────────────────┬────────────────────────────────────────┐
  │ 手动实现 (03 demo)       │ LangGraph ToolNode (本 demo)            │
  ├─────────────────────────┼────────────────────────────────────────┤
  │ 自己写 while 循环        │ StateGraph 自动循环                     │
  │ 手动判断 tool_calls      │ ConditionalEdge 自动路由                │
  │ 手动执行工具 + 封装结果   │ ToolNode 自动执行 + 自动封装 ToolMessage │
  │ 管理 messages 历史       │ State 自动追加                          │
  │ 写 30+ 行代码            │ 写 10 行以内                            │
  └─────────────────────────┴────────────────────────────────────────┘

🎯 本 Demo 的执行流程：
  ┌────────┐   ┌──────────┐   tool_calls?   ┌──────────┐   tool_calls?   ┌─────┐
  │ START  │──▶│  LLM Node│──┬─────────────▶│ ToolNode │──┬──────────────▶│ END │
  └────────┘   └──────────┘  │ 是           └──────────┘  │ 是             └─────┘
                             │                            │
                             └──────── 否 ─────────▶ END  └──────── 否 ─────▶ END
                               (LLM 直接回答，不用调工具)            (工具执行完再问 LLM)

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/06_langgraph_agent.py

💡 ReAct 模式 = Reasoning + Acting
  Reasoning（思考）：LLM 分析问题、决定要不要调工具
  Acting（行动）：执行工具、把结果喂回去
  LangGraph 让你只写"思考"（LLM Node）和"行动"（ToolNode），循环自动跑
"""

import math
from datetime import datetime
from typing import TypedDict, Annotated
from operator import add

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage

from llm import get_llm


# =====================================================================
# 1️⃣  定义工具（和 03 demo 一样）
# =====================================================================
print("=" * 60)
print("1️⃣  定义工具")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 @tool 装饰器把 Python 函数变成 LangChain Tool 对象
# docstring 和类型注解决定了 LLM 怎么"看"这个工具
# ---------------------------------------------------------------------

@tool
def get_current_time() -> str:
    """获取当前的日期和时间。当用户问'现在几点'、'今天几号'时使用。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def calculator(expression: str) -> float:
    """计算一个数学表达式，支持加减乘除、幂运算。
    输入如 '2 + 3 * 4' 或 'math.sqrt(16)'。
    """
    try:
        return float(eval(expression, {"__builtins__": {}}, {"math": math}))
    except Exception as e:
        return float(f"ERROR: {e}")

@tool
def search_weather(city: str) -> str:
    """查询指定城市的天气，返回温度和天气描述。
    
    参数: city - 城市名，如 '北京'、'上海'
    """
    fake_db = {"北京": "晴，25°C", "上海": "多云，28°C", "广州": "小雨，30°C"}
    return fake_db.get(city, f"暂无 {city} 的天气数据")

tools = [get_current_time, calculator, search_weather]
print(f"✅ 注册了 {len(tools)} 个工具:")
for t in tools:
    print(f"  - {t.name}: {t.description[:50]}")
print()


# =====================================================================
# 2️⃣  定义 State 和 LLM Node
# =====================================================================
print("=" * 60)
print("2️⃣  State + LLM Node")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 State 只需要 messages（Agent 最简化的状态）
# add reducer 自动合并，节点只返回新产生的消息
# ---------------------------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list, add]

llm = get_llm(temperature=0).bind_tools(tools)  # ⭐️ 关键：把 tools 绑到 LLM 上！

def llm_node(state: AgentState) -> AgentState:
    """
    LLM 节点：调用 LLM，返回新的消息
    
    LLM 可能返回：
    - AIMessage（有 content）= 直接回答了
    - AIMessage（有 tool_calls）= 想调工具
    
    不管哪种情况，LangGraph 后续的 ConditionalEdge 会自动分流
    """
    response = llm.invoke(state["messages"])
    print(f"  🤖 LLM 输出: tool_calls={bool(response.tool_calls)}, "
          f"content='{response.content[:40] if response.content else '(空)'}'")
    return {"messages": [response]}

print("✅ AgentState + llm_node 定义完毕")
print()


# =====================================================================
# 3️⃣  组装 Agent 图（核心代码！）
# =====================================================================
print("=" * 60)
print("3️⃣  组装 Agent 图")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 这就是 LangGraph 帮你自动化的魔法：
#   对比 03 demo 里 30 行的 while 循环，这里只需要：
#   1. 加一个 llm_node
#   2. 加一个 ToolNode（langgraph.prebuilt 里现成的！）
#   3. 加两条边 + 一条条件边
#   4. compile()
#   → 完事！LangGraph 帮你处理循环、迭代、ToolMessage 封装...
# ---------------------------------------------------------------------

graph = StateGraph(AgentState)

# 添加节点
graph.add_node("llm", llm_node)
graph.add_node("tools", ToolNode(tools))  # ⭐️ LangGraph 内置！帮你执行所有工具

# 添加边
graph.add_edge(START, "llm")  # 入口先走 LLM

# ---------------------------------------------------------------------
# 💡 关键条件边：LLM 跑完后，要不要去 ToolNode？
#   判断条件：LLM 返回的 AIMessage 里有没有 tool_calls
#   - 有 → 去 ToolNode 执行工具
#   - 没有 → 去 END（LLM 已经给出最终答案了）
# ---------------------------------------------------------------------
graph.add_conditional_edges(
    "llm",
    lambda state: "tools" if state["messages"][-1].tool_calls else END,
)

# ToolNode 执行完工具 → 必须回到 LLM（让 LLM 看工具结果，继续思考或给出最终答案）
graph.add_edge("tools", "llm")

# 编译
agent = graph.compile()

# 可以把图画成 mermaid（注释掉需要安装依赖）
agent.get_graph().draw_mermaid_png(output_file_path="demo06_graph.png")

print("✅ Agent 图组装完毕！执行流程:")
print("  START → llm → [有tool_calls?] → tools → llm → ... → [无tool_calls?] → END")
print()


# =====================================================================
# 4️⃣  运行 Agent —— 三种测试场景
# =====================================================================
print("=" * 60)
print("4️⃣  运行 Agent")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 三种典型场景：
#   场景 1：不需要调工具（LLM 直接回答）
#   场景 2：需要调一个工具（简单 ReAct）
#   场景 3：需要调多个工具（复杂 ReAct）
# ---------------------------------------------------------------------

test_cases = [
    ("场景 1：LLM 直接回答（不需要工具）", "你好，你是谁？"),
    ("场景 2：调一个工具", "现在几点了？"),
    ("场景 3：调多个工具（算天气+数学）", 
     "如果我现在去北京，那边天气怎么样？顺便帮我算一下 123 * 456"),
]

for title, question in test_cases:
    print(f"\n{'─' * 50}")
    print(f"🤔 {title}")
    print(f"   问题: {question}")
    print(f"{'─' * 50}")
    
    # stream_mode="values" 可以看到每一步的 State 变化
    final_state = None
    for state in agent.stream(
        {"messages": [HumanMessage(content=question)]},
        stream_mode="values",
    ):
        final_state = state
    
    # 最后一条 AIMessage 就是 LLM 的最终回复
    last_msg = final_state["messages"][-1]
    print(f"\n  🎯 最终答案: {last_msg.content}")


print("\n✅ 全部完成！")
print("\n💡 Agent 核心记忆点:")
print("  - Agent = StateGraph + LLM Node + ToolNode")
print("  - ToolNode 帮你执行工具 + 封装 ToolMessage + 追加进 state")
print("  - 条件边决定流程：LLM 输出有 tool_calls → 去 ToolNode，否则 → END")
print("  - ToolNode 执行完必须回到 LLM（让 LLM 基于工具结果继续思考）")
print("  - 对比手动实现：LangGraph 省掉了 30+ 行的 while 循环")
