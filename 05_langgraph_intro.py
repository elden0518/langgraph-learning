"""
=====================================================================
05 —— LangGraph 核心入门（StateGraph）
=====================================================================

📖 本 Demo 学什么？
  终于进入 LangGraph 了！LangGraph 可以理解为"带状态的有向图"。
  核心思想：把 AI 工作流画成一张图，节点是步骤，边是流转。

🎯 LangGraph vs LangChain 到底啥区别？
  ┌──────────────┬────────────────────────┬────────────────────────┐
  │              │ LangChain               │ LangGraph              │
  ├──────────────┼────────────────────────┼────────────────────────┤
  │ 比喻          │ 流水线（Linear）         │ 状态机 / 有向图         │
  │ 流程控制       │ 只能单向流（LCEL）       │ 任意分支、循环、条件跳转 │
  │ 状态管理       │ 要自己维护 messages     │ State 自动管理          │
  │ 持久化         │ 无（靠外部）             │ Checkpointer 内置       │
  │ Human-in-loop  │ 要自己实现               │ interrupt() 一行搞定    │
  │ 适用场景       │ 简单的 RAG 链、单步调用   │ Agent、多轮、复杂工作流 │
  └──────────────┴────────────────────────┴────────────────────────┘

🎯 本文件覆盖核心概念：
  1. State          —— 节点之间共享的数据结构
  2. Node           —— 图里的一个"步骤"（Python 函数）
  3. Edge           —— 节点之间的连线
  4. ConditionalEdge —— 条件分支（if/else/switch）
  5. StateGraph     —— 把节点和边组装成可执行的图

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/05_langgraph_intro.py

💡 记住 LangGraph 的 5 步构建流程：
  ① 定义 State 类型 → ② 创建 StateGraph → ③ 添加 Node → ④ 添加 Edge → ⑤ compile()
"""

from typing import TypedDict, Annotated
from operator import add

from langgraph.graph import StateGraph, START, END

from llm import get_llm
from langchain_core.messages import HumanMessage, AIMessage


# =====================================================================
# 1️⃣  定义 State —— 节点之间共享的数据
# =====================================================================
print("=" * 60)
print("1️⃣  定义 State")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 State 是 LangGraph 的核心数据结构！
#
# 用 TypedDict 定义，类似 Pydantic model 但更轻量
# State 在图的每个节点之间传递，所有节点读写同一份 State
#
# Annotated[list, add] 是什么意思？
#   - list → 字段类型是 list
#   - add  → reducer 函数：如果两个节点都写了 messages，就自动用 add() 合并
#            （默认是覆盖，用 add 就是追加）
#
# 为什么用 add reducer？
#   因为每个节点只返回增量（新产生的消息），LangGraph 自动帮你 merge
# ---------------------------------------------------------------------

class ChatState(TypedDict):
    messages: Annotated[list, add]   # 消息列表，节点返回的会被自动追加
    user_input: str                   # 用户原始输入
    intent: str                       # LLM 识别出的意图
    response: str                     # 最终回复

print("✅ ChatState 定义完毕")
print("  - messages: 消息列表（自动追加）")
print("  - user_input: 用户输入")
print("  - intent: 意图分类结果")
print("  - response: 最终回复")
print()


# =====================================================================
# 2️⃣  定义 Node —— 图里的每个"步骤"
# =====================================================================
print("=" * 60)
print("2️⃣  定义 Node")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 Node 就是一个 Python 函数！
#   签名：def node_name(state: State) -> State
#   输入：当前的 State
#   输出：要更新的字段（dict），不用返回整个 State！
#
# LangGraph 自动把返回的 dict merge 到 State 里
# ---------------------------------------------------------------------

llm = get_llm(temperature=0)

def collect_input(state: ChatState) -> ChatState:
    """节点 1：收集用户输入 → 存进 state"""
    print(f"  📥 collect_input: 收到输入 '{state['user_input']}'")
    return {
        "messages": [HumanMessage(content=state["user_input"])],
    }

def classify_intent(state: ChatState) -> ChatState:
    """节点 2：LLM 识别用户意图（天气 / 计算 / 闲聊）"""
    prompt = (
        "请把用户的问题分类为以下三种之一：\n"
        "  - weather: 和天气有关\n"
        "  - calculate: 和数学计算有关\n"
        "  - chat: 其他一切闲聊\n"
        "只输出分类词，不要其他内容。\n\n"
        f"用户问题: {state['user_input']}"
    )
    resp = llm.invoke([HumanMessage(content=prompt)])
    intent = resp.content.strip().lower()
    # 兜底：LLM 可能输出怪东西，归为 chat
    if intent not in ("weather", "calculate", "chat"):
        intent = "chat"
    print(f"  🔍 classify_intent: 识别为 '{intent}'")
    return {"intent": intent}

def handle_weather(state: ChatState) -> ChatState:
    """节点 3a：处理天气查询"""
    fake_db = {"北京": "晴 25°C", "上海": "多云 28°C", "广州": "小雨 30°C"}
    city = "北京"  # demo 简化，实际应该从 LLM 解析出城市
    answer = f"{city}今天{fake_db.get(city, '暂无数据')}"
    print(f"  🌤️ handle_weather: {answer}")
    return {
        "response": answer,
        "messages": [AIMessage(content=answer)],
    }

def handle_calculate(state: ChatState) -> ChatState:
    """节点 3b：处理计算请求"""
    import math
    prompt = (
        f"从这个问题里提取出数学表达式，只输出表达式：\n{state['user_input']}"
    )
    expr = llm.invoke([HumanMessage(content=prompt)]).content.strip()
    try:
        result = eval(expr, {"__builtins__": {}}, {"math": math})
        answer = f"计算结果: {expr} = {result}"
    except Exception as e:
        answer = f"抱歉，计算出错了: {e}"
    print(f"  🧮 handle_calculate: {answer}")
    return {
        "response": answer,
        "messages": [AIMessage(content=answer)],
    }

def handle_chat(state: ChatState) -> ChatState:
    """节点 3c：处理闲聊"""
    resp = llm.invoke(state["messages"])
    print(f"  💬 handle_chat: {resp.content[:40]}...")
    return {
        "response": resp.content,
        "messages": [AIMessage(content=resp.content)],
    }

def finalize(state: ChatState) -> ChatState:
    """节点 4：收尾（可以做日志、后处理等）"""
    print(f"  ✅ finalize: 完成回复")
    return {}  # 什么都不更新，纯粹是个流程节点

print("✅ 定义了 6 个 Node: collect_input → classify_intent → (weather|calculate|chat) → finalize")
print()


# =====================================================================
# 3️⃣  组装 StateGraph —— 添加节点和边
# =====================================================================
print("=" * 60)
print("3️⃣  组装 StateGraph")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 构图的直觉：
#   把 StateGraph 想象成一张空白画布
#   add_node() = 在画布上画一个圆圈（节点）
#   add_edge() = 在两个圆圈之间画一条直线
#   add_conditional_edges() = 在某个节点后画一个"岔路口"
#   compile()  = 告诉 LangGraph "画好了，帮我变成可执行程序"
# ---------------------------------------------------------------------

# ① 创建图，指定 State 类型
graph = StateGraph(ChatState)

# ② 把所有 Node 加进去
graph.add_node("collect", collect_input)
graph.add_node("classify", classify_intent)
graph.add_node("weather", handle_weather)
graph.add_node("calculate", handle_calculate)
graph.add_node("chat", handle_chat)
graph.add_node("finalize", finalize)

# ③ 添加固定边
graph.add_edge(START, "collect")       # START → collect（入口）
graph.add_edge("collect", "classify")  # collect → classify
graph.add_edge("weather", "finalize")  # weather → finalize
graph.add_edge("calculate", "finalize")# calculate → finalize
graph.add_edge("chat", "finalize")     # chat → finalize
graph.add_edge("finalize", END)        # finalize → END（出口）

# ---------------------------------------------------------------------
# 💡 Conditional Edges（条件边）—— 图的灵魂！
#   graph.add_conditional_edges(
#       "classify",              # 从哪个节点出发
#       lambda s: s["intent"],   # 判断函数：返回一个字符串（路由 key）
#       {                        # 路由表：key → 目标节点
#           "weather": "weather",
#           "calculate": "calculate",
#           "chat": "chat",
#       }
#   )
#   意思：classify 节点跑完后，看 state["intent"] 是什么，跳去对应节点
# ---------------------------------------------------------------------
graph.add_conditional_edges(
    "classify",
    lambda s: s["intent"],
    {
        "weather": "weather",
        "calculate": "calculate",
        "chat": "chat",
    },
)

# ④ 编译！
app = graph.compile()

# 可以把图画成 mermaid（注释掉需要安装依赖）
# app.get_graph().draw_mermaid_png(output_file_path="demo05_graph.png")

print("✅ StateGraph 组装完成！执行流程:")
print("  START → collect → classify → [weather | calculate | chat] → finalize → END")
print()


# =====================================================================
# 4️⃣  运行 —— invoke / stream 两种方式
# =====================================================================
print("=" * 60)
print("4️⃣  运行图")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 两种运行方式：
#   invoke(input) —— 阻塞等全部跑完，返回最终 State
#   stream(input) —— 流式，每跑完一个节点就 yield 一次中间 State
# ---------------------------------------------------------------------

test_inputs = [
    "今天北京天气怎么样？",
    "帮我算一下 123 * 456",
    "你好呀，你是谁？",
]

for user_text in test_inputs:
    print(f"\n--- 测试输入: '{user_text}' ---")
    
    # 方式 1：invoke —— 一把梭
    # result = app.invoke({"user_input": user_text})
    # print(f"  意图: {result['intent']}")
    # print(f"  回复: {result['response']}")
    
    # 方式 2：stream —— 可以看到每个节点的执行顺序（更爽！）
    for event in app.stream({"user_input": user_text}, stream_mode="values"):
        # event 是中间 State
        if "response" in event and event["response"]:
            print(f"  🎯 最终回复: {event['response'][:100]}")

print("\n✅ 全部完成！")
print("\n💡 LangGraph 核心记忆点:")
print("  - State = 所有节点共享的数据（用 TypedDict 定义）")
print("  - Node = Python 函数，输入 State，输出要更新的字段 dict")
print("  - Edge = 节点之间的流转，START 和 END 是特殊节点")
print("  - ConditionalEdge = if/else 分支，实现复杂流程控制")
print("  - compile() 把图变成可执行程序")
print("  - invoke() 一把梭，stream() 可观察执行过程")
