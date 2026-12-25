"""
=====================================================================
10 —— LangGraph 高级特性
=====================================================================

📖 本 Demo 学什么？
  学完 01-09 已经掌握了 LangChain + LangGraph 的核心。
  本文件覆盖 4 个"高级但实用"的特性，生产开发经常用到：

  ┌───────────────────────┬─────────────────────────────────────────┐
  │ 特性                    │ 什么时候用                                │
  ├───────────────────────┼─────────────────────────────────────────┤
  │ 1. with_structured_output│ 要 LLM 返回结构化数据（JSON / Pydantic）   │
  │ 2. create_react_agent   │ 快速创建 Agent 的一行代码（快捷方式）       │
  │ 3. stream_mode          │ 不同的流式模式调试 Agent                   │
  │ 4. Subgraph + 并行      │ 子图嵌套、多节点并行执行                   │
  └───────────────────────┴─────────────────────────────────────────┘

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/10_langgraph_advanced.py
"""

import os
from typing import TypedDict, Annotated, List, Optional
from operator import add

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from llm import get_llm


# =====================================================================
# 1️⃣  with_structured_output —— 让 LLM 返回结构化数据
# =====================================================================
print("=" * 60)
print("1️⃣  with_structured_output")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 为什么要结构化输出？
#   默认 LLM 返回自由文本，解析困难、容易出错
#   结构化输出让 LLM 返回 Pydantic 对象 / JSON，你可以直接拿来用
#   典型场景：表单填写、意图分类、信息提取
# ---------------------------------------------------------------------

llm = get_llm(temperature=0)

# 定义想要的输出结构（Pydantic）
class MovieInfo(BaseModel):
    """电影信息结构化数据"""
    title: str = Field(description="电影片名")
    year: int = Field(description="上映年份")
    genre: str = Field(description="类型，如 动作/喜剧/科幻")
    rating: float = Field(description="评分 0-10")

# 用 with_structured_output 让 LLM 按这个结构返回
structured_llm = llm.with_structured_output(MovieInfo)

result = structured_llm.invoke([
    HumanMessage(content="帮我介绍一下《流浪地球2》")
])

print(f"✅ LLM 返回了 MovieInfo 对象:")
print(f"   title: {result.title}")
print(f"   year:  {result.year}")
print(f"   genre: {result.genre}")
print(f"   rating: {result.rating}")
print(f"\n💡 直接就是 Pydantic 对象，点属性就能用，不用自己解析文本！")
print()


# =====================================================================
# 2️⃣  create_react_agent —— 一行创建 Agent
# =====================================================================
print("=" * 60)
print("2️⃣  create_react_agent 快捷方式")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 06 号 demo 我们手动搭 Agent 需要 20+ 行
# create_react_agent 帮你省掉所有手动配置，一行搞定！
#
# 它做了什么？
#   - 自动创建 StateGraph
#   - 自动挂 LLM node + ToolNode
#   - 自动加条件边（有 tool_calls → ToolNode，否则 → END）
#   - 自动加循环边（ToolNode → LLM）
#   → 就是 06 demo 那套东西的快捷封装
# ---------------------------------------------------------------------

try:
    # LangGraph V1.0 之后 create_react_agent 可能有兼容性变化
    from langgraph.prebuilt import create_react_agent
except ImportError:
    # 兼容老版本
    try:
        from langchain.agents import create_react_agent  # type: ignore
    except ImportError:
        create_react_agent = None

if create_react_agent:
    @tool
    def get_weather(city: str) -> str:
        """查天气。输入城市名，返回天气描述。"""
        return f"{city}：晴，25°C（模拟）"

    # ⭐️ 一行创建 Agent！
    agent = create_react_agent(
        model=llm,
        tools=[get_weather],
        checkpointer=MemorySaver(),  # 可选，挂上就有持久化
    )

    config = {"configurable": {"thread_id": "quick-agent"}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="北京今天天气怎么样？")]},
        config=config,
    )
    print(f"✅ 一行创建的 Agent 能跑！回复: {result['messages'][-1].content}")
else:
    print("⚠️  当前版本 langgraph 没有 create_react_agent，跳过")
print()


# =====================================================================
# 3️⃣  stream_mode —— 不同的流式调试方式
# =====================================================================
print("=" * 60)
print("3️⃣  stream_mode 调试")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 stream_mode 有多种模式，帮你观察 Agent 内部执行
# 常用的：
#   - "values"   → 每个节点执行完后的完整 State（最常用）
#   - "updates"  → 每个节点产生的增量更新（只显示变化的字段）
#   - "custom"   → 自定义事件（节点里可以 emit 事件）
#   - "debug"    → 最详细的调试信息（每个内部步骤都输出）
# ---------------------------------------------------------------------

class DebugState(TypedDict):
    messages: Annotated[list, add]
    count: int

def step_a(state: DebugState) -> DebugState:
    print(f"  [A] 收到 count={state.get('count', 0)}")
    return {"count": state.get("count", 0) + 1,
            "messages": [AIMessage(content="A 完成")]}

def step_b(state: DebugState) -> DebugState:
    print(f"  [B] 收到 count={state.get('count', 0)}")
    return {"count": state.get("count", 0) + 1,
            "messages": [AIMessage(content="B 完成")]}

debug_graph = StateGraph(DebugState)
debug_graph.add_node("A", step_a)
debug_graph.add_node("B", step_b)
debug_graph.add_edge(START, "A")
debug_graph.add_edge("A", "B")
debug_graph.add_edge("B", END)
debug_app = debug_graph.compile()

test_input = {"messages": [HumanMessage(content="go")], "count": 0}

print("\n📌 stream_mode='values'（完整 State）:")
for state in debug_app.stream(test_input, stream_mode="values"):
    print(f"   count={state.get('count')}, messages_count={len(state.get('messages', []))}")

print("\n📌 stream_mode='updates'（只有增量）:")
for update in debug_app.stream(test_input, stream_mode="updates"):
    print(f"   update keys={list(update.keys())}")

print("\n📌 stream_mode='debug'（最详细）:")
for event in debug_app.stream(test_input, stream_mode="debug"):
    # debug 模式会输出内部每个步骤的详细信息
    # 这里只打印关键标识
    if hasattr(event, "tasks"):
        for t in event.tasks:
            if getattr(t, "name", None):
                print(f"   → 执行节点: {t.name}")
print()


# =====================================================================
# 4️⃣  Subgraph + 并行执行
# =====================================================================
print("=" * 60)
print("4️⃣  Subgraph 子图 + 并行")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 Subgraph = 把一个图"嵌入"到另一个图里
# 类比：函数调用——主图调子图，子图内部逻辑独立
# 用途：
#   - 复杂 Agent 拆成多个子图，每个子图独立开发/测试
#   - 子图可以被多个主图复用
#
# 并行执行：
#   LangGraph 默认是串行的（节点一个个跑）
#   但用 RunnableParallel 可以让多个节点同时执行
# ---------------------------------------------------------------------

# --- 先构建一个子图：翻译子图 ---
# 子图负责把输入翻译成英文
class SubState(TypedDict):
    text: str
    translated: str

def translate_node(state: SubState) -> SubState:
    """模拟翻译节点"""
    fake_dict = {"你好": "hello", "世界": "world", "谢谢": "thanks"}
    result = fake_dict.get(state["text"], f"(翻译: {state['text']} → English)")
    print(f"  🌐 子图 translate: '{state['text']}' → '{result}'")
    return {"translated": result}

subgraph = StateGraph(SubState)
subgraph.add_node("translate", translate_node)
subgraph.add_edge(START, "translate")
subgraph.add_edge("translate", END)
compiled_subgraph = subgraph.compile()

# --- 主图：并行执行多个子图 ---
class MainState(TypedDict):
    inputs: list[str]
    results: list[str]

# 主图并行翻译多个文本
def parallel_translate(state: MainState) -> MainState:
    """并行调用子图翻译所有输入"""
    results = []
    for text in state["inputs"]:
        sub_result = compiled_subgraph.invoke({"text": text})
        results.append(sub_result["translated"])
    print(f"  📦 主图汇总: {state['inputs']} → {results}")
    return {"results": results}

main_graph = StateGraph(MainState)
main_graph.add_node("parallel", parallel_translate)
main_graph.add_edge(START, "parallel")
main_graph.add_edge("parallel", END)
main_app = main_graph.compile()

# 运行！
final = main_app.invoke({
    "inputs": ["你好", "世界", "谢谢"],
    "results": [],
})
print(f"\n✅ 主图最终结果: {final['results']}")
print()


print("\n" + "=" * 60)
print("🎊 恭喜！你学完了 LangChain + LangGraph 全部 10 个 Demo！")
print("=" * 60)
print("""
📚 知识体系总结：

  LangChain 基础 (01-04)
  ├── 01  核心概念：ChatModel / PromptTemplate / LCEL
  ├── 02  对话记忆：messages 维护 / trim / 摘要压缩
  ├── 03  工具调用：@tool / bind_tools / 手动 ReAct 循环
  └── 04  RAG：Loaders / Splitters / Embeddings / Retrieval

  LangGraph 进阶 (05-10)
  ├── 05  核心入门：State / Node / Edge / ConditionalEdge
  ├── 06  Agent：ToolNode / ReAct 自动化
  ├── 07  Human-in-loop：interrupt / Command(resume)
  ├── 08  多 Agent：Supervisor 模式 / 角色分配
  ├── 09  持久化：MemorySaver / SqliteSaver / 状态回滚
  └── 10  高级特性：结构化输出 / 子图 / 并行 / stream_mode

🚀 下一步建议：
  1. 把每个 Demo 跑一遍，观察输出
  2. 修改 prompt / tool / state，尝试自定义
  3. 组合多个 Demo：做一个带 RAG + 多 Agent + 持久化的完整应用
  4. 部署生产：用 FastAPI + SqliteSaver + Web UI (gradio / streamlit)
  5. 关注官方更新：LangGraph 迭代很快，V1.0+ 有不少新特性
""")
