"""
=====================================================================
07 —— Human-in-the-loop（人机协同）
=====================================================================

📖 本 Demo 学什么？
  有些 Agent 决策不能全自动——必须人来确认才能继续执行。
  比如：
    - Agent 要调"删除数据库"工具 → 必须人工点"确认"
    - Agent 要提交"100 万的付款" → 必须人工审批
    - Agent 要发送"群发邮件" → 必须人工 review 内容

  LangGraph 解决这个问题的武器：
    ✨ interrupt() —— 暂停图的执行，等人工介入
    ✨ Command(resume=xxx) —— 人工给图"发信号"，让它继续跑

🎯 执行流程：
  ┌──────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐
  │ START │──▶│ LLM (决策)   │──▶│ interrupt()  │──▶│ 人工介入      │
  └──────┘   └──────────────┘   └──────────────┘   └──────────────┘
       │                                                     │
       │                                                     ▼
       │                                              Command(resume=xxx)
       │                                                     │
       └──────────────── 继续执行 ◀──────────────────────────┘

🎯 本 Demo 分两部分：
  Part 1: 基础 interrupt + resume
  Part 2: 配合 checkpointer 实现跨进程人工审批

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/07_langgraph_human.py

💡 对比：没有 LangGraph 的时候你要怎么实现？
  - 自己设个 pending 状态存数据库
  - 前端轮询 pending 状态
  - 后端提供审批接口，收到审批后继续执行
  - 各种边界情况处理（超时、重复审批...）
  LangGraph 这俩 API 把这一切都简化了！
"""

import sys
import uuid
from typing import TypedDict, Annotated
from operator import add

# Windows 控制台默认 GBK 编码，emoji 打印会报 UnicodeEncodeError
# 强制切到 UTF-8，保证 ✈️🔒 等符号能正常输出
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from langchain_core.messages import HumanMessage, AIMessage

from llm import get_llm


# =====================================================================
# Part 1：基础 interrupt + resume
# =====================================================================
print("=" * 60)
print("Part 1: 基础 interrupt + resume")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 场景：Agent 帮你订机票，但价格超过 1000 元必须人工确认
# ---------------------------------------------------------------------

class FlightState(TypedDict):
    messages: Annotated[list, add]
    flight_price: float
    decision: str

llm = get_llm(temperature=0)

def search_flight(state: FlightState) -> FlightState:
    """节点 1：查机票（模拟返回一个价格）"""
    price = round(800 + 500 * abs(hash(str(state["messages"])) % 100) / 100, 2)
    print(f"  ✈️ 查到机票价格: ¥{price}")
    return {
        "flight_price": price,
        "messages": [AIMessage(content=f"查到机票价格 ¥{price}")],
    }

def human_review(state: FlightState) -> FlightState:
    """
    节点 2：人工审批
    
    interrupt() 会：
      1. 暂停图的执行，保存当前状态
      2. 把括号里的内容作为"等待人类回复"的提示
      3. 下一次 resume 时，interrupt() 的返回值就是 Command(resume=xxx) 里的 xxx
    """
    price = state["flight_price"]
    
    # 用 interrupt 暂停，等人工决定
    human_decision = interrupt(
        f"⚠️ 机票价格 ¥{price}，是否确认下单？(输入 approve 或 reject)"
    )
    
    print(f"  👤 人工决定: {human_decision}")
    
    if human_decision == "approve":
        msg = AIMessage(content=f"✅ 已确认，机票 ¥{price} 下单成功！")
        return {"decision": "approved", "messages": [msg]}
    else:
        msg = AIMessage(content=f"❌ 已拒绝 ¥{price} 的机票")
        return {"decision": "rejected", "messages": [msg]}

def book_or_reject(state: FlightState) -> FlightState:
    """节点 3：最终处理（根据 decision 分支）"""
    decision = state["decision"]
    print(f"  🎯 最终处理: {decision}")
    return {}  # 不需要额外更新

# 组装图
graph1 = StateGraph(FlightState)
graph1.add_node("search", search_flight)
graph1.add_node("review", human_review)
graph1.add_node("finish", book_or_reject)

graph1.add_edge(START, "search")
graph1.add_edge("search", "review")
graph1.add_conditional_edges(
    "review",
    lambda s: "finish" if s["decision"] in ("approved", "rejected") else "review",
)
graph1.add_edge("finish", END)

app1 = graph1.compile()

app1.get_graph().draw_mermaid_png(output_file_path="demo07_graph.png")

# 运行（带 MemorySaver 才能支持 interrupt/resume 的暂停恢复）
saver1 = MemorySaver()
app1 = graph1.compile(checkpointer=saver1)

config = {"configurable": {"thread_id": "flight-demo-1"}}

# 第一次 invoke → 会在 interrupt() 处暂停，返回空结果
result = app1.invoke(
    {"messages": [HumanMessage(content="帮我订一张去北京的机票")]},
    config=config,
)
# 看一下 state 里存了什么（有 __interrupt__ 说明暂停了）
# LangGraph 1.x：用 app.get_state(config) 替代旧的 saver.get_tuple(config).state
snapshot = app1.get_state(config)
state = snapshot.values
print(f"result: {result}")
print(f"\n  🔒 图已暂停！__interrupt__ 字段: {state.get('__interrupt__')}")

# ---------------------------------------------------------------------
# 💡 第二次调用：用 Command(resume=...) 让图继续跑
#   Command(resume="approve") = 模拟人类点击"同意"按钮
#   Command(resume="reject") = 模拟人类点击"拒绝"按钮
# ---------------------------------------------------------------------
print("\n  → 模拟人工点击 'approve'...")
result2 = app1.invoke(Command(resume="approve"), config=config)
last_msg = result2["messages"][-1]
print(f"  🎯 最终结果: {last_msg.content}")
print()


# =====================================================================
# Part 2：跨进程人工审批（checkpointer 的真正威力）
# =====================================================================
print("=" * 60)
print("Part 2: 跨进程场景（checkpointer 持久化）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 Part 1 是内存版，进程重启就丢了
# 生产环境应该用 SqliteSaver / PostgresSaver：
#   1. Web 请求进来 → Agent 开始跑 → interrupt() → 状态存 SQLite → 返回"等待审批"
#   2. 前端等用户点击 → 用户点"批准" → 后端拿 thread_id + Command(resume=...) 继续跑
#
# 这里用内存版模拟跨函数调用（实际换 SqliteSaver 就行）
# ---------------------------------------------------------------------

class ApprovalState(TypedDict):
    messages: Annotated[list, add]
    task: str
    amount: float
    approved: bool

def plan_task(state: ApprovalState) -> ApprovalState:
    """Agent 规划任务，需要审批"""
    task = state["messages"][-1].content
    amount = round(abs(hash(task) % 50000) + 1000, 2)
    print(f"  🤖 规划任务: {task}, 预估金额: ¥{amount}")
    return {
        "task": task,
        "amount": amount,
        "messages": [AIMessage(content=f"建议执行: {task}，预估 ¥{amount}")],
    }

def human_approval(state: ApprovalState) -> ApprovalState:
    """人工审批节点"""
    approved = interrupt(
        f"💼 任务 '{state['task']}' 需要审批，金额 ¥{state['amount']}。"
        f"\n批准吗？(输入 yes/no)"
    )
    approved = approved == "yes"
    print(f"  👤 审批结果: {'批准' if approved else '拒绝'}")
    return {
        "approved": approved,
        "messages": [AIMessage(content=f"审批: {'批准' if approved else '拒绝'}")],
    }

def execute(state: ApprovalState) -> ApprovalState:
    """执行或拒绝"""
    if state["approved"]:
        print(f"  ✅ 已执行任务: {state['task']}")
        return {"messages": [AIMessage(content=f"任务已执行！")]}
    else:
        print(f"  ❌ 任务被拒绝")
        return {"messages": [AIMessage(content=f"任务已取消。")]}

# 组装
graph2 = StateGraph(ApprovalState)
graph2.add_node("plan", plan_task)
graph2.add_node("approve", human_approval)
graph2.add_node("execute", execute)

graph2.add_edge(START, "plan")
graph2.add_edge("plan", "approve")
graph2.add_edge("approve", "execute")
graph2.add_edge("execute", END)

app2 = graph2.compile(checkpointer=MemorySaver())

app2.get_graph().draw_mermaid_png(output_file_path="demo072_graph.png")

thread_id = f"approval-{uuid.uuid4().hex[:8]}"
config2 = {"configurable": {"thread_id": thread_id}}

# Step 1: Agent 开始规划 → 暂停
print("\n📋 Step 1: Agent 开始规划...")
app2.invoke(
    {"messages": [HumanMessage(content="帮我投放一个新的广告活动")]},
    config=config2,
)

# Step 2: 模拟前端给管理员发通知
state_tuple = app2.get_state(config2)
interrupt_info = state_tuple.tasks[0].interrupts[0].value if state_tuple.tasks else None
print(f"   🔔 (管理员收到通知): {interrupt_info}")

# Step 3: 等待管理员在终端手动输入 yes / no 进行审批
#   真实场景：管理员在审批页面点"批准/拒绝"按钮
#   这里简化：用终端 input() 代替前端按钮，用户输入什么就 resume 什么
print("📋 Step 2: 等待管理员在终端输入审批意见...")

if not state_tuple.tasks:
    print("   ⚠️ 图没有处于暂停状态，无需审批")
else:
    while True:
        user_decision = input("   👉 请输入 yes（批准）/ no（拒绝）: ").strip().lower()
        if user_decision in ("yes", "no"):
            break
        print("   ⚠️ 输入无效，只能输入 yes 或 no，请重新输入")

    # 用户在终端输入的值，原样作为 resume 参数传回图
    # 解冻后 interrupt() 那一行会返回这个值，继续往下执行
    print(f"   👤 已收到审批意见: {user_decision}")
    final = app2.invoke(Command(resume=user_decision), config=config2)
    print(f"   🎯 最终结果: {final['messages'][-1].content}")

print("\n✅ 全部完成！")
print("\n💡 Human-in-loop 核心记忆点:")
print("  - interrupt() 暂停图，返回值等下次 Command(resume=xxx)")
print("  - Command(resume=xxx) 让图继续，xxx 就是 interrupt() 的返回值")
print("  - 必须配合 checkpointer 才能保存暂停时的状态")
print("  - 生产用 SqliteSaver/PostgresSaver 存状态，支持跨进程审批")
print("  - 典型场景：审批、确认、多轮表单填写")
