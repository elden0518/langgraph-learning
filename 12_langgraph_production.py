"""
=====================================================================
12 —— LangGraph 生产级高阶实践（之前 05-10 没覆盖的关键特性）
=====================================================================

📖 本 Demo 学什么？
  05-10 号 demo 讲了 LangGraph 基础和进阶。本文件补生产级高阶：

  ┌─────────────────────────┬──────────────────────────────────────────────┐
  │ 知识点                    │ 什么时候用（为什么重要）                        │
  ├─────────────────────────┼──────────────────────────────────────────────┤
  │ 1. Command(goto=...)    │ 节点内部动态决定下一步（比 ConditionalEdge 更灵活）│
  │ 2. Send API 原生并行     │ 动态 fan-out/fan-in，一次处理 N 个独立任务      │
  │ 3. async/await 异步      │ 生产部署几乎必用（FastAPI + async Agent）      │
  │ 4. Streaming 事件回调     │ 边生成边推送 UI，用户体验直接拉满               │
  │ 5. Error Handling 错误节点│ 某节点炸了跳到 fallback，不让整张图崩掉          │
  │ 6. 多步 interrupt 复杂 HITL│ 像表单一样：姓名 → 手机 → 地址，一步步填          │
  └─────────────────────────┴──────────────────────────────────────────────┘

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/12_langgraph_production.py

💡 这些特性把 LangGraph 从"会写节点"升级到"能写生产级 Agent"
"""

import os
import asyncio
from typing import TypedDict, Annotated, Any, List, Literal
from operator import add

from llm import get_llm
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage, BaseMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, Send, interrupt


llm = get_llm(temperature=0)


# =====================================================================
# 1️⃣  Command(goto=...) —— 节点内部动态决定下一步
# =====================================================================
print("=" * 60)
print("1️⃣  Command(goto=...) 动态跳转")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 ConditionalEdge vs Command(goto=...) 区别：
#
#   ConditionalEdge：在"边上"路由 —— 图构建时就定好了所有可能的跳转目标
#     用法: add_conditional_edges("node", route_fn, {"A": node_a, "B": node_b})
#     限制: route_fn 返回值必须在 map 里预先定义
#
#   Command(goto=...)：在"节点内部"路由 —— 运行时随时决定跳哪
#     用法: return Command(goto="any_node", update={...})
#     优势: 目标节点名可以是动态拼接的，不受预定义限制
#
# 💡 什么时候用 Command(goto=...)？
#   - 节点要"自我循环"重试（比如工具调用失败 → 再调一次）
#   - 分支逻辑特别复杂，ConditionalEdge 的 map 不够灵活
#   - 节点要同时跳到多个目标（goto 接受 list）
# ---------------------------------------------------------------------

class RouterState(TypedDict):
    messages: Annotated[List[BaseMessage], add]
    step: str          # 当前在哪个步骤
    retry_count: int   # 重试次数

def step_a(state: RouterState) -> Command:
    print(f"  🅰️  step_a 执行中 (retry={state.get('retry_count', 0)})")
    # 模拟：retry < 2 时跳回自己重试，达到 2 就跳 step_b
    retry = state.get("retry_count", 0) + 1
    if retry < 2:
        print(f"     → 条件不满足，跳回自己重试 (retry={retry})")
        return Command(goto="step_a", update={"retry_count": retry})
    else:
        print(f"     → 重试次数够了，跳 step_b")
        return Command(goto="step_b", update={"retry_count": retry})

def step_b(state: RouterState):
    print(f"  🅱️  step_b 执行中")
    return {"step": "done"}

router_builder = StateGraph(RouterState)
router_builder.add_node("step_a", step_a)
router_builder.add_node("step_b", step_b)
router_builder.add_edge(START, "step_a")
router_builder.add_edge("step_b", END)

router_graph = router_builder.compile()

result = router_graph.invoke({"messages": [], "step": "", "retry_count": 0})
print(f"  ✅ 最终状态: {result}")
print()


# =====================================================================
# 2️⃣  Send API —— 动态 fan-out / fan-in 原生并行
# =====================================================================
print("=" * 60)
print("2️⃣  Send API 原生并行（比 RunnableParallel 更强大）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 RunnableParallel vs Send 的区别：
#
#   RunnableParallel：静态并行 —— 输入是固定的，构建时就知道要并行几个任务
#     例：同时做 3 件事（总结 + 翻译 + 关键词）
#     限制：并行数量在管道构建时就定死了
#
#   Send：动态并行 —— 运行时根据输入"展开"出 N 个并行任务
#     例：用户给了 10 个 URLs → 同时爬 10 个页面 → 合并结果
#     优势：并行数量由输入决定，图构建时不需要知道
#
# 💡 官方范式：
#   def fan_out_node(state) -> list[Send]:   # 返回 Send 列表，每个 Send = 一个并行任务
#       return [Send("worker_node", {"url": u}) for u in state["urls"]]
#
#   def worker_node(state):                  # 处理单个任务，state 就是 Send 传过来的 dict
#       ...
#
#   # 边的写法：
#   graph.add_conditional_edges("fan_out_node", lambda s: s["next"])
#   # 或者直接让 Send 决定跳去哪个 worker
#
# 💡 什么时候用？
#   - 用户给了一批数据要逐个处理（批量翻译、批量爬取、批量总结）
#   - 搜索/推荐系统：同时去多个数据源查
#   - 多文档分析：每个文档独立分析后合并
# ---------------------------------------------------------------------

class BatchState(TypedDict):
    urls: List[str]                    # 输入：一批 URLs
    results: Annotated[List[str], add] # 输出：每个 URL 的处理结果（Annotated add = 自动合并）

def dispatch_urls(state: BatchState) -> Command:
    """
    Fan-out：为每个 URL 创建一个并行的 worker 任务
    
    ⚠️ LangGraph 1.x 关键写法：
      Send 必须和 Command(goto=sends) 配合使用，不能直接返回 list[Send]
      return Command(goto=[Send("worker", {..}), Send("worker", {..}), ...])
    """
    sends = []
    for i, url in enumerate(state["urls"]):
        sends.append(Send("fetch_and_summarize", {"url": url, "index": i}))
    print(f"  📤 dispatch_urls: 展开 {len(sends)} 个并行任务")
    return Command(goto=sends)

def fetch_and_summarize(state: dict) -> dict:
    """Worker：处理单个 URL（在我们的模拟里就是打印 + 返回假结果）"""
    url = state["url"]
    idx = state["index"]
    # 真实场景：requests.get(url) → LLM 总结页面内容
    # 这里模拟处理耗时
    mock_summary = f"[{idx}] {url.split('/')[-1]} 的摘要: 这是一个关于XX的页面..."
    print(f"  🔧 worker[{idx}]: 处理完 {url}")
    return {"results": [mock_summary]}

def aggregate(state: BatchState) -> dict:
    """Fan-in：合并所有 worker 的结果"""
    print(f"  📥 aggregate: 合并 {len(state['results'])} 个 worker 结果")
    combined = "\n".join(state["results"])
    return {"results": [f"=== 汇总 ===\n{combined}"]}

batch_builder = StateGraph(BatchState)
batch_builder.add_node("dispatch_urls", dispatch_urls)
batch_builder.add_node("fetch_and_summarize", fetch_and_summarize)
batch_builder.add_node("aggregate", aggregate)

batch_builder.add_edge(START, "dispatch_urls")
batch_builder.add_edge("fetch_and_summarize", "aggregate")
batch_builder.add_edge("aggregate", END)

batch_graph = batch_builder.compile()

urls = [
    "https://example.com/blog/ai-trends",
    "https://example.com/blog/langchain",
    "https://example.com/blog/langgraph",
    "https://example.com/blog/rag-guide",
]
result = batch_graph.invoke({"urls": urls, "results": []})
print(f"  ✅ 最终合并结果:")
for r in result["results"]:
    print(f"     {r}")
print()


# =====================================================================
# 3️⃣  async/await —— 生产级异步 Agent
# =====================================================================
print("=" * 60)
print("3️⃣  async/await 异步 Agent")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 为什么生产要用 async？
#
#   你的 Agent 要处理 100 个用户请求：
#     - 同步：一个接一个排，每个等 5 秒 → 总耗时 500 秒
#     - 异步：同时处理 100 个，每个等 5 秒 → 总耗时 ~5 秒
#
# LangGraph 的所有 invoke 方法都有 async 版本：
#   graph.invoke(...)      →  graph.ainvoke(...)
#   graph.stream(...)      →  graph.astream(...)
#   llm.invoke(...)        →  llm.ainvoke(...)
#
# FastAPI 写 Agent 接口几乎必须用 async：
#   @app.post("/chat")
#   async def chat(req: ChatRequest):
#       result = await graph.ainvoke({"messages": [HumanMessage(content=req.text)]}, config)
#       return {"reply": result["messages"][-1].content}
#
# 💡 Python 异步要点（快速复习）：
#   - async def 定义协程
#   - await 等待协程完成（挂起不阻塞线程）
#   - asyncio.run() 启动事件循环（脚本里用）
#   - asyncio.gather() 同时等多个协程
# ---------------------------------------------------------------------

async def run_async_demo():
    """异步执行同一个 Agent 3 次（模拟 3 个用户同时请求）"""
    print(f"  📌 同时启动 3 个异步 Agent 请求...")

    chat_builder = StateGraph(TypedDict('S', {
        'messages': Annotated[List[BaseMessage], add]
    }, total=False))
    chat_builder.add_node("chat", lambda s: {
        "messages": [llm.invoke([SystemMessage(content="用一句话回答"), HumanMessage(content=s["question"])])]
    })
    # 简化：直接一个节点
    chat_builder = StateGraph(TypedDict('S', {'messages': Annotated[List[BaseMessage], add], 'question': str}))
    chat_builder.add_node("chat", lambda s: {
        "messages": [llm.invoke([SystemMessage(content="用 10 个字回答"), HumanMessage(content=s["question"])])]
    })
    chat_builder.add_edge(START, "chat")
    chat_builder.add_edge("chat", END)
    chat_graph = chat_builder.compile()

    # 三个协程并发执行
    coros = [
        chat_graph.ainvoke({"messages": [], "question": "天空为什么是蓝色的？"}),
        chat_graph.ainvoke({"messages": [], "question": "水的沸点是多少？"}),
        chat_graph.ainvoke({"messages": [], "question": "Python 谁发明的？"}),
    ]

    # asyncio.gather = RunnableParallel 的 async 版
    results = await asyncio.gather(*coros)

    print(f"  ✅ 三个请求全部完成:")
    for i, r in enumerate(results):
        last_msg = r["messages"][-1].content if r["messages"] else "(无输出)"
        print(f"     [{i+1}] {last_msg}")

asyncio.run(run_async_demo())
print()


# =====================================================================
# 4️⃣  Streaming 事件回调 —— 边生成边推送
# =====================================================================
print("=" * 60)
print("4️⃣  Streaming 事件回调")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 两种流式方式：
#
#   方式 A：stream_mode（010 demo 用过）
#     for chunk in graph.stream(input, stream_mode="messages"):
#         print(chunk)
#     粒度粗：只能拿到完整 message 的增量
#
#   方式 B：Callback 事件回调（本 demo）
#     粒度细：能拿到 on_chat_model_stream 每个 token
#     还能监听 on_tool_start / on_tool_end / on_chain_start 等
#
# 💡 什么时候用 Callback？
#   - 要在 UI 里做"逐字打字机"效果
#   - 要精确记录"哪个节点调了哪个工具花了多久"
#   - 要做 Agent 的实时可观测性仪表盘
# ---------------------------------------------------------------------

import time
from langchain_core.callbacks.base import BaseCallbackHandler

class AgentStreamLogger(BaseCallbackHandler):
    """Agent 运行时事件日志回调"""
    def __init__(self):
        self.start_times = {}
        self.token_count = 0

    def on_chain_start(self, serialized, inputs, **kwargs):
        name = serialized.get("name", "unnamed") if serialized else "unnamed"
        print(f"  ⚡ [Chain] 开始: {name}")
        self.start_times[name] = time.time()

    def on_chain_end(self, outputs, **kwargs):
        name = kwargs.get("name", "unnamed")
        elapsed = time.time() - self.start_times.pop(name, time.time())
        print(f"  ✅ [Chain] 结束: {name} ({elapsed:.2f}s)")

    def on_llm_start(self, serialized, prompts, **kwargs):
        print(f"  🤖 [LLM] 开始调用")

    def on_llm_end(self, response, **kwargs):
        content = response.generations[0][0].text[:50] if response.generations else ""
        print(f"  🤖 [LLM] 输出: ...{content}...")

    def on_tool_start(self, serialized, input_str, **kwargs):
        name = serialized.get("name", "unknown")
        print(f"  🔧 [Tool] 开始: {name}({input_str[:30]}...)")

    def on_tool_end(self, output, **kwargs):
        output_str = str(output)[:50]
        print(f"  🔧 [Tool] 输出: ...{output_str}...")

    def on_chat_model_stream(self, chunk, **kwargs):
        """每个 token 进来时触发 —— 做打字机效果的关键"""
        content = chunk.content or ""
        self.token_count += 1
        # 这里可以逐字推送到前端 WebSocket
        print(f"     📝 token#{self.token_count}: {content[:20]}", end="\r")

# 构建简单的带工具的 Agent 测试回调
from langchain_core.tools import tool

@tool
def search_database(query: str) -> str:
    """在公司数据库里搜索信息"""
    return f"数据库搜索结果: 关于'{query}'找到了 5 条记录..."

test_cb = AgentStreamLogger()

# 把 callback 挂到 graph 上（通过 config）
config = {"callbacks": [test_cb]}

from langgraph.prebuilt import create_react_agent
agent = create_react_agent(llm, [search_database])

print(f"  📌 启动带回调的 Agent:")
result = agent.invoke(
    {"messages": [HumanMessage(content="帮我查一下大模型相关的数据")]},
    config=config,
)
print(f"\n  ✅ Agent 完成，共消耗 ~{test_cb.token_count} 个 token")
print()


# =====================================================================
# 5️⃣  Error Handling —— 节点炸了怎么办？
# =====================================================================
print("=" * 60)
print("5️⃣  Error Handling 错误处理节点")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 默认行为：某个节点抛异常 → 整张图崩溃
#   生产 Agent 不能这样（用户问个问题，后端 500 了体验太差）
#
# 💡 LangGraph 里的错误处理策略：
#
#   策略 1：节点内部 try/except
#     def node(state):
#         try:
#             ... # 主逻辑
#         except Exception as e:
#             return Command(goto="error_handler", update={"error": str(e)})
#
#   策略 2：on_error="raise" / on_error="ignore"
#     # LangGraph 1.0 支持 add_node 的 on_error 参数
#     graph.add_node("dangerous_node", dangerous_fn, on_error="continue")
#     # 出错时把 state 里加个 error 字段，继续往下走
#
#   策略 3：单独的错误节点 + Command(goto)
#     最灵活，下面演示
# ---------------------------------------------------------------------

class SafeState(TypedDict):
    messages: Annotated[List[BaseMessage], add]
    step: str
    error: str

def normal_step(state: SafeState):
    print(f"  ✅ normal_step 正常执行")
    return {"step": "normal_done"}

def dangerous_step(state: SafeState) -> Command:
    """可能会炸的节点"""
    try:
        # 模拟一个异常
        raise ValueError("API 调用超时：504 Gateway Timeout")
    except Exception as e:
        print(f"  💥 dangerous_step 炸了！错误: {e}")
        # 把错误信息塞进 state，跳到错误处理节点
        return Command(goto="error_handler", update={"error": str(e)})

def error_handler(state: SafeState):
    """友好的错误处理"""
    err = state.get("error", "未知错误")
    print(f"  🛡️  error_handler: 捕获错误，给用户友好提示")
    return {
        "messages": [AIMessage(content=f"抱歉，处理时遇到问题：{err}。请稍后重试。")],
        "step": "error_handled",
    }

safe_builder = StateGraph(SafeState)
safe_builder.add_node("normal_step", normal_step)
safe_builder.add_node("dangerous_step", dangerous_step)
safe_builder.add_node("error_handler", error_handler)

safe_builder.add_edge(START, "dangerous_step")  # 从危险节点开始
safe_builder.add_edge("normal_step", END)
safe_builder.add_edge("error_handler", END)

safe_graph = safe_builder.compile()

result = safe_graph.invoke({"messages": [], "step": "", "error": ""})
print(f"  ✅ 整张图没有崩！最终状态: step={result['step']}, error={result.get('error', '无')}")
print()


# =====================================================================
# 6️⃣  多步 interrupt —— 像填表单一样完成任务
# =====================================================================
print("=" * 60)
print("6️⃣  多步 interrupt 复杂 Human-in-the-loop")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 之前 demo 7 讲了单次 interrupt。真实场景经常需要多步：
#   - 贷款申请：姓名 → 身份证 → 手机号 → 收入 → 审批
#   - 预订机票：出发地 → 目的地 → 日期 → 乘客 → 确认支付
#   - 客户调研：公司 → 规模 → 行业 → 痛点 → 预算
#
# 💡 核心模式：
#   每个"需要人填"的节点 → interrupt() 暂停 → Command(resume=用户输入) 恢复
#   用 checkpointer 持久化 → 暂停和恢复之间可以是完全不同的两次 HTTP 请求
# ---------------------------------------------------------------------

class FormState(TypedDict):
    messages: Annotated[List[BaseMessage], add]
    name: str          # 姓名
    phone: str         # 手机号
    verified: bool     # 是否验证通过

def ask_name(state: FormState):
    print(f"  📝 ask_name: 请用户输入姓名")
    # interrupt 暂停，等人给信息
    human_response = interrupt("请输入您的姓名：")
    print(f"     用户回答: '{human_response}'")
    return {"name": human_response, "messages": [HumanMessage(content=human_response)]}

def ask_phone(state: FormState):
    print(f"  📱 ask_phone: 请 {state['name']} 输入手机号")
    human_response = interrupt("请输入您的手机号：")
    print(f"     用户回答: '{human_response}'")
    return {"phone": human_response, "messages": [HumanMessage(content=human_response)]}

def verify(state: FormState):
    print(f"  ✅ verify: 验证 {state['name']} 的手机号 {state['phone']}")
    # 简单验证：手机号必须是 11 位数字
    phone_ok = state["phone"].isdigit() and len(state["phone"]) == 11
    if phone_ok:
        print(f"     手机号格式正确 ✅")
        return {"verified": True, "messages": [AIMessage(content=f"验证通过！{state['name']}，欢迎加入！")]}
    else:
        print(f"     手机号格式错误 ❌")
        return {"verified": False, "messages": [AIMessage(content="手机号格式不对，请重新输入。")]}

def route_verify(state: FormState) -> str:
    if state.get("verified"):
        print(f"  🎉 验证成功 → END")
        return END
    else:
        print(f"  🔄 验证失败 → 重新 ask_phone")
        return "ask_phone"

form_builder = StateGraph(FormState)
form_builder.add_node("ask_name", ask_name)
form_builder.add_node("ask_phone", ask_phone)
form_builder.add_node("verify", verify)

form_builder.add_edge(START, "ask_name")
form_builder.add_edge("ask_name", "ask_phone")
form_builder.add_edge("ask_phone", "verify")
form_builder.add_conditional_edges("verify", route_verify)

checkpointer = MemorySaver()
form_graph = form_builder.compile(checkpointer=checkpointer)

# 模拟用户逐步填写（在真实系统里这是多次 HTTP 请求）
thread_id = "demo-thread-001"
config = {"configurable": {"thread_id": thread_id}}

# 第一次调用：触发 ask_name，暂停在 interrupt
print(f"\n  📌 === 第一次 invoke（触发 interrupt 暂停） ===")
try:
    result = form_graph.invoke({"messages": []}, config)
except Exception as e:
    print(f"     预期的暂停（interrupt 不抛异常，会正常返回 None 然后...）")
    # 实际上 interrupt 不会抛异常，会让 graph 暂停并返回 None 状态

# 用 Command(resume=...) 恢复 —— 第一次填姓名
print(f"\n  📌 === 第二次 invoke：resume=张三（填姓名） ===")
result = form_graph.invoke(Command(resume="张三"), config)

# 第二次 resume —— 填手机号
print(f"\n  📌 === 第三次 invoke：resume=13800138000（填手机号） ===")
result = form_graph.invoke(Command(resume="13800138000"), config)
print(f"     最终状态: name={result.get('name')}, phone={result.get('phone')}, verified={result.get('verified')}")

# 再演示验证失败重填
print(f"\n  📌 === 验证失败场景 ===")
thread_id2 = "demo-thread-002"
config2 = {"configurable": {"thread_id": thread_id2}}

result = form_graph.invoke({"messages": []}, config2)
result = form_graph.invoke(Command(resume="李四"), config2)
result = form_graph.invoke(Command(resume="123"), config2)   # 格式错 → 回到 ask_phone
result = form_graph.invoke(Command(resume="13900139000"), config2)  # 正确
print(f"     最终状态: name={result.get('name')}, verified={result.get('verified')}")
print()


print("\n✅ LangGraph 生产级高阶补充完毕！")
print("\n💡 关键记忆点:")
print("  - Command(goto=...) 比 ConditionalEdge 更灵活，节点内部动态决定跳转")
print("  - Send 是动态并行（运行时决定并行数量），RunnableParallel 是静态并行")
print("  - 生产部署必须用 async：ainvoke / astream + asyncio.gather")
print("  - Callback 回调粒度最细：能监听每个 token、每个工具调用的开始/结束")
print("  - 错误处理用 try/except + Command(goto='error_handler') 不让整张图崩")
print("  - 多步 interrupt + checkpointer 持久化 = 跨请求的长流程表单 Agent")
print()
print("🏗️  生产架构总览（把这些组件拼起来）:")
print("  FastAPI (async)")
print("    └─ LangGraph Agent (async invoke)")
print("        ├─ Checkpointer (SqliteSaver / PostgresSaver 持久化状态)")
print("        ├─ CallbackHandler (Streaming + 监控 + Token 统计)")
print("        ├─ Send 并行 (批量处理)")
print("        ├─ Command(goto) 动态路由")
print("        └─ Tools + RAG (业务逻辑)")
