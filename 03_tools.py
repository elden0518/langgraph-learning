"""
=====================================================================
03 —— Tools 与 Tool Calling（函数调用）
=====================================================================

📖 本 Demo 学什么？
  现代 LLM 最强的能力之一：让模型自己决定"什么时候调用哪个工具、传什么参数"。
  这就是 Function Calling / Tool Calling。

🎯 核心认知：
  LLM 不会真的执行工具！它只是返回一个"我要调 XXX 工具，参数是 YYY"的意图（tool_calls）。
  你必须自己执行工具、拿结果、把结果喂回 LLM，让它继续思考。
  
  整个流程（ReAct 模式）：
    用户提问 → LLM 思考 → 要不要调工具？
      ├─ 要 → 返回 tool_calls → 你执行工具 → 把结果加进对话 → 再问 LLM
      └─ 不要 → 直接返回最终答案

🎯 本文件 5 个核心知识点：
  ┌─────────────────────┬──────────────────────────────────────────┐
  │ 知识点                │ 说明                                       │
  ├─────────────────────┼──────────────────────────────────────────┤  
  │ 1. @tool 装饰器       │ 把普通 Python 函数变成 LLM 能用的工具      │
  │ 2. bind_tools()      │ 告诉 LLM 有哪些工具可以用                    │
  │ 3. 工具调用循环       │ 手动实现 ReAct 模式（后面 LangGraph 帮你自动化）│
  │ 4. StructuredTool    │ 更精细的工具定义，支持自定义参数 schema      │
  │ 5. 多工具组合         │ 一个问题可能触发多个工具                    │
  └─────────────────────┴──────────────────────────────────────────┘

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/03_tools.py

💡 工具设计的黄金法则：
  docstring 和类型注解 = LLM 看到的"工具说明书"
  好的 docstring → 模型会主动用你的工具
  烂的 docstring → 模型不知道什么时候用、怎么用
"""

import math
from datetime import datetime
from langchain_core.tools import tool, StructuredTool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from llm import get_llm


# =====================================================================
# 1️⃣  @tool 装饰器 —— 最方便的工具定义方式
# =====================================================================
print("=" * 60)
print("1️⃣  @tool 定义工具")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 @tool 做了什么？
#   把普通 Python 函数变成 LangChain 的 BaseTool 对象
#   自动把函数签名 + docstring + 参数类型注解 转换成 JSON Schema
#   LLM 通过这个 JSON Schema 知道：工具叫什么、做什么、参数是什么
# ---------------------------------------------------------------------

@tool
def get_current_time() -> str:
    """获取当前的日期和时间。当用户问'现在几点'、'今天几号'时使用此工具。
    
    返回格式: 'YYYY-MM-DD HH:MM:SS'
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def calculator(expression: str) -> float:
    """计算一个数学表达式。
    支持加减乘除、幂运算、三角函数等。
    输入应该是合法的 Python 数学表达式字符串，例如 '2 + 3 * 4' 或 'math.sqrt(16)'。
    """
    try:
        # 安全起见：限制 eval 能访问的函数（只有 math 模块）
        allowed_names = {"math": math}
        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return float(result)
    except Exception as e:
        return float(f"ERROR: {e}")

@tool
def search_weather(city: str) -> str:
    """查询指定城市的天气。返回温度和天气描述。
    
    参数: 
        city - 城市名，如 '北京'、'上海'
    
    返回:
        天气描述字符串，如 '北京：晴，25°C'
    """
    # 模拟天气数据库（实际生产应该调真实 API）
    fake_db = {
        "北京": "晴，25°C",
        "上海": "多云，28°C",
        "广州": "小雨，30°C",
        "深圳": "雷阵雨，31°C",
    }
    return fake_db.get(city, f"暂无 {city} 的天气数据")

# 查看 tool 的属性（这些就是传给 LLM 的 JSON Schema 内容）
print(f"工具名: {get_current_time.name}")
print(f"工具描述: {get_current_time.description}")
print(f"工具参数: {get_current_time.args}")
print()


# =====================================================================
# 2️⃣  bind_tools —— 让 LLM 知道有哪些工具可用
# =====================================================================
print("=" * 60)
print("2️⃣  bind_tools —— 让模型知道有哪些工具")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 bind_tools() 做了什么？
#   把工具列表"绑定"到 LLM 上，之后每次调用 LLM 时：
#   1. LLM 能看到所有绑定的工具的 JSON Schema
#   2. LLM 可以选择返回 tool_calls（意图调用工具）或者纯文本
#
#   返回的 response 会有两种情况：
#   - response.content 有值 → LLM 直接回答了（没调工具）
#   - response.tool_calls 有值 → LLM 想调工具
# ---------------------------------------------------------------------

llm = get_llm(temperature=0)  # tool calling 必须用 temperature=0（确定性）
tools = [get_current_time, calculator, search_weather]
llm_with_tools = llm.bind_tools(tools)

# 测试 1：一个"明确要调工具"的问题
response = llm_with_tools.invoke([HumanMessage(content="现在几点了？")])
print(response)
print(f"模型返回类型: tool_calls={bool(response.tool_calls)}")
print(f"tool_calls 内容: {response.tool_calls}")
print(f"content（通常为空字符串）: '{response.content}'")
print()

# 测试 2：一个"可能触发多个工具"的问题
response2 = llm_with_tools.invoke([HumanMessage(content="北京和上海今天的天气？")])
print(f"多个 tool_calls: {len(response2.tool_calls)} 个")
for tc in response2.tool_calls:
    print(f"  → {tc['name']}({tc['args']})")
print()


# =====================================================================
# 3️⃣  工具调用循环 —— 核心模式（手动 ReAct 实现）
# =====================================================================
print("=" * 60)
print("3️⃣  完整工具调用循环")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 为什么要写这个循环？
#   因为 LLM 只返回 tool_calls 意图，不会真的执行工具！
#   你必须：
#     1. 看到 tool_calls → 手动执行每个工具
#     2. 把执行结果包装成 ToolMessage
#     3. 把 ToolMessage 加进 messages 列表
#     4. 再调一次 LLM（看它还要不要调工具）
#   
#   LangGraph 的 ToolNode 帮你自动化了这个循环（见 06 号 demo）
#   但理解手动实现很重要，不然用 LangGraph 也是黑盒
# ---------------------------------------------------------------------

# 把工具列表转成 {名字: 工具函数} 的字典，方便按名字查找
tool_map = {t.name: t for t in tools}

def run_tool_loop(user_input: str, max_iterations: int = 5) -> str:
    """
    手动实现的 ReAct 工具调用循环
    
    参数:
        user_input: 用户的问题
        max_iterations: 最大迭代次数（防止无限循环）
    
    返回:
        LLM 最终给出的纯文本答案
    """
    messages = [HumanMessage(content=user_input)]

    for i in range(max_iterations):
        # 第 1 步：调 LLM，看它想干什么
        response = llm_with_tools.invoke(messages)

        # 第 2 步：如果没有 tool_calls，说明 LLM 已经给出最终答案了
        if not response.tool_calls:
            return response.content

        # 第 3 步：把 LLM 的 tool_call 意图也加进历史（重要！）
        messages.append(response)

        # 第 4 步：执行每个工具调用
        for tool_call in response.tool_calls:
            tool_func = tool_map[tool_call["name"]]   # 找到工具函数
            args = tool_call["args"]                    # 提取参数
            print(f"  🔧 调用: {tool_call['name']}({args})")
            
            # 真正执行！invoke() 会自动处理参数
            result = tool_func.invoke(args)
            print(f"     → {result}")
            
            # 第 5 步：把结果包装成 ToolMessage 加进历史
            # tool_call_id 必须匹配，LLM 才能知道这是对哪个工具调用的回复
            messages.append(ToolMessage(
                content=str(result), 
                tool_call_id=tool_call["id"]
            ))

    # 超过最大迭代次数（防御性）
    return "(达到最大迭代次数)"

# 测试：一个明确需要调计算器的问题
answer = run_tool_loop("帮我算一下 (15 + 27) * 3 的结果")
print(f"\n最终答案: {answer}")
print()


# =====================================================================
# 4️⃣  StructuredTool —— 更精细的工具定义
# =====================================================================
print("=" * 60)
print("4️⃣  StructuredTool（更专业的工具定义）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 什么时候用 StructuredTool 而不是 @tool？
#   @tool 够用但不够灵活：参数类型、描述都靠 Python 函数签名推断
#   StructuredTool 允许你：
#     - 自定义 args_schema（Pydantic 类，精细控制每个参数）
#     - 覆盖 name / description（和函数名解耦）
#     - 支持更复杂的嵌套参数结构
# ---------------------------------------------------------------------

from pydantic import BaseModel, Field

# 定义工具的参数 schema（比 Python 函数签名更精细）
class TranslateInput(BaseModel):
    text: str = Field(description="要翻译的文本（短词句，不要长段落）")
    target_lang: str = Field(description="目标语言代码，如 'en', 'zh', 'ja'")

def fake_translate(text: str, target_lang: str) -> str:
    """模拟翻译函数（实际生产应该调翻译 API）"""
    fake_dict = {
        "hello": "你好", "你好": "hello",
        "world": "世界", "世界": "world",
    }
    if target_lang == "en":
        return fake_dict.get(text, f"(模拟翻译: '{text}' → English)")
    elif target_lang == "zh":
        return fake_dict.get(text, f"(模拟翻译: '{text}' → 中文)")
    return f"(不支持的语言 {target_lang})"

# 用 StructuredTool.from_function 手动构造一个工具
translate_tool = StructuredTool.from_function(
    func=fake_translate,                              # 实际执行的函数
    name="translate",                                  # 工具名（LLM 看到的）
    description="翻译文本到指定语言。支持中英文互译。",    # 工具描述（LLM 看到的）
    args_schema=TranslateInput,                        # 参数 schema（精细控制）
)

# 测试
llm_with_translate = llm.bind_tools([translate_tool])
resp = llm_with_translate.invoke([HumanMessage(content="把 'hello' 翻译成中文")])
print(f"tool_calls: {resp.tool_calls}")
print()


# =====================================================================
# 5️⃣  实战：多工具组合（一个问题触发多个工具）
# =====================================================================
print("=" * 60)
print("5️⃣  实战：综合问题（可能需要多个工具）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 LLM 可以一次返回多个 tool_calls！
# 比如用户问"北京天气 + 算个数学题"，LLM 可能同时返回：
#   [
#     {"name": "search_weather", "args": {"city": "北京"}},
#     {"name": "calculator", "args": {"expression": "..."}},
#   ]
# 你的循环要能处理多个 tool_calls
# ---------------------------------------------------------------------

question = "如果我现在去北京，那边天气怎么样？顺便帮我算一下 123 * 456 等于多少"
answer = run_tool_loop(question)
print(f"\n最终答案: {answer}")

print("\n✅ 全部完成！")
print("\n💡 关键记忆点:")
print("  - 工具 = Python 函数 + docstring + 类型注解")
print("  - bind_tools() 让 LLM 看到工具列表")
print("  - tool_calls 是 LLM 返回的调用意图，不是自动执行！")
print("  - 你必须手动执行工具 → ToolMessage 喂回去 → 再调 LLM")
print("  - LangGraph 里用 ToolNode 帮你自动化这个循环（06 号 demo）")
