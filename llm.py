"""
=====================================================================
llm.py —— 公共 LLM 配置模块（所有 Demo 共用）
=====================================================================

📖 本模块的作用：
  统一管理大模型连接参数，避免每个 demo 都重复写一遍 API 配置。
  所有 demo 都从这里导入 get_llm()，确保调用的是同一个模型。

🔧 核心函数：
  get_llm(temperature=0.7, **kwargs)  → 获取配置好的 ChatOpenAI 实例
  get_fast_llm(temperature=0.7, **kwargs) → 获取更快的 flash 模型（如果支持）

📍 为什么用 ChatOpenAI？
  虽然你给的是 mify 端点和 xiaomi/mimo 模型名，但它的 API 是
  OpenAI 兼容格式（/v1/chat/completions），所以用 langchain_openai.ChatOpenAI
  就能直接调用，不需要专门的 xiaomi SDK。

🔑 调用链路：
  LangChain 应用  →  ChatOpenAI(base_url=...)  →  mify 网关  →  xiaomi/mimo 模型

📌 温度参数 temperature 说明：
  temperature=0    → 确定性输出，回答稳定（适合工具调用、结构化输出）
  temperature=0.7  → 有创意，回答多样化（适合闲聊、写文章）
  temperature=1.0  → 非常随机（适合 brainstorming）

🎯 使用示例（在其他文件里）：
  from llm import get_llm
  llm = get_llm(temperature=0.3)
  response = llm.invoke("你好")
  print(response.content)  # AIMessage.content 才是真正的文本

跑法: 本文件是被导入的公共模块，不需要单独运行
"""

# ChatOpenAI 是 LangChain 内置的统一聊天模型接口
# 无论底层是 GPT、Claude、还是国产模型，只要是 OpenAI 兼容格式都能用它
from langchain_openai import ChatOpenAI

# ---------------------------------------------------------------------
# 🔐 模型连接三要素 —— 所有 demo 共用这组配置
# ---------------------------------------------------------------------

# base_url：API 端点的根路径
# 注意：你的 mify 网关走的是 OpenAI 兼容接口，所以要加 /v1 后缀
# 完整请求地址会拼成  http://model.mify.ai.srv/v1/chat/completions
BASE_URL = "http://model.mify.ai.srv/v1"

# api_key：鉴权密钥，从 mify 平台获取
API_KEY = "sk-VKonhwgeTOvvyKCQM5y3xEzUVFVklvANhzXaq9nYZPweo4OD"

# model：模型名称
# xiaomi/mimo-v2.6-pro 是供应商前缀 + 模型名的格式
# 不同供应商的模型名格式不同，比如 gpt-4o、claude-3.5-sonnet 等
MODEL_NAME = "xiaomi/mimo-v2.6-pro"


def get_llm(temperature: float = 0.7, **kwargs) -> ChatOpenAI:
    """
    🎯 获取标准配置的聊天模型实例

    参数:
        temperature (float): 控制输出随机性，0=稳定，1=创意
        **kwargs: 透传给 ChatOpenAI 的其他参数，比如:
            - max_tokens=1000      限制最大输出长度
            - timeout=30           请求超时（秒）
            - streaming=True       是否默认开启流式

    返回:
        ChatOpenAI 实例 —— 可以直接 .invoke() / .stream() / .bind_tools()

    💡 最佳实践:
        - 工具调用/结构化输出场景 → temperature=0（确定性）
        - 创意写作/闲聊场景 → temperature=0.7
        - 不要每次都 new ChatOpenAI，用这个工厂函数统一创建
    """
    return ChatOpenAI(
        model=MODEL_NAME,          # 模型名
        base_url=BASE_URL,         # API 地址
        api_key=API_KEY,           # 密钥
        temperature=temperature,   # 随机性
        **kwargs,                  # 其他透传参数
    )


def get_fast_llm(temperature: float = 0.7, **kwargs) -> ChatOpenAI:
    """
    ⚡ 快速模型（如果供应商支持 flash 版本）

    flash 模型特点：
      - 推理速度快 2-5 倍
      - 价格便宜
      - 质量略低于 pro 版本
    适合场景：简单问答、分类、提取等对速度敏感的任务
    """
    return ChatOpenAI(
        model="xiaomi/mimo-v2.6-flash",  # 注意 flash 版本的模型名
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=temperature,
        **kwargs,
    )
