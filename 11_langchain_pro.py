"""
=====================================================================
11 —— LangChain 生产级进阶（之前没覆盖的高阶知识点）
=====================================================================

📖 本 Demo 学什么？
  01-04 号 demo 讲了 LangChain 基础。本文件补生产级进阶技巧：

  ┌─────────────────────────┬──────────────────────────────────────────────┐
  │ 知识点                    │ 什么时候用（为什么重要）                        │
  ├─────────────────────────┼──────────────────────────────────────────────┤
  │ 1. Few-shot Prompt       │ 模型不按你想要的格式/风格回答 → 给几个范例引导    │
  │ 2. JsonOutputParser      │ 要 LLM 返回严格 JSON → 比 PydanticOutputParser 更原始│
  │    + 自研 Retry 重试      │ LLM 偶尔输出格式不对 → 自动重试修复（生产必备）    │
  │ 3. Query Transformation  │ 用户口语化查询检索不到 → 先改写再检索（RAG 升级） │
  │ 4. Rerank 重排序          │ 检索结果不够精准 → 二次排序挑最相关的             │
  │ 5. RunnableParallel      │ 同时做 N 件事合并结果 → LCEL 原生并行             │
  │ 6. Token/Callback 统计    │ 监控 LLM 调用成本 → 生产可观测性第一步           │
  └─────────────────────────┴──────────────────────────────────────────────┘

🚀 运行方式：
  cd d:\\workspace\\agent_dev
  python langgraph/11_langchain_pro.py

💡 这些都是生产中反复踩坑后提炼出来的技巧，不是 demo 级别的"玩具 API"
"""

import json
from typing import Any, List, Optional

from llm import get_llm
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotChatMessagePromptTemplate,
)
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from pydantic import BaseModel, Field


llm = get_llm(temperature=0)


# =====================================================================
# 1️⃣  Few-shot Prompt —— 给模型几个"范例"引导它的行为
# =====================================================================
print("=" * 60)
print("1️⃣  Few-shot 少样本提示")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 Few-shot 解决什么问题？
#   光靠 system prompt 说"请按格式回答"模型经常不听
#   给 2-5 个范例告诉它"我想要的就是这种"效果好 10 倍
#
# 实战高频场景：
#   - 意图分类：给 3 个例子告诉模型怎么分
#   - 格式提取：给例子展示你要的 JSON 长什么样
#   - 风格模仿：给几个例句让模型用同样的语气说话
# ---------------------------------------------------------------------

# 场景：把用户输入分类成【天气/计算/闲聊/投诉/咨询】五类
# 不给范例 = 模型瞎猜，给了范例 = 几乎 100% 准

# Step 1: 准备范例（一组组 HumanMessage + AIMessage）
examples = [
    {"input": "帮我查一下北京今天天气", "output": "weather"},
    {"input": "计算 15 的 8 次方", "output": "calculate"},
    {"input": "你们产品太贵了！比别家贵三倍！", "output": "complaint"},
]

# Step 2: 用 FewShotChatMessagePromptTemplate 把范例包装成一个 Prompt
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

# Step 3: 拼完整 Prompt（system + few-shot 范例 + 当前用户输入）
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是意图分类器。只输出分类词。类别: weather, calculate, chat, complaint, consult"),
    few_shot_prompt,
    ("human", "{input}"),
])

# Step 4: 链起来
intent_chain = final_prompt | llm | StrOutputParser()

test_inputs = [
    "我要退款，这什么垃圾产品！",          # complaint
    "你好呀，今天吃了吗？",                  # chat
    "请问你们营业时间到几点？",               # consult
]

for q in test_inputs:
    result = intent_chain.invoke({"input": q})
    print(f"  Q: '{q}' → 分类: {result}")
print()


# =====================================================================
# 2️⃣  JsonOutputParser + 自研 Retry 重试
# =====================================================================
print("=" * 60)
print("2️⃣  JsonOutputParser + 自动重试修复")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 两个 OutputParser 的区别：
#   PydanticOutputParser → 解析成 Pydantic 对象（01 demo 用过）
#   JsonOutputParser     → 只要求是合法 JSON，不管结构（更宽松）
#
# 💡 为什么要重试？
#   LLM 偶尔会"不听话"：
#     - JSON 末尾多了注释
#     - 单引号代替双引号
#     - 字段名没有引号
#   直接抛异常 → 用户体验差
#   Retry = 格式不对时让 LLM 自己修正（生产必备）
# ---------------------------------------------------------------------

class ProductInfo(BaseModel):
    name: str = Field(description="产品名")
    price: float = Field(description="价格（元）")
    tags: List[str] = Field(description="标签列表，至少 2 个")

parser = JsonOutputParser(pydantic_object=ProductInfo)

# ---- 先试一次普通解析（可能失败） ----
format_instructions = parser.get_format_instructions()  # 告诉 LLM 输出格式

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是产品分析专家。\n{format_instructions}"),
    ("human", "分析一下: {product}"),
])

simple_chain = rag_prompt.partial(format_instructions=format_instructions) | llm

# 正常情况应该输出合法 JSON
try:
    result = simple_chain.invoke({"product": "iPhone 16 Pro"})
    parsed = parser.parse(result.content)
    print(f"  ✅ 第一次就解析成功: {parsed}")
except json.JSONDecodeError as e:
    print(f"  ❌ LLM 输出格式不对! 错误: {e}")
    print(f"     原始输出: {result.content}")

# ---- 自研 RetryOutputParser ----
# langchain 新版本移除了 RetryOutputParser，自己写一个更透明
class RetryJsonParser:
    """
    自动重试的 JSON 解析器：
      - 第一次尝试直接解析
      - 失败 → 把"错误信息 + 原始输出"喂回 LLM 让它修正格式
      - 最多重试 max_retries 次
    """
    def __init__(self, pydantic_object: type, llm, max_retries: int = 3):
        self.parser = JsonOutputParser(pydantic_object=pydantic_object)
        self.llm = llm
        self.max_retries = max_retries
        self.format_instructions = self.parser.get_format_instructions()

    def parse(self, text: str) -> Any:
        last_error = "未知错误"
        current_text = text

        # 第一次直接尝试
        try:
            return self.parser.parse(current_text)
        except Exception as e:
            last_error = str(e)
            print(f"     [Retry 0] 首次解析失败: {last_error}")

        # 重试：让 LLM 修正格式
        for attempt in range(1, self.max_retries + 1):
            print(f"     [Retry {attempt}] 让 LLM 修正格式...")
            fix_prompt = (
                f"以下输出不是合法 JSON：\n```\n{current_text}\n```\n\n"
                f"错误信息: {last_error}\n\n"
                f"请修正为合法 JSON，严格遵守以下格式要求：\n"
                f"{self.format_instructions}\n\n"
                f"只输出 JSON，不要其他内容。"
            )
            fix_result = self.llm.invoke([HumanMessage(content=fix_prompt)])
            try:
                return self.parser.parse(fix_result.content)
            except Exception as e:
                last_error = str(e)
                print(f"     [Retry {attempt}] 还是失败: {last_error}")
                current_text = fix_result.content

        raise Exception(f"重试 {self.max_retries} 次后仍然解析失败")

# 测试 Retry 版本
retry_parser = RetryJsonParser(ProductInfo, llm)

# 给一个故意"坏"的输出来测试重试
bad_output = '{"name": "iPhone 16 Pro", price: 7999, tags: ["手机"、"旗舰"]}'  # 单引号 + 中文逗号
print(f"\n  📌 测试 RetryParser 处理坏输出:")
print(f"     坏输出: {bad_output}")
parsed_good = retry_parser.parse(bad_output)
print(f"  ✅ 修正后解析成功: {parsed_good}")
print()


# =====================================================================
# 3️⃣  Query Transformation —— RAG 升级：先改写再检索
# =====================================================================
print("=" * 60)
print("3️⃣  Query Transformation（RAG 升级）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 问题：用户用"人话"提问，但"人话"不适合检索
#   用户问: "我听说那家公司好像去年搞了个什么大模型？"
#   直接检索 → 大概率搜不到
#   改写后: "XX公司 2024年 大模型 发布" → 检索命中率飙升
#
# 💡 改写策略（多种可以组合）：
#   1. HyDE（假设性文档嵌入）：让 LLM 先写一个"假想答案"，检索时用假想答案的向量
#   2. 子问题分解：把复杂问题拆成多个子问题分别检索再合并
#   3. 关键词提取：从口语化问题中提取检索关键词
# ---------------------------------------------------------------------

company_docs = [
    "智创科技2024年发布了智创大模型1.0，参数量7B，开源可商用。",
    "新员工入职流程：第一天HR报到领电脑，下午培训，第二天Mentor带。",
    "公司福利：五险一金、15天年假、2000元餐补、弹性工作。",
]

# Step 1: 改写 Prompt —— 把口语化问题改写成检索友好的关键词
rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "你是搜索查询改写专家。把用户的口语化提问改写成 2-3 个"
        "适合搜索引擎/向量数据库检索的关键词查询。\n"
        "规则：\n"
        "  - 提取核心实体（人名、公司、产品、日期）\n"
        "  - 去掉客套话和模糊词\n"
        "  - 每个查询一行，以数字编号\n"
        "  - 只输出改写后的查询，不要解释"
    )),
    ("human", "{question}"),
])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()

# Step 2: 模拟简易检索（用关键词匹配）
def simple_search(query: str, docs: List[str]) -> List[str]:
    """简易关键词检索（生产用 embedding + 向量库）"""
    hits = []
    for d in docs:
        # 简单的关键词重叠打分
        score = sum(1 for kw in query.replace("\n", " ").split() if kw in d)
        if score > 0:
            hits.append((score, d))
    hits.sort(key=lambda x: x[0], reverse=True)
    return [h[1] for h in hits[:2]]

# Step 3: 完整 RAG 升级链
user_question = "那个啥…智创他们去年是不是弄了个模型来着？"
print(f"  🗣️  用户原问题: '{user_question}'")

# 3a: 改写
rewritten = rewrite_chain.invoke({"question": user_question})
print(f"  ✨ 改写后查询:\n     {rewritten}")

# 3b: 用改写后的每个子查询分别检索，合并去重
all_results = []
for sub_q in rewritten.strip().split("\n"):
    clean_q = sub_q.lstrip("0123456789. ").strip()
    if clean_q:
        all_results.extend(simple_search(clean_q, company_docs))
# 去重保持顺序
seen = set()
unique_results = []
for r in all_results:
    if r not in seen:
        seen.add(r)
        unique_results.append(r)

print(f"  🔎 检索到 {len(unique_results)} 条:")
for r in unique_results:
    print(f"     - {r[:50]}...")

# 3c: 最终 LLM 回答
answer_prompt = ChatPromptTemplate.from_messages([
    ("system", "基于以下文档回答，不知道就说不知道。\n文档:\n{context}"),
    ("human", "问题: {question}"),
])
answer = (answer_prompt | llm | StrOutputParser()).invoke({
    "context": "\n".join(unique_results),
    "question": user_question,
})
print(f"  🎯 最终回答: {answer[:100]}...")
print()


# =====================================================================
# 4️⃣  Rerank 重排序 —— 让检索结果更精准
# =====================================================================
print("=" * 60)
print("4️⃣  Rerank 重排序")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 为什么需要 Rerank？
#   向量检索召回率高但不够精准（把"沾边"的都捞上来）
#   Rerank 用更精细的模型对 top-N 结果二次打分，挑最相关的 top-K
#   常见做法：先用向量检索 top-20，再 Rerank 挑 top-3
#
# 💡 Demo 里用 LLM 当 Reranker（比专门的 cross-encoder 慢但零依赖）
#   生产建议用 bge-reranker 或 cohere rerank API
# ---------------------------------------------------------------------

rerank_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "你是相关性评分专家。对每个文档打分 0-10：\n"
        "  10 = 完全匹配，直接回答问题\n"
        "  5  = 部分相关，有一些有用信息\n"
        "  0  = 完全不相关\n\n"
        "输出 JSON 格式:\n"
        '[{"index": 0, "score": 8}, {"index": 1, "score": 3}]'
    )),
    ("human", "问题: {question}\n\n文档列表:\n{docs_text}"),
])

def llm_rerank(query: str, docs: List[str], top_k: int = 2) -> List[str]:
    """用 LLM 做 Rerank（生产用专门的 reranker 模型更快更准）"""
    docs_text = "\n\n".join(f"[Doc {i}]: {d}" for i, d in enumerate(docs))
    parser = JsonOutputParser()
    
    chain = rerank_prompt | llm | parser
    try:
        scores = chain.invoke({"question": query, "docs_text": docs_text})
    except Exception:
        return docs[:top_k]  # 解析失败就兜底取前几个
    
    # 按分数排序取 top_k
    scored = sorted(scores, key=lambda x: x["score"], reverse=True)
    top_indices = [s["index"] for s in scored[:top_k]]
    return [docs[i] for i in top_indices if i < len(docs)]

# 模拟检索返回 5 条"沾边但不够精准"的结果
messy_results = [
    "智创科技2024年发布了大模型。",
    "公司附近有一家很好吃的火锅店。",  # 完全不相关
    "智创大模型1.0参数量7B，开源可商用。",
    "HR 规定年假要提前一周申请。",       # 完全不相关
    "智创科技成立于2021年，位于北京中关村。",
]
query = "智创大模型的参数和开源协议"

print(f"  📌 原始检索结果（5 条，含噪声）:")
for i, d in enumerate(messy_results):
    print(f"     [{i}] {d[:40]}...")

print(f"\n  🔄 Rerank 后 (top-2):")
top = llm_rerank(query, messy_results, top_k=2)
for d in top:
    print(f"     ✅ {d}")
print()


# =====================================================================
# 5️⃣  RunnableParallel —— 同时做 N 件事
# =====================================================================
print("=" * 60)
print("5️⃣  RunnableParallel（LCEL 原生并行）")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 RunnableParallel = LCEL 的"并行分支"
#   输入同时送多个 Runnable 处理，输出合并成一个 dict
#   写法有两种：
#
#   写法 1：字典形式（最常用）
#     RunnableParallel({
#         "summary": llm1,
#         "translation": llm2,
#     })
#     输入 → 同时给 llm1 和 llm2 → 输出 {"summary": ..., "translation": ...}
#
#   写法 2：管道形式（RunnablePassthrough + .assign）
#     RunnablePassthrough.assign(summary=llm1, translation=llm2)
#     保留原始输入字段，同时追加新字段
#
# 💡 什么时候用？
#   - 对同一输入同时做多件事（总结 + 翻译 + 关键词提取）
#   - RAG 里同时做 HyDE 和关键词搜索，再合并结果
# ---------------------------------------------------------------------

# 对同一段文本同时做 3 件事：总结 + 关键词 + 情感分析
analyze_prompt = ChatPromptTemplate.from_messages([
    ("system", "{task}，只输出结果，不要废话。"),
    ("human", "文本: {text}"),
])

summary_chain = analyze_prompt.partial(task="用一句话总结") | llm | StrOutputParser()
keywords_chain = analyze_prompt.partial(task="提取 3-5 个关键词，用逗号分隔") | llm | StrOutputParser()
sentiment_chain = analyze_prompt.partial(task="判断情感(正面/负面/中性)，只输出词") | llm | StrOutputParser()

# 方式 1：RunnableParallel 字典
parallel = RunnableParallel({
    "summary": summary_chain,
    "keywords": keywords_chain,
    "sentiment": sentiment_chain,
})

text = (
    "智创科技今天正式发布了新一代大模型智创2.0，性能比上一代提升30%，"
    "而且完全开源免费，开发者社区反响热烈，大家都很兴奋！"
)
print(f"  📌 输入文本: {text[:50]}...")
result = parallel.invoke({"text": text})
print(f"  ✅ 并行分析结果:")
for key, val in result.items():
    print(f"     {key}: {val}")

# 方式 2：RunnablePassthrough.assign（保留原始输入 + 追加新字段）
print(f"\n  📌 assign 方式（保留原始输入）:")
result2 = (
    RunnablePassthrough.assign(summary=summary_chain)
    .assign(keywords=keywords_chain)
).invoke({"text": text})
print(f"     保留原始 text: '{result2['text'][:30]}...'")
print(f"     追加 summary: '{result2['summary'][:40]}...'")
print()


# =====================================================================
# 6️⃣  Callback 统计 Token 和成本
# =====================================================================
print("=" * 60)
print("6️⃣  Callback 统计 Token 消耗")
print("=" * 60)

# ---------------------------------------------------------------------
# 💡 为什么要统计 Token？
#   - 控制成本（每个 token 都是钱）
#   - 监控调用健康（token 突增可能是 prompt 设计问题）
#   - 给用户展示"本次问答消耗了 X token"
#
# 💡 LangChain 内置的 TokenCountCallbackHandler
#   注意：自定义端点可能不支持 usage_metadata，这时候用简单估算
# ---------------------------------------------------------------------

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.callbacks.base import BaseCallbackHandler

class SimpleTokenCounter(BaseCallbackHandler):
    """简单的 Token 统计回调（不依赖 LLM 返回的 usage 字段）"""
    def __init__(self):
        self.total_tokens = 0
        self.call_count = 0
        self.prompt_chars = 0
        self.output_chars = 0

    def on_llm_end(self, response, **kwargs):
        self.call_count += 1
        # 优先用 LLM 返回的 usage_metadata（如果有）
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            self.total_tokens += (
                response.usage_metadata.get('input_tokens', 0) +
                response.usage_metadata.get('output_tokens', 0)
            )
        else:
            # 兜底估算：英文 4 字符 ≈ 1 token，中文 1.5 字符 ≈ 1 token
            for msg in getattr(response, 'generations', []):
                for gen in msg:
                    content = gen.text or ""
                    self.output_chars += len(content)
            # 估算
            self.total_tokens = int((self.prompt_chars + self.output_chars) / 1.5)

counter = SimpleTokenCounter()

# 把 callback 传给 LLM
from langchain_core.callbacks import CallbackManager
llm_with_cb = get_llm(temperature=0, callbacks=[counter])

# 跑几个调用
for q in ["你好", "1+1 等于几？", "北京是中国首都吗？"]:
    llm_with_cb.invoke([HumanMessage(content=q)])

print(f"  📊 统计结果:")
print(f"     调用次数: {counter.call_count}")
print(f"     估算总 token: ~{counter.total_tokens}")

# 成本估算（假设模型 ¥0.002/1K token）
cost = counter.total_tokens * 0.002 / 1000
print(f"     估算成本: ¥{cost:.4f}")
print()


print("\n✅ LangChain 高阶补充完毕！")
print("\n💡 关键记忆点:")
print("  - Few-shot 给范例比空说格式管用 10 倍")
print("  - JsonOutputParser + Retry 重试 = 生产必备容错")
print("  - RAG 先改写再检索 + Rerank 二次排序 = 命中率翻倍")
print("  - RunnableParallel 并行做多件事 = LCEL 原生支持")
print("  - Callback 统计 token = 成本监控第一步")
