# AI Agent Workflow 架構說明與本專案程式碼對照

本文說明目前專案中的 LangGraph agent workflow 是否符合現代 AI agent 的常見架構，以及每個能力在程式碼中的實作位置。

主要對應程式：

- [examples/agent_workflow_memory_graph.py](examples/agent_workflow_memory_graph.py)
- [tests/test_agent_workflow_memory_graph.py](tests/test_agent_workflow_memory_graph.py)

## 1. 這版是否符合現代 AI Agent Workflow

目前這版符合「教學型 AI agent workflow」的核心骨架。

它已經包含：

| 能力 | 本專案是否有 | 實作位置 |
| --- | --- | --- |
| 狀態管理 state | 有 | `AgentWorkflowState` |
| 多輪記憶 memory | 有 | `conversation_memory`、`append_list()`、`InMemorySaver` |
| thread 隔離 | 有 | `run_turn()` 裡的 `thread_id` |
| 檢索 retrieval | 有 | `retrieve_context()`、`keyword_retrieve()`、`embedding_retrieve()` |
| 可選 embedding | 有 | `embedding_retrieve()` 使用 `HuggingFaceEmbeddings` |
| 可選 LLM | 有 | `call_groq_llm()` 使用 `ChatGroq` |
| 無 API key fallback | 有 | `rule_based_draft()`、`keyword_retrieve()` |
| 草稿產生 drafting | 有 | `draft_answer()` |
| reviewer / critique | 有 | `reviewer_agent()` |
| loop / retry | 有 | `route_after_review()`、`add_conditional_edges()` |
| 防止無限 loop | 有 | `retry_count`、`max_retries` |
| 最終輸出與記憶保存 | 有 | `save_memory_and_finish()` |
| 自動測試 | 有 | `tests/test_agent_workflow_memory_graph.py` |

所以它不是單純：

```text
Prompt -> LLM -> Answer
```

而是：

```text
使用者問題
  -> 寫入記憶
  -> 檢索資料
  -> 產生草稿
  -> reviewer 檢查
  -> 不合格就重新檢索 / 重寫
  -> 合格就輸出
  -> 把最終答案寫回記憶
```

這就是很多現代 agent 系統會採用的基本 workflow。

## 2. 現代 AI Agent Workflow 通常長什麼樣子

主流 agent workflow 通常不是一次 LLM 呼叫，而是多個步驟組合：

```text
Input
  -> Memory
  -> Planning
  -> Retrieval / Tool Use
  -> Reasoning / Drafting
  -> Evaluation / Review
  -> Revise or Act
  -> Save Memory
  -> Output
```

在 LangGraph 裡，這些步驟通常會被拆成多個 node，並用 state 串起來。

本專案目前是簡化版：

```text
remember_user_prompt
  -> retrieve_context
  -> draft_answer
  -> reviewer_agent
  -> route_after_review
       revise -> retrieve_context
       finish -> save_memory_and_finish
  -> END
```

對應程式碼在 `build_graph()`：

```python
builder.add_node("remember_user_prompt", remember_user_prompt)
builder.add_node("retrieve_context", retrieve_context)
builder.add_node("draft_answer", draft_answer)
builder.add_node("reviewer_agent", reviewer_agent)
builder.add_node("save_memory_and_finish", save_memory_and_finish)

builder.add_edge(START, "remember_user_prompt")
builder.add_edge("remember_user_prompt", "retrieve_context")
builder.add_edge("retrieve_context", "draft_answer")
builder.add_edge("draft_answer", "reviewer_agent")
builder.add_conditional_edges(
    "reviewer_agent",
    route_after_review,
    {
        "revise": "retrieve_context",
        "finish": "save_memory_and_finish",
    },
)
builder.add_edge("save_memory_and_finish", END)
```

## 3. State：Agent 的工作記憶體

程式位置：

```python
class AgentWorkflowState(TypedDict, total=False):
    question: str
    retrieved_context: str
    draft_answer: str
    critique: str
    final_answer: str
    retry_count: int
    max_retries: int
    quality_passed: bool
    use_llm: bool
    use_embeddings: bool
    conversation_memory: Annotated[list[str], append_list]
    sources: Annotated[list[str], append_list]
```

這個 class 定義整個 graph 執行過程中會保存哪些資訊。

重要欄位：

| 欄位 | 用途 |
| --- | --- |
| `question` | 這一輪使用者輸入 |
| `retrieved_context` | retriever 找到的資料 |
| `draft_answer` | draft node 產生的草稿 |
| `critique` | reviewer 給的修改意見 |
| `final_answer` | 最後輸出 |
| `retry_count` | 已重試幾次 |
| `max_retries` | 最多重試幾次 |
| `quality_passed` | reviewer 是否通過 |
| `use_llm` | 是否嘗試使用 Groq LLM |
| `use_embeddings` | 是否嘗試使用 HuggingFace embeddings |
| `conversation_memory` | 多輪對話記憶 |
| `sources` | 檢索到的知識來源 id |

為什麼要這樣做：

```text
Agent 不只需要輸入與輸出。
它還需要記錄中間狀態、查到的資料、錯誤、評論、重試次數與歷史記憶。
```

這也是 LangGraph 比單純 LangChain chain 更適合 agent workflow 的原因。

## 4. Memory：跨 Prompt 記憶

程式位置：

```python
conversation_memory: Annotated[list[str], append_list]
```

以及：

```python
def append_list(left: list[str], right: list[str]) -> list[str]:
    return left + right
```

`conversation_memory` 用來保存多輪對話。

`append_list()` 是 reducer，表示每次 node 回傳新的記憶時，不要覆蓋舊記憶，而是 append。

寫入使用者問題的位置：

```python
def remember_user_prompt(state: AgentWorkflowState) -> dict:
    question = state["question"]
    return {
        "conversation_memory": [f"User: {question}"],
        "retry_count": 0,
        "quality_passed": False,
        "critique": "",
        "draft_answer": "",
        "final_answer": "",
    }
```

寫入 assistant 最終回答的位置：

```python
def save_memory_and_finish(state: AgentWorkflowState) -> dict:
    final_answer = (...)
    return {
        "final_answer": final_answer,
        "conversation_memory": [f"Assistant: {final_answer}"],
    }
```

所以每一輪會保存：

```text
User: ...
Assistant: ...
```

下一輪同一個 `thread_id` 可以讀到前面累積的 `conversation_memory`。

## 5. Checkpointer 與 Thread ID：讓下一輪 Prompt 接續上一輪

程式位置：

```python
checkpointer = InMemorySaver()
return builder.compile(checkpointer=checkpointer)
```

`InMemorySaver` 是 LangGraph 的 checkpointer。

它負責保存 graph state。

執行時用 `thread_id` 指定是哪一條對話：

```python
def run_turn(graph, thread_id: str, question: str) -> AgentWorkflowState:
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(..., config=config)
```

同一個 `thread_id`：

```text
會接續同一份 state
```

不同 `thread_id`：

```text
是不同對話，不會互相污染
```

這就是接近 ChatGPT / Claude 多輪對話記憶的關鍵。

但要注意：

```text
LangGraph 不會自動決定你要記什麼。
你要在 state 裡定義欄位，並在 node 裡寫入記憶。
```

## 6. Retrieval：搜尋相關知識

程式位置：

```python
def retrieve_context(state: AgentWorkflowState) -> dict:
    question = state["question"]
    use_embeddings = state.get("use_embeddings", False)
    ...
```

這個 node 負責根據使用者問題搜尋相關知識。

目前有兩種模式。

### 6.1 Keyword fallback

程式位置：

```python
def keyword_retrieve(question: str, limit: int = 2) -> tuple[str, list[str]]:
```

它會從：

```python
ECONOMIC_KNOWLEDGE_BASE = [...]
```

裡面找出相關文字。

優點：

```text
不用 API key
不用下載模型
測試穩定
適合教學與 CI
```

### 6.2 HuggingFace Embeddings

程式位置：

```python
def embedding_retrieve(question: str, limit: int = 2) -> tuple[str, list[str]]:
    from langchain_huggingface import HuggingFaceEmbeddings

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
```

這裡對應你提供的寫法：

```python
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

流程是：

```text
知識庫文字 -> embed_documents()
使用者問題 -> embed_query()
cosine_similarity 比對
取最相近的資料
```

相似度計算在：

```python
def cosine_similarity(left: list[float], right: list[float]) -> float:
```

為什麼要這樣做：

```text
LLM 本身不一定知道你的內部資料或最新資料。
retrieval 可以把外部知識放進 prompt，降低胡亂回答的機率。
```

## 7. LLM：用 ChatGroq 產生回答

程式位置：

```python
def call_groq_llm(state: AgentWorkflowState) -> str:
    from langchain_core.messages.human import HumanMessage
    from langchain_groq import ChatGroq

    model = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        max_retries=2,
    )
```

這裡對應你提供的寫法：

```python
from langchain_groq import ChatGroq
from langchain_core.messages.human import HumanMessage

model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.0,
    max_retries=2,
)
```

這個 function 會把以下資訊組成 prompt：

```text
使用者問題
檢索資料 retrieved_context
最近對話記憶 conversation_memory
Reviewer 意見 critique
```

然後呼叫：

```python
response = model.invoke([HumanMessage(content=prompt)])
return response.content
```

為什麼要把 LLM 放在 node 裡：

```text
Graph 負責流程控制。
LLM 負責推理與文字生成。
這樣比把所有邏輯塞進一個 prompt 更容易測試與維護。
```

## 8. 無 API Key Fallback：讓範例與測試穩定

程式位置：

```python
def rule_based_draft(state: AgentWorkflowState) -> str:
```

以及：

```python
def draft_answer(state: AgentWorkflowState) -> dict:
    use_llm = state.get("use_llm", False)
    has_key = bool(os.getenv("GROQ_API_KEY"))

    if use_llm and has_key:
        try:
            answer = call_groq_llm(state)
        except Exception as exc:
            answer = f"{rule_based_draft(state)}\n\n[LLM fallback] ..."
    else:
        answer = rule_based_draft(state)
```

這代表：

```text
有 GROQ_API_KEY 且 use_llm=True -> 嘗試用 ChatGroq
沒有 key 或呼叫失敗 -> 使用 rule_based_draft
```

這樣設計的好處：

```text
範例可以直接跑
測試不需要外部 API
教學時不會被金鑰、網路、模型服務中斷
Production 時又可以切換成真 LLM
```

## 9. Reviewer：品質檢查與 Critique

程式位置：

```python
def reviewer_agent(state: AgentWorkflowState) -> dict:
```

核心邏輯：

```python
answer = state.get("draft_answer", "")
current_draft = answer.split("對話記憶：", 1)[0]
required_terms = ["證據：", "風險：", "下一步觀察：", "美元", "黃金", "股"]
missing_terms = [term for term in required_terms if term not in current_draft]
```

如果缺少必要元素：

```python
return {
    "quality_passed": False,
    "critique": f"缺少必要元素：{', '.join(missing_terms)}。請補齊後重寫。",
}
```

如果通過：

```python
return {
    "quality_passed": True,
    "critique": "草稿包含結論、證據、風險與下一步觀察，可以輸出。",
}
```

這裡有一個重要細節：

```python
current_draft = answer.split("對話記憶：", 1)[0]
```

原因是 reviewer 應該檢查「本輪草稿」，不能因為 `conversation_memory` 裡有上一輪完整答案，就誤判本輪合格。

這是 agent workflow 裡很常見的問題：

```text
記憶可以幫助推理
但也可能污染 evaluator
```

所以 evaluator / reviewer 要清楚知道自己檢查哪一段內容。

## 10. Loop / Retry：不合格就回去重做

程式位置：

```python
def route_after_review(state: AgentWorkflowState) -> Literal["revise", "finish"]:
    if state.get("quality_passed", False):
        return "finish"

    if state.get("retry_count", 0) >= state.get("max_retries", 3):
        return "finish"

    return "revise"
```

它會根據 state 決定下一步：

```text
quality_passed=True -> finish
retry_count >= max_retries -> finish
否則 -> revise
```

Graph 裡對應：

```python
builder.add_conditional_edges(
    "reviewer_agent",
    route_after_review,
    {
        "revise": "retrieve_context",
        "finish": "save_memory_and_finish",
    },
)
```

這就是 LangGraph 裡的 loop。

不是在 node 裡寫：

```python
while not done:
    ...
```

而是：

```text
用 state 記錄狀態
用 conditional edge 決定流程要回去哪裡
```

優點：

```text
流程可視化
每一步 state 可保存
可中斷恢復
容易加 human-in-the-loop
容易測試 routing 條件
```

## 11. 測試：確認 Loop 與 Memory 真的有效

程式位置：

```python
class AgentWorkflowMemoryGraphTest(unittest.TestCase):
    def test_agent_workflow_loops_and_persists_memory(self):
```

測試做了兩輪：

```python
first = run_turn(
    graph,
    thread_id,
    "請分析目前貴金屬、外匯與股價指數的跨資產情境。",
)
```

然後同一個 `thread_id` 再問：

```python
second = run_turn(
    graph,
    thread_id,
    "延續上一輪，如果美元轉弱，黃金和股市會怎麼反應？",
)
```

驗證：

```python
self.assertTrue(second["quality_passed"])
self.assertEqual(second["retry_count"], 2)
self.assertGreaterEqual(len(second["conversation_memory"]), 4)
self.assertTrue(any("貴金屬" in item for item in second["conversation_memory"]))
self.assertTrue(any("美元轉弱" in item for item in second["conversation_memory"]))
```

這證明：

```text
同一個 thread_id 下，第二輪能看到第一輪累積的 conversation_memory。
reviewer loop 會讓不完整草稿重跑到合格。
```

## 12. 為什麼主流 AI Agent 要這樣設計

單次 LLM 呼叫的問題：

```text
容易忘記前文
不知道外部資料
答案沒有驗證
不能自己修正
不能拆解任務
不容易中斷恢復
不容易追蹤每一步發生什麼
```

Agent workflow 的解法：

```text
State 保存狀態
Memory 保存對話
Retrieval 找外部知識
LLM 產生推理與草稿
Reviewer 檢查品質
Conditional edge 控制分支與 loop
Checkpointer 支援多輪與恢復
```

所以這種架構比單純 prompt 更接近可維護系統。

## 13. 這樣做的優點

### 13.1 可控

每個步驟都有明確責任：

```text
remember_user_prompt -> 記憶
retrieve_context -> 檢索
draft_answer -> 產生草稿
reviewer_agent -> 審查
save_memory_and_finish -> 保存與輸出
```

### 13.2 可除錯

答案不好時，可以定位是哪一段出問題：

```text
retrieval 找錯資料
draft prompt 不好
reviewer 太鬆
memory 污染 evaluator
routing 條件錯誤
max_retries 太低
```

### 13.3 可測試

因為每個 node 是 function，所以可以測：

```text
state input -> node output
```

目前測試檔就是用 `unittest` 確認 workflow 行為。

### 13.4 可替換

目前 retriever 是簡化版，之後可以替換成：

```text
FAISS
Chroma
Elasticsearch
Postgres pgvector
公司內部知識庫
```

目前 LLM 是 optional `ChatGroq`，之後也可以換成：

```text
OpenAI
Claude
Gemini
Ollama
本機模型
```

Graph 架構不用大改。

### 13.5 可擴充成多 Agent

目前是：

```text
retriever -> drafter -> reviewer
```

之後可以擴充成：

```text
planner
  -> metals_agent
  -> fx_agent
  -> equity_agent
  -> risk_reviewer
  -> final_writer
```

也可以把不同 agent 的結果都寫進同一份 state。

## 14. 目前這版和 Production Agent 的差距

目前是教學版，還不是 production agent。

Production 常見還會加：

| 能力 | 目前狀態 | 之後可怎麼補 |
| --- | --- | --- |
| 持久化 checkpoint | 目前用 `InMemorySaver` | 改 SQLite / Postgres checkpointer |
| 真向量資料庫 | 目前用記憶體 list | 改 FAISS / Chroma / pgvector |
| 真工具調用 | 目前是內建資料 | 加 search、SQL、API、GitHub、Email |
| Planner | 尚未獨立 | 新增 planner node |
| Tool executor | 尚未獨立 | 新增 tool executor node |
| Human-in-the-loop | 尚未加入 | 加人工審核 node |
| Streaming | 尚未加入 | 用 `graph.stream()` |
| Observability | 尚未加入 | 加 logging、trace、LangSmith |
| 權限控管 | 尚未加入 | tool allowlist、approval gate |
| 成本控制 | 尚未加入 | token budget、max tool calls、timeout |

## 15. 本專案目前的定位

這版的定位是：

```text
現代 AI agent workflow 的可執行教學骨架
```

它不是完整產品，但方向正確，因為它已經具備：

```text
state
memory
retrieval
drafting
review
loop
conditional routing
thread continuation
optional LLM
optional embedding
test coverage
```

如果要往更主流 production agent 前進，建議下一步依序做：

```text
1. 加 planner node
2. 加 persistent checkpointer
3. 加 FAISS / Chroma retriever
4. 加 tool executor node
5. 加 graph.stream() 顯示每一步狀態
6. 加 human approval node
```
