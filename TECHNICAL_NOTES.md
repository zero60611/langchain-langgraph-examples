# 技術文件：LangGraph 三 Agent 經濟數據分析

本文說明 [examples/economic_multi_agent_graph.py](examples/economic_multi_agent_graph.py) 的設計與執行流程。

## 1. 這個範例在解決什麼問題

使用者提出一個跨資產總經問題：

```text
在目前利率偏高、美元偏強但股市仍創高的環境下，
如何看貴金屬、外匯與股價指數？
```

這類問題不是單一模型回答一次就結束，因為它通常需要多個視角：

- 貴金屬視角：黃金、白銀、實質利率、央行買盤、ETF 資金流。
- 外匯視角：美元指數、EUR/USD、USD/JPY、利差、干預風險。
- 股價指數視角：S&P 500、Nasdaq 100、VIX、盈餘修正、市場廣度。

所以這裡把三個分析角色拆成三個 LangGraph node，最後再交給 supervisor node 整合。

## 2. Graph 執行流程

目前的 graph 是線性流程，方便理解：

```text
START
  -> gather_macro_context
  -> precious_metals_analyst
  -> fx_analyst
  -> equity_index_analyst
  -> portfolio_supervisor
  -> END
```

各 node 的職責：

| Node | 職責 |
| --- | --- |
| `gather_macro_context` | 取得共同總體背景，例如美債殖利率、實質利率、CPI、Fed 語氣 |
| `precious_metals_analyst` | 分析黃金、白銀與實質利率對貴金屬的影響 |
| `fx_analyst` | 分析美元、主要匯率、利差與日圓干預風險 |
| `equity_index_analyst` | 分析股價指數、VIX、盈餘修正與市場廣度 |
| `portfolio_supervisor` | 整合三個 analyst 的觀點，產生最後報告 |

## 3. State 是什麼

LangGraph 的核心是 state。你可以把 state 想成整個流程共用的一份工作區。

在這個範例裡，state 型別是 `EconomicState`：

```python
class EconomicState(TypedDict):
    question: str
    macro_context: str
    market_data: Annotated[dict[str, dict], merge_dict]
    metals_view: AnalystView
    fx_view: AnalystView
    equity_view: AnalystView
    final_report: str
```

欄位用途：

| 欄位 | 用途 |
| --- | --- |
| `question` | 使用者原始問題 |
| `macro_context` | 共同總體背景 |
| `market_data` | 各 node 查到的資料 |
| `metals_view` | 貴金屬 analyst 的結論 |
| `fx_view` | 外匯 analyst 的結論 |
| `equity_view` | 股價指數 analyst 的結論 |
| `final_report` | supervisor 最後產出的整合報告 |

每個 node 都可以讀取 state，但通常只回傳自己要新增或更新的欄位。

## 4. Node 如何更新 State

LangGraph node 通常是一個 Python function。

例如：

```python
def precious_metals_analyst(state: EconomicState) -> dict:
    data = market_data_search("metals")
    macro = state["market_data"]["macro"]
    ...
    return {"market_data": {"metals": data}, "metals_view": view}
```

這代表：

1. 從 state 讀取 `market_data["macro"]`。
2. 呼叫 `market_data_search("metals")` 查貴金屬資料。
3. 產生 `metals_view`。
4. 回傳 partial state update。

Node 不需要回傳完整 state。LangGraph 會把回傳值合併回原本的 state。

## 5. Reducer：為什麼 `market_data` 要用 `merge_dict`

`market_data` 的型別是：

```python
market_data: Annotated[dict[str, dict], merge_dict]
```

這表示當不同 node 都回傳 `market_data` 時，LangGraph 要用 `merge_dict()` 合併，而不是直接覆蓋。

例如第一個 node 回傳：

```python
{"market_data": {"macro": macro_data}}
```

貴金屬 node 回傳：

```python
{"market_data": {"metals": metals_data}}
```

如果沒有 reducer，後面的 `market_data` 可能會覆蓋前面的資料。

有了 `merge_dict()` 後，結果會保留成：

```python
{
    "market_data": {
        "macro": macro_data,
        "metals": metals_data,
    }
}
```

這對多 Agent 場景很重要，因為每個 Agent 都會把自己的資料與分析結果放進共享 state。

## 6. 目前為什麼使用假的資料工具

`market_data_search()` 是 mock tool，也就是假的資料查詢工具。

這樣設計是為了讓範例可以直接執行，不需要：

- API key
- 網路連線
- 外部行情供應商
- 真實 LLM

你可以先專注理解 LangGraph 的核心：

- state 怎麼設計
- node 怎麼讀寫 state
- edge 怎麼串流程
- supervisor 怎麼整合其他 agent 的結果

實務上可以把 `market_data_search()` 換成：

- FRED
- Yahoo Finance
- Alpha Vantage
- Bloomberg / Refinitiv
- 搜尋 API
- 向量資料庫
- 公司內部資料庫

## 7. 如何改成真正 LLM Agent

目前 analyst node 是 rule-based。也就是用 Python 條件判斷模擬分析。

如果要改成 LLM，可以在 node 裡面加入 LangChain chain：

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是專業總經與跨資產分析師，請根據資料產生嚴謹分析。"),
    ("human", "問題：{question}\n\n市場資料：{market_data}")
])

chain = prompt | model

response = chain.invoke({
    "question": state["question"],
    "market_data": data,
})
```

重點是：node 內部可以從 rule-based 換成 LLM，但 graph 的架構不用改。

## 8. 如何執行

安裝依賴：

```bash
pip install -r requirements.txt
```

執行範例：

```bash
python examples/economic_multi_agent_graph.py
```

## 9. 後續可以擴充的方向

可以繼續加入：

- `Conditional edge`：根據資料品質決定是否重查或重跑某個 analyst。
- `Parallel fan-out / fan-in`：三個 analyst 平行執行，最後匯流到 supervisor。
- `Checkpointer`：保存 thread state，支援中斷恢復與長期對話。
- `Human-in-the-loop`：最後報告送出前，加入人工審核。
- 真實資料工具：串接即時行情、新聞、總經資料庫或 RAG。

## 10. Loop 範例：直到結果合格才結束

如果你想看「agent 多次修改，直到 reviewer 認為結果合格」的流程，請看：

- [examples/economic_multi_agent_loop_graph.py](examples/economic_multi_agent_loop_graph.py)

這個範例使用：

- `retry_count` 記錄目前重試次數。
- `max_retries` 避免無限迴圈。
- `quality_passed` 記錄 reviewer 是否通過。
- `add_conditional_edges()` 根據 state 決定要結束或回到前面 node 重跑。

流程：

```text
analyst_team -> reviewer_agent
  -> 通過：final_writer -> END
  -> 不通過且還能重試：回到 analyst_team
  -> 不通過但已達上限：final_writer -> END
```

這是 LangGraph 很重要的模式：不要在 node 裡寫一個很大的 `while`，
而是把「是否繼續」交給 conditional edge，由 state 控制流程。

## 11. Agent Workflow：跨 Prompt 記憶、搜尋、推理與 Loop

更完整的 agent workflow 範例請看：

- [examples/agent_workflow_memory_graph.py](examples/agent_workflow_memory_graph.py)

這個範例示範：

- 用 `InMemorySaver` 作為 checkpointer。
- 用 `thread_id` 區分不同對話。
- 用 `conversation_memory` 保存多輪 prompt 的狀態。
- 用 retriever node 搜尋相關知識。
- 用 draft node 產生答案。
- 用 reviewer node 檢查答案是否足夠。
- 用 `add_conditional_edges()` 不合格就 loop 回去重做。
- 可選擇接 `ChatGroq` 與 `HuggingFaceEmbeddings`。

預設不需要 API key；如果要啟用 LLM 或 embedding，請看：

- [OPTIONAL_LLM_SETUP.md](OPTIONAL_LLM_SETUP.md)

如果要看「主流 AI agent workflow」和本專案程式碼的逐項對照，請看：

- [AGENT_WORKFLOW_GUIDE.md](AGENT_WORKFLOW_GUIDE.md)
