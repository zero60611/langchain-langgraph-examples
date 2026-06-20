# LangGraph 三 Agent 經濟數據分析範例

這個範例示範一個具體的多 agent 場景：

- `precious_metals_analyst`：分析黃金、白銀、實質利率與避險需求。
- `fx_analyst`：分析美元指數、EUR/USD、USD/JPY 與利差。
- `equity_index_analyst`：分析 S&P 500、Nasdaq 100、VIX 與風險偏好。
- `portfolio_supervisor`：整合三個 analyst 的輸出，產生總結、風險與交易假設。

流程重點是 LangGraph 的 `StateGraph`：每個 node 都讀取同一份 `EconomicState`，再把自己的分析結果寫回 state。最後 supervisor node 不需要重新抓資料，只要讀取前面三個 agent 累積的結論。

## 安裝

```bash
pip install -r requirements.txt
```

## 執行

```bash
python examples/economic_multi_agent_graph.py
```

範例預設不呼叫真實 LLM，也不連外抓即時資料；`market_data_search()` 是一個假的 search tool，用固定資料模擬「agent 分析過程中去查資料」。這樣你可以先專注理解 LangGraph 的 state、node、edge 與多 agent orchestration。

## Graph 流程

```text
START
  -> gather_macro_context
  -> precious_metals_analyst
  -> fx_analyst
  -> equity_index_analyst
  -> portfolio_supervisor
  -> END
```

這是最容易理解的版本：三個 analyst 依序跑。實務上如果三個 agent 彼此沒有依賴，也可以改成平行 fan-out / fan-in，但初學時先看順序流程比較清楚。

## State 裡放什麼

`EconomicState` 包含：

- `question`：使用者的分析問題。
- `macro_context`：總體背景。
- `market_data`：各 agent 查到的市場資料。
- `metals_view`：貴金屬 agent 的分析。
- `fx_view`：外匯 agent 的分析。
- `equity_view`：股價指數 agent 的分析。
- `final_report`：supervisor 整合後的結論。

## 如果要接真實 LLM

可以把三個 analyst function 內的 rule-based 分析替換成 LangChain prompt + model：

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是專業總經與跨資產分析師。"),
    ("human", "{question}\n\n資料：{market_data}")
])
chain = prompt | model
response = chain.invoke({"question": state["question"], "market_data": data})
```

但 graph 架構本身不需要改：node 還是一個讀 state、回傳 partial state update 的 Python function。
# LangGraph 三 Agent 經濟數據分析範例

完整繁體中文技術說明請看 [TECHNICAL_NOTES.md](TECHNICAL_NOTES.md)。

如果你主要想理解本範例用到的 LangGraph 方法與用途，請看 [LANGGRAPH_METHODS.md](LANGGRAPH_METHODS.md)。

如果你想了解這個專案和主流 AI agent workflow 的對應關係，請看 [AGENT_WORKFLOW_GUIDE.md](AGENT_WORKFLOW_GUIDE.md)。

如果 README 下方在某些 Windows 終端顯示亂碼，請以 `TECHNICAL_NOTES.md` 為準；範例程式本身已加入繁體中文註解。
