# LangGraph 方法與概念說明

這份文件說明本專案範例實際用到的 LangGraph 方法與概念。假設你已經熟悉 LangChain，但還不熟 LangGraph。

對應範例檔案：

- [examples/economic_multi_agent_graph.py](examples/economic_multi_agent_graph.py)

## 1. LangChain 和 LangGraph 的差異

LangChain 常見寫法比較像「一條 chain」：

```text
Prompt -> Model -> Parser
```

例如：

```python
chain = prompt | model | parser
result = chain.invoke(input)
```

LangGraph 則比較像「流程圖」：

```text
START
  -> node_a
  -> node_b
  -> node_c
  -> END
```

LangGraph 適合處理：

- 多步驟流程
- 多 agent 協作
- 條件分支
- 重試
- 人工審核
- 長時間任務
- 需要保存 state 的任務

簡單說：

```text
LangChain 偏向組合一次性的 LLM 呼叫
LangGraph 偏向編排有狀態的工作流程
```

## 2. StateGraph

範例使用：

```python
builder = StateGraph(EconomicState)
```

`StateGraph` 是 LangGraph 用來建立 graph 的 builder。

你可以把它想成：

```text
我要建立一張流程圖，而這張流程圖中的每個 node 都共享同一份 state。
```

`EconomicState` 是我們自己定義的 state schema：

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

意思是這張 graph 執行期間會維護這些資料。

## 3. State

State 是 LangGraph 的核心。

在 LangChain 裡，你可能習慣把資料一路傳下去：

```text
input -> chain -> output
```

在 LangGraph 裡，每個 node 都是讀取同一份 state，再回傳部分更新。

例如：

```python
def gather_macro_context(state: EconomicState) -> dict:
    return {
        "macro_context": "...",
        "market_data": {"macro": data},
    }
```

這個 node 不需要回傳完整 state，只需要回傳它更新的欄位。

LangGraph 會把它合併回原本的 state。

## 4. Node

範例使用：

```python
builder.add_node("gather_macro_context", gather_macro_context)
```

`add_node()` 用來註冊一個節點。

語法：

```python
builder.add_node("node_name", node_function)
```

其中：

- `"node_name"` 是 graph 裡的節點名稱。
- `node_function` 是實際執行的 Python function。

範例：

```python
builder.add_node("fx_analyst", fx_analyst)
```

代表 graph 裡有一個叫做 `fx_analyst` 的 node，執行時會呼叫 `fx_analyst(state)`。

重要觀念：

```text
node 不一定等於 agent
node 只是 LangGraph 的執行單位
```

在本範例中，我們刻意設計成：

```text
一個 analyst node = 一個簡化版 agent
```

但實務上也可以：

```text
一個 agent = 多個 nodes
```

## 5. START

範例使用：

```python
builder.add_edge(START, "gather_macro_context")
```

`START` 是 LangGraph 內建的特殊節點，代表 graph 的起點。

你不需要自己定義 `START` function。

這行意思是：

```text
Graph 開始後，第一個執行 gather_macro_context。
```

## 6. END

範例使用：

```python
builder.add_edge("portfolio_supervisor", END)
```

`END` 是 LangGraph 內建的特殊節點，代表 graph 結束。

這行意思是：

```text
portfolio_supervisor 執行完後，整個 graph 結束。
```

## 7. Edge

範例使用：

```python
builder.add_edge("gather_macro_context", "precious_metals_analyst")
```

`add_edge()` 用來定義 node 之間的執行順序。

語法：

```python
builder.add_edge("from_node", "to_node")
```

意思是：

```text
from_node 執行完，接著執行 to_node。
```

本範例的 edge：

```python
builder.add_edge(START, "gather_macro_context")
builder.add_edge("gather_macro_context", "precious_metals_analyst")
builder.add_edge("precious_metals_analyst", "fx_analyst")
builder.add_edge("fx_analyst", "equity_index_analyst")
builder.add_edge("equity_index_analyst", "portfolio_supervisor")
builder.add_edge("portfolio_supervisor", END)
```

對應流程：

```text
START
  -> gather_macro_context
  -> precious_metals_analyst
  -> fx_analyst
  -> equity_index_analyst
  -> portfolio_supervisor
  -> END
```

## 8. compile

範例使用：

```python
return builder.compile()
```

`compile()` 會把 `StateGraph` builder 轉成真正可執行的 graph。

你可以把它想成：

```text
前面 add_node / add_edge 只是畫流程圖
compile() 才是把流程圖變成可執行物件
```

通常流程是：

```python
builder = StateGraph(MyState)
builder.add_node(...)
builder.add_edge(...)
graph = builder.compile()
```

## 9. invoke

範例使用：

```python
result = graph.invoke({
    "question": "...",
    "macro_context": "",
    "market_data": {},
    "final_report": "",
})
```

`invoke()` 是執行 graph 的方法。

它的輸入是初始 state。

Graph 執行後，會回傳最後的 state。

所以：

```python
result["final_report"]
```

就是最後 supervisor node 寫進 state 的報告。

對 LangChain 使用者來說，這點很像：

```python
chain.invoke(input)
```

但差別是：

```text
LangChain chain.invoke 通常回傳單一輸出
LangGraph graph.invoke 回傳整個更新後的 state
```

## 10. Partial State Update

Node 回傳的不是完整 state，而是 partial update。

例如：

```python
return {
    "market_data": {"fx": data},
    "fx_view": view,
}
```

這表示：

```text
請把 market_data 和 fx_view 更新回 state
其他欄位保持原樣
```

這是 LangGraph 很重要的設計。

如果每個 node 都要回傳完整 state，程式會變得很冗長，也容易不小心覆蓋別人的資料。

## 11. Reducer

範例使用：

```python
market_data: Annotated[dict[str, dict], merge_dict]
```

以及：

```python
def merge_dict(left: dict[str, dict], right: dict[str, dict]) -> dict[str, dict]:
    return {**left, **right}
```

Reducer 用來告訴 LangGraph：

```text
當同一個 state 欄位被多個 node 更新時，要怎麼合併？
```

如果沒有 reducer，新的值通常會覆蓋舊的值。

但 `market_data` 需要累積不同 agent 查到的資料：

```python
{"macro": ...}
{"metals": ...}
{"fx": ...}
{"equities": ...}
```

所以我們用 `merge_dict()` 合併。

最後 state 裡會得到：

```python
{
    "market_data": {
        "macro": {...},
        "metals": {...},
        "fx": {...},
        "equities": {...},
    }
}
```

## 12. TypedDict

範例使用：

```python
class EconomicState(TypedDict):
    ...
```

`TypedDict` 是 Python 的型別提示，用來描述 dict 裡有哪些 key。

它不是 LangGraph 專用，但 LangGraph 很常搭配 `TypedDict` 定義 state schema。

好處：

- 程式比較清楚。
- IDE 比較容易提示欄位。
- 後續維護比較不容易搞混 state 結構。

## 13. Annotated

範例使用：

```python
market_data: Annotated[dict[str, dict], merge_dict]
```

`Annotated` 是 Python typing 裡的工具，可以在型別之外附加額外資訊。

在 LangGraph 裡，這裡的額外資訊就是 reducer。

也就是說：

```text
market_data 是 dict[str, dict]
如果多個 node 更新它，請用 merge_dict 合併
```

## 14. 本範例完整對照

程式碼：

```python
def build_graph():
    builder = StateGraph(EconomicState)

    builder.add_node("gather_macro_context", gather_macro_context)
    builder.add_node("precious_metals_analyst", precious_metals_analyst)
    builder.add_node("fx_analyst", fx_analyst)
    builder.add_node("equity_index_analyst", equity_index_analyst)
    builder.add_node("portfolio_supervisor", portfolio_supervisor)

    builder.add_edge(START, "gather_macro_context")
    builder.add_edge("gather_macro_context", "precious_metals_analyst")
    builder.add_edge("precious_metals_analyst", "fx_analyst")
    builder.add_edge("fx_analyst", "equity_index_analyst")
    builder.add_edge("equity_index_analyst", "portfolio_supervisor")
    builder.add_edge("portfolio_supervisor", END)

    return builder.compile()
```

白話翻譯：

```text
建立一張使用 EconomicState 的 graph。
註冊五個 node。
指定執行順序。
最後編譯成可以執行的 graph。
```

## 15. 和 LangChain 的對照表

| 你熟悉的 LangChain 概念 | LangGraph 對應概念 |
| --- | --- |
| `chain.invoke(input)` | `graph.invoke(initial_state)` |
| Runnable step | Node |
| Chain 順序 | Edge |
| Input / Output | State |
| 多條 chain 手動串接 | Graph orchestration |
| Memory / intermediate variables | State / Checkpoint |
| Router chain | Conditional edge |
| Agent executor | 可以放進某個 node，或拆成多個 nodes |

## 16. 接下來會用到但本範例還沒用的 Graph 方法

本範例先保持簡單，所以沒有使用以下方法，但之後多 Agent 場景很常見。

### add_conditional_edges

用途：根據 state 決定下一步走哪個 node。

概念：

```text
如果資料不足 -> 回去查資料
如果資料足夠 -> 產生報告
```

本專案另外提供一個可執行範例：

- [examples/economic_multi_agent_loop_graph.py](examples/economic_multi_agent_loop_graph.py)

它示範如何用 state 記錄：

- `retry_count`：目前已經重跑幾次。
- `max_retries`：最多允許重跑幾次。
- `quality_passed`：審查是否通過。
- `critique`：reviewer agent 給 analyst team 的修改意見。

核心流程：

```text
START
  -> analyst_team
  -> reviewer_agent
  -> quality_passed?
       是 -> final_writer -> END
       否，而且 retry_count < max_retries -> 回到 analyst_team
       否，但 retry_count >= max_retries -> final_writer -> END
```

這種設計就是 LangGraph 裡常見的 loop：

```text
產生草稿 -> 審查 -> 不合格 -> 回去修正 -> 再審查
```

對應程式碼：

```python
builder.add_conditional_edges(
    "reviewer_agent",
    route_after_review,
    {
        "revise": "analyst_team",
        "finish": "final_writer",
    },
)
```

其中 `route_after_review()` 會讀取 state，決定下一步：

```python
def route_after_review(state: LoopState) -> Literal["revise", "finish"]:
    if state["quality_passed"]:
        return "finish"

    if state["retry_count"] >= state["max_retries"]:
        return "finish"

    return "revise"
```

重點是：

```text
loop 不是靠 while 寫在 node 裡
loop 是靠 conditional edge 把流程導回前面的 node
state 負責記錄目前進度與是否該停止
```

### checkpointer

用途：保存 graph 執行過程中的 state。

適合：

- 長時間任務
- 多輪對話
- 中斷後恢復
- human-in-the-loop

### stream

用途：邊執行 graph 邊拿到中間結果。

適合：

- 顯示每個 agent 的執行進度
- UI 即時更新
- debug 多步驟流程

## 17. 最小心智模型

如果你只想先記住最重要的部分：

```text
StateGraph = 建立有狀態流程圖
State = 所有 node 共用的資料
Node = 一個執行步驟，可以是 function、LLM、tool 或 agent
Edge = 決定 node 執行順序
START = graph 起點
END = graph 終點
compile = 把流程圖變成可執行 graph
invoke = 執行 graph，輸入初始 state，回傳最終 state
Reducer = 同一欄位被多個 node 更新時的合併規則
```

## 18. Checkpointer 與 Thread ID

如果你想讓下一個 prompt 接續上一輪 state，需要在 compile 時加 checkpointer：

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
```

執行時要提供 `thread_id`：

```python
config = {"configurable": {"thread_id": "demo-user-zero60611"}}
graph.invoke(input_state, config=config)
```

同一個 `thread_id` 會接續同一條對話 state。

本專案範例：

- [examples/agent_workflow_memory_graph.py](examples/agent_workflow_memory_graph.py)

它用 `conversation_memory` 保存使用者問題與 assistant 回答，並用 reviewer loop 讓答案不合格時回到前面的 node 重新搜尋與修正。

更完整的 agent workflow 架構與程式碼對照請看：

- [AGENT_WORKFLOW_GUIDE.md](AGENT_WORKFLOW_GUIDE.md)
