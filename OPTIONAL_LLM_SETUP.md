# 可選：接上 Groq LLM 與 HuggingFace Embeddings

[examples/agent_workflow_memory_graph.py](examples/agent_workflow_memory_graph.py) 預設不需要 API key，也不需要下載 embedding model。

預設設定：

```python
"use_llm": False
"use_embeddings": False
```

這樣測試與範例會使用 deterministic fallback，方便先學 LangGraph 的：

- state
- checkpointer
- thread_id
- retriever
- reviewer loop
- conditional edge

## 安裝可選套件

如果要使用 Groq LLM 與 HuggingFace embeddings，可以另外安裝：

```bash
pip install -r requirements-llm.txt
```

## Groq LLM

設定環境變數：

```powershell
$env:GROQ_API_KEY="你的 Groq API key"
```

程式裡使用：

```python
from langchain_groq import ChatGroq
from langchain_core.messages.human import HumanMessage

model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.0,
    max_retries=2,
)
```

把 invoke input 改成：

```python
"use_llm": True
```

## HuggingFace Embeddings

程式裡支援：

```python
from langchain_huggingface import HuggingFaceEmbeddings

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

把 invoke input 改成：

```python
"use_embeddings": True
```

第一次執行可能會下載模型。如果套件或模型不可用，程式會自動 fallback 到 keyword retriever。

## 這個範例和 ChatGPT / Claude 式記憶的差異

LangGraph 不會自動記憶所有事情。你要明確設計 state。

這個範例用：

```python
conversation_memory: Annotated[list[str], append_list]
```

搭配：

```python
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
config = {"configurable": {"thread_id": "demo-user-zero60611"}}
```

同一個 `thread_id` 的下一輪 prompt 會接續前一輪 state。

如果換成不同 `thread_id`，就是另一條獨立對話。
