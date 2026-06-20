from __future__ import annotations

import math
import os
from typing import Annotated, Literal, TypedDict

try:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:  # pragma: no cover - used only before dependencies are installed.
    raise SystemExit(
        "Missing dependency: langgraph. Install with `pip install -r requirements.txt`."
    ) from exc


ECONOMIC_KNOWLEDGE_BASE = [
    {
        "id": "real-yield-gold",
        "text": (
            "實質利率上升通常會壓抑黃金，因為黃金沒有孳息；"
            "但央行買盤、避險需求與美元走弱可以抵銷部分壓力。"
        ),
    },
    {
        "id": "usd-fx",
        "text": (
            "美元通常受美國利差、避險需求與成長相對優勢支撐；"
            "若市場開始定價降息或美國數據轉弱，美元可能回落。"
        ),
    },
    {
        "id": "equity-index-risk",
        "text": (
            "股價指數上漲若由少數大型科技股推動，市場廣度偏窄，"
            "代表行情脆弱度較高；VIX 偏低則通常代表短期風險偏好仍佳。"
        ),
    },
    {
        "id": "cross-asset-loop",
        "text": (
            "跨資產分析需要同時檢查利率、美元、股市、波動率與貴金屬。"
            "若結論缺少證據、風險或資產間矛盾，應重新搜尋或修正。"
        ),
    },
]


def append_list(left: list[str], right: list[str]) -> list[str]:
    """把 node 回傳的 list 累積到 state 裡。

    conversation_memory、sources 這類欄位需要保留歷史，不適合被新值覆蓋。
    """

    return left + right


class AgentWorkflowState(TypedDict, total=False):
    """可跨 prompt 保存的 agent workflow state。

    total=False 讓每次 invoke 可以只傳入這一輪要更新的欄位。
    其餘欄位會透過 checkpointer 從同一個 thread_id 的前次狀態接續。
    """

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


def keyword_retrieve(question: str, limit: int = 2) -> tuple[str, list[str]]:
    """不依賴 embedding 套件的 fallback retriever。"""

    scored_docs = []
    question_terms = set(question.lower().replace("，", " ").replace("。", " ").split())
    for doc in ECONOMIC_KNOWLEDGE_BASE:
        doc_terms = set(doc["text"].lower().replace("，", " ").replace("。", " ").split())
        score = len(question_terms & doc_terms)
        scored_docs.append((score, doc))

    scored_docs.sort(key=lambda item: item[0], reverse=True)
    selected = [doc for _, doc in scored_docs[:limit]]
    return "\n".join(doc["text"] for doc in selected), [doc["id"] for doc in selected]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def embedding_retrieve(question: str, limit: int = 2) -> tuple[str, list[str]]:
    """使用 HuggingFaceEmbeddings 的 retriever。

    這個函式需要安裝 optional dependencies，且第一次執行可能下載模型。
    若匯入失敗，呼叫端會自動 fallback 到 keyword_retrieve。
    """

    from langchain_huggingface import HuggingFaceEmbeddings

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    texts = [doc["text"] for doc in ECONOMIC_KNOWLEDGE_BASE]
    doc_vectors = embedding_model.embed_documents(texts)
    query_vector = embedding_model.embed_query(question)

    scored_docs = [
        (cosine_similarity(query_vector, vector), doc)
        for vector, doc in zip(doc_vectors, ECONOMIC_KNOWLEDGE_BASE)
    ]
    scored_docs.sort(key=lambda item: item[0], reverse=True)
    selected = [doc for _, doc in scored_docs[:limit]]
    return "\n".join(doc["text"] for doc in selected), [doc["id"] for doc in selected]


def remember_user_prompt(state: AgentWorkflowState) -> dict:
    """把這一輪使用者問題寫入 conversation_memory。"""

    question = state["question"]
    return {
        "conversation_memory": [f"User: {question}"],
        "retry_count": 0,
        "quality_passed": False,
        "critique": "",
        "draft_answer": "",
        "final_answer": "",
    }


def retrieve_context(state: AgentWorkflowState) -> dict:
    """搜尋與問題相關的知識片段。

    use_embeddings=True 時會嘗試使用 HuggingFaceEmbeddings。
    如果沒有安裝套件或模型不可用，會自動退回 keyword retriever。
    """

    question = state["question"]
    use_embeddings = state.get("use_embeddings", False)

    if use_embeddings:
        try:
            context, sources = embedding_retrieve(question)
            return {"retrieved_context": context, "sources": sources}
        except Exception as exc:  # pragma: no cover - depends on local optional packages.
            context, sources = keyword_retrieve(question)
            return {
                "retrieved_context": (
                    f"{context}\n\n"
                    f"[embedding fallback] HuggingFaceEmbeddings unavailable: {exc}"
                ),
                "sources": sources,
            }

    context, sources = keyword_retrieve(question)
    return {"retrieved_context": context, "sources": sources}


def call_groq_llm(state: AgentWorkflowState) -> str:
    """使用 ChatGroq 產生草稿。

    需要：
    1. 安裝 langchain-groq。
    2. 環境變數 GROQ_API_KEY。
    """

    from langchain_core.messages.human import HumanMessage
    from langchain_groq import ChatGroq

    model = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        max_retries=2,
    )

    memory = "\n".join(state.get("conversation_memory", [])[-6:])
    critique = state.get("critique", "")
    prompt = f"""
你是總經與跨資產分析 agent。請根據檢索資料、對話記憶與 reviewer 意見回答。

使用者問題：
{state["question"]}

檢索資料：
{state["retrieved_context"]}

最近對話記憶：
{memory}

Reviewer 意見：
{critique or "目前沒有。"}

請輸出包含：結論、證據、風險、下一步觀察。
""".strip()

    response = model.invoke([HumanMessage(content=prompt)])
    return response.content


def rule_based_draft(state: AgentWorkflowState) -> str:
    """沒有 LLM 或 API key 時使用的 deterministic fallback。"""

    retry_count = state.get("retry_count", 0)
    context = state.get("retrieved_context", "")
    memory = "\n".join(state.get("conversation_memory", [])[-4:])

    if retry_count == 0:
        return (
            "初稿：美元、股市與黃金需要一起看。"
            "目前先給方向性結論，但這版可能缺少完整風險與下一步觀察。\n\n"
            f"檢索內容：{context}\n\n"
            f"對話記憶：{memory}"
        )

    return (
        "修正版：跨資產結論是美元仍受利差支撐，但若美國數據轉弱或降息預期升溫，"
        "美元可能回落；黃金受實質利率壓抑，但央行買盤與避險需求提供支撐；"
        "股價指數在 VIX 偏低時仍可維持風險偏好，但若市場廣度過窄，"
        "行情會更依賴大型科技股。\n\n"
        "證據：檢索資料指出實質利率會影響黃金，美元受利差與成長相對優勢支撐，"
        "股市需要觀察 VIX 與市場廣度。\n\n"
        "風險：通膨重新升溫、實質利率上行、美元突然轉弱、"
        "股市領漲過度集中。\n\n"
        "下一步觀察：美國 CPI、Fed 利率路徑、DXY、USD/JPY、VIX、"
        "S&P 500 市場廣度與黃金 ETF 資金流。\n\n"
        f"延續記憶：{memory}"
    )


def draft_answer(state: AgentWorkflowState) -> dict:
    """產生回答草稿。

    use_llm=True 且 GROQ_API_KEY 存在時會嘗試呼叫 ChatGroq。
    其他情況使用 rule_based_draft，讓測試不依賴外部服務。
    """

    use_llm = state.get("use_llm", False)
    has_key = bool(os.getenv("GROQ_API_KEY"))

    if use_llm and has_key:
        try:
            answer = call_groq_llm(state)
        except Exception as exc:  # pragma: no cover - depends on external API.
            answer = f"{rule_based_draft(state)}\n\n[LLM fallback] ChatGroq unavailable: {exc}"
    else:
        answer = rule_based_draft(state)

    return {
        "draft_answer": answer,
        "retry_count": state.get("retry_count", 0) + 1,
    }


def reviewer_agent(state: AgentWorkflowState) -> dict:
    """審查草稿是否足夠完整。

    reviewer 的結果會寫回 state，route_after_review 會依照這些欄位決定是否 loop。
    """

    answer = state.get("draft_answer", "")
    current_draft = answer.split("對話記憶：", 1)[0]
    required_terms = ["證據：", "風險：", "下一步觀察：", "美元", "黃金", "股"]
    missing_terms = [term for term in required_terms if term not in current_draft]

    if missing_terms:
        return {
            "quality_passed": False,
            "critique": f"缺少必要元素：{', '.join(missing_terms)}。請補齊後重寫。",
        }

    return {
        "quality_passed": True,
        "critique": "草稿包含結論、證據、風險與下一步觀察，可以輸出。",
    }


def route_after_review(state: AgentWorkflowState) -> Literal["revise", "finish"]:
    """根據 state 決定繼續 loop 或結束。"""

    if state.get("quality_passed", False):
        return "finish"

    if state.get("retry_count", 0) >= state.get("max_retries", 3):
        return "finish"

    return "revise"


def save_memory_and_finish(state: AgentWorkflowState) -> dict:
    """把最終回答寫入記憶，並輸出 final_answer。"""

    final_answer = (
        f"{state.get('draft_answer', '')}\n\n"
        f"Reviewer: {state.get('critique', '')}\n"
        f"Retry count: {state.get('retry_count', 0)}"
    )
    return {
        "final_answer": final_answer,
        "conversation_memory": [f"Assistant: {final_answer}"],
    }


def build_graph():
    """建立具備記憶、搜尋、推理、審查與 loop 的 LangGraph workflow。"""

    builder = StateGraph(AgentWorkflowState)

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

    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)


def run_turn(graph, thread_id: str, question: str) -> AgentWorkflowState:
    """用同一個 thread_id 執行多輪 prompt，示範 state 會被 checkpointer 保存。"""

    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(
        {
            "question": question,
            "max_retries": 3,
            "use_llm": False,
            "use_embeddings": False,
        },
        config=config,
    )


def main() -> None:
    graph = build_graph()
    thread_id = "demo-user-zero60611"

    first = run_turn(
        graph,
        thread_id,
        "請分析目前貴金屬、外匯與股價指數的跨資產情境。",
    )
    print("=== 第一輪 ===")
    print(first["final_answer"])

    second = run_turn(
        graph,
        thread_id,
        "延續上一輪，如果美元開始轉弱，貴金屬和股價指數可能怎麼反應？",
    )
    print("\n=== 第二輪，同一個 thread_id，會帶到前一輪記憶 ===")
    print(second["final_answer"])
    print("\n=== conversation_memory ===")
    for item in second.get("conversation_memory", []):
        print(f"- {item[:160]}")


if __name__ == "__main__":
    main()
