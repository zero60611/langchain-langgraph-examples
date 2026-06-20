from __future__ import annotations

from typing import Literal, TypedDict

try:
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:  # pragma: no cover - used only before dependencies are installed.
    raise SystemExit(
        "Missing dependency: langgraph. Install with `pip install -r requirements.txt`."
    ) from exc


class LoopState(TypedDict):
    """這個 state 專門示範 loop 需要記錄哪些資訊。"""

    question: str
    draft_report: str
    critique: str
    retry_count: int
    max_retries: int
    quality_passed: bool


def analyst_team(state: LoopState) -> dict:
    """分析團隊 node。

    實務上這裡可以再拆成三個 analyst agent：
    貴金屬、外匯、股價指數。為了聚焦 loop 機制，這裡先用一個 node
    模擬「多 agent 討論後產生一版 draft」。
    """

    retry_count = state["retry_count"]

    if retry_count == 0:
        draft = (
            "第一版報告：股市偏多、美元偏強、黃金偏多。"
            "但這版缺少風險、證據與跨資產矛盾說明。"
        )
    else:
        draft = (
            "修正版報告：股市仍偏多，因 VIX 低且盈餘修正略正；"
            "美元因利差仍偏強，但 USD/JPY 有干預風險；"
            "黃金受央行買盤支撐，但實質利率偏高會壓抑上行空間。"
            "主要風險是美國通膨重新升溫、實質利率上行、"
            "以及股市漲勢過度集中在大型科技股。"
        )

    return {
        "draft_report": draft,
        "retry_count": retry_count + 1,
    }


def reviewer_agent(state: LoopState) -> dict:
    """審查 agent node。

    這個 node 讀取 draft_report，判斷品質是否足夠。
    判斷結果寫回 state，後面的 conditional edge 會根據它決定要不要 loop。
    """

    report = state["draft_report"]

    required_terms = ["風險", "實質利率", "美元", "股市"]
    missing_terms = [term for term in required_terms if term not in report]

    if missing_terms:
        return {
            "quality_passed": False,
            "critique": f"報告缺少必要元素：{', '.join(missing_terms)}",
        }

    return {
        "quality_passed": True,
        "critique": "報告已包含風險、實質利率、美元與股市觀點，可以結束。",
    }


def route_after_review(state: LoopState) -> Literal["revise", "finish"]:
    """Conditional edge 使用的 routing function。

    回傳值不是 node 的輸出，而是告訴 LangGraph 下一步要走哪條 edge。
    """

    if state["quality_passed"]:
        return "finish"

    if state["retry_count"] >= state["max_retries"]:
        return "finish"

    return "revise"


def final_writer(state: LoopState) -> dict:
    """最後輸出 node：把 reviewer 的意見附在報告後面。"""

    return {
        "draft_report": (
            f"{state['draft_report']}\n\n"
            f"審查結果：{state['critique']}\n"
            f"總共嘗試次數：{state['retry_count']}"
        )
    }


def build_graph():
    """建立一個會 loop 的 LangGraph。

    流程：
    START -> analyst_team -> reviewer_agent
      -> 如果品質不過且還沒超過 max_retries，回到 analyst_team
      -> 如果品質通過或達到 max_retries，進入 final_writer -> END
    """

    builder = StateGraph(LoopState)

    builder.add_node("analyst_team", analyst_team)
    builder.add_node("reviewer_agent", reviewer_agent)
    builder.add_node("final_writer", final_writer)

    builder.add_edge(START, "analyst_team")
    builder.add_edge("analyst_team", "reviewer_agent")

    builder.add_conditional_edges(
        "reviewer_agent",
        route_after_review,
        {
            "revise": "analyst_team",
            "finish": "final_writer",
        },
    )

    builder.add_edge("final_writer", END)

    return builder.compile()


def main() -> None:
    graph = build_graph()
    result = graph.invoke(
        {
            "question": "請分析目前貴金屬、外匯與股價指數的跨資產情境。",
            "draft_report": "",
            "critique": "",
            "retry_count": 0,
            "max_retries": 3,
            "quality_passed": False,
        }
    )
    print(result["draft_report"])


if __name__ == "__main__":
    main()
