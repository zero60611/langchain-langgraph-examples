from __future__ import annotations

from typing import Annotated, Literal, TypedDict

try:
    from langgraph.graph import END, START, StateGraph
except ImportError as exc:  # pragma: no cover - used only before dependencies are installed.
    raise SystemExit(
        "Missing dependency: langgraph. Install with `pip install -r requirements.txt`."
    ) from exc


def merge_dict(left: dict[str, dict], right: dict[str, dict]) -> dict[str, dict]:
    """合併 market_data 用的 reducer。

    LangGraph 預設會用新值覆蓋舊值。這裡希望不同 node 查到的資料
    都能累積在同一個 market_data dict 裡，所以用 reducer 做 shallow merge。
    """
    return {**left, **right}


class AnalystView(TypedDict):
    """單一 analyst agent 的標準輸出格式。"""

    signal: Literal["bullish", "bearish", "neutral"]
    confidence: float
    thesis: str
    risks: list[str]
    evidence: list[str]


class EconomicState(TypedDict):
    """整個 graph 共享的狀態。

    每個 node 都會讀取這份 state，並回傳自己要新增或更新的欄位。
    LangGraph 會把 node 回傳的 partial update 合併回 state。
    """

    question: str
    macro_context: str
    market_data: Annotated[dict[str, dict], merge_dict]
    metals_view: AnalystView
    fx_view: AnalystView
    equity_view: AnalystView
    final_report: str


def market_data_search(topic: Literal["macro", "metals", "fx", "equities"]) -> dict:
    """假的市場資料查詢工具。

    這裡先用固定資料，讓範例可以不用 API key、不用網路也能執行。
    實務上可以把這個 function 換成 FRED、Yahoo Finance、Bloomberg、
    Refinitiv、向量資料庫、搜尋 API 或公司內部資料庫。
    """
    mock_data = {
        "macro": {
            "us_10y_yield": "4.28%",
            "us_real_yield": "1.86%",
            "cpi_yoy": "3.1%",
            "fed_tone": "higher for longer, but data dependent",
            "growth": "services resilient, manufacturing soft",
        },
        "metals": {
            "gold_spot": 2368.4,
            "silver_spot": 30.2,
            "gold_etf_flows": "2-week inflow streak",
            "central_bank_buying": "firm",
            "real_yield_pressure": "moderate headwind",
        },
        "fx": {
            "dxy": 105.3,
            "eurusd": 1.073,
            "usdjpy": 157.8,
            "rate_differential": "USD still advantaged",
            "intervention_risk": "elevated for JPY weakness",
        },
        "equities": {
            "spx": 5485,
            "nasdaq_100": 19720,
            "vix": 13.9,
            "earnings_revision": "slightly positive",
            "breadth": "narrow leadership, mega-cap tech dominant",
        },
    }
    return mock_data[topic]


def gather_macro_context(state: EconomicState) -> dict:
    """第一個 node：取得所有 analyst 都會用到的總體背景。"""

    data = market_data_search("macro")
    context = (
        f"US 10Y yield {data['us_10y_yield']}, real yield {data['us_real_yield']}, "
        f"CPI YoY {data['cpi_yoy']}. Fed tone is {data['fed_tone']}; "
        f"growth backdrop: {data['growth']}."
    )
    return {
        "macro_context": context,
        "market_data": {"macro": data},
    }


def precious_metals_analyst(state: EconomicState) -> dict:
    """貴金屬 analyst node。

    這個 node 示範兩件事：
    1. 讀取前一個 node 放進 state 的 macro 資料。
    2. 查自己的 metals 資料，產生 metals_view 後寫回 state。
    """

    data = market_data_search("metals")
    macro = state["market_data"]["macro"]

    # 範例先用簡單規則模擬分析邏輯：
    # 實質利率低於 2% 且央行買盤強，對黃金偏多。
    real_yield = float(macro["us_real_yield"].rstrip("%"))
    signal: Literal["bullish", "bearish", "neutral"] = "neutral"
    if data["central_bank_buying"] == "firm" and real_yield < 2.0:
        signal = "bullish"
    elif real_yield > 2.25:
        signal = "bearish"

    # 每個 analyst 都回傳相同格式，方便 supervisor 後續整合。
    view: AnalystView = {
        "signal": signal,
        "confidence": 0.68,
        "thesis": (
            "Gold is supported by central-bank demand and ETF inflows, while "
            "positive real yields cap upside. Silver has higher beta if global "
            "growth expectations improve."
        ),
        "risks": [
            "A sharp rise in real yields can pressure gold.",
            "A stronger USD can offset safe-haven demand.",
        ],
        "evidence": [
            f"Gold spot: {data['gold_spot']}",
            f"Silver spot: {data['silver_spot']}",
            f"Gold ETF flows: {data['gold_etf_flows']}",
            f"US real yield: {macro['us_real_yield']}",
        ],
    }
    return {"market_data": {"metals": data}, "metals_view": view}


def fx_analyst(state: EconomicState) -> dict:
    """外匯 analyst node：分析美元、主要匯率與干預風險。"""

    data = market_data_search("fx")
    macro = state["market_data"]["macro"]

    # 利差仍支持美元，所以基礎訊號偏多；但若日圓干預風險高，
    # 就降低信心分數，表示 trade 不夠乾淨。
    signal: Literal["bullish", "bearish", "neutral"] = "bullish"
    if data["intervention_risk"].startswith("elevated"):
        confidence = 0.57
    else:
        confidence = 0.7

    view: AnalystView = {
        "signal": signal,
        "confidence": confidence,
        "thesis": (
            "The dollar remains supported by rate differentials and a resilient "
            "US growth profile. USD/JPY upside is less clean because intervention "
            "risk rises as yen weakness extends."
        ),
        "risks": [
            "Softer US inflation could pull yields and the dollar lower.",
            "Japanese intervention could trigger abrupt USD/JPY downside.",
        ],
        "evidence": [
            f"DXY: {data['dxy']}",
            f"EUR/USD: {data['eurusd']}",
            f"USD/JPY: {data['usdjpy']}",
            f"Fed tone: {macro['fed_tone']}",
        ],
    }
    return {"market_data": {"fx": data}, "fx_view": view}


def equity_index_analyst(state: EconomicState) -> dict:
    """股價指數 analyst node：分析股市趨勢、波動率與市場廣度。"""

    data = market_data_search("equities")

    # VIX 低、盈餘修正略正，所以基礎訊號偏多；
    # 但市場廣度狹窄代表行情依賴少數大型科技股，因此降低信心。
    signal: Literal["bullish", "bearish", "neutral"] = "bullish"
    if data["breadth"].startswith("narrow"):
        confidence = 0.61
    else:
        confidence = 0.72

    view: AnalystView = {
        "signal": signal,
        "confidence": confidence,
        "thesis": (
            "Equity indices keep a constructive trend because volatility is low "
            "and earnings revisions are slightly positive. The main weakness is "
            "narrow breadth, so index strength depends heavily on mega-cap tech."
        ),
        "risks": [
            "Crowded leadership can unwind quickly if AI or mega-cap expectations fade.",
            "Higher yields could pressure long-duration growth equities.",
        ],
        "evidence": [
            f"S&P 500: {data['spx']}",
            f"Nasdaq 100: {data['nasdaq_100']}",
            f"VIX: {data['vix']}",
            f"Breadth: {data['breadth']}",
        ],
    }
    return {"market_data": {"equities": data}, "equity_view": view}


def portfolio_supervisor(state: EconomicState) -> dict:
    """Supervisor node：讀取三個 analyst 的結果，產生最後報告。

    這個 node 不再查資料，而是把前面 node 累積在 state 裡的分析結果
    組合成跨資產觀點。實務上這裡也可以換成 LLM 來做綜合判斷。
    """

    metals = state["metals_view"]
    fx = state["fx_view"]
    equities = state["equity_view"]

    report = f"""
Question:
{state["question"]}

Macro context:
{state["macro_context"]}

Cross-asset conclusion:
- Precious metals: {metals["signal"]} confidence={metals["confidence"]:.0%}
  Thesis: {metals["thesis"]}
- FX / USD: {fx["signal"]} confidence={fx["confidence"]:.0%}
  Thesis: {fx["thesis"]}
- Equity indices: {equities["signal"]} confidence={equities["confidence"]:.0%}
  Thesis: {equities["thesis"]}

Supervisor synthesis:
The base case is a pro-risk but USD-supported environment: equities can keep
grinding higher while the dollar remains firm. Gold can still work as a hedge,
but it is less explosive while real yields stay positive. The most important
tension is that USD strength and higher yields can eventually challenge both
precious metals and equity duration trades.

Watch list:
1. US inflation surprises and real-yield direction.
2. USD/JPY intervention risk.
3. Equity market breadth beyond mega-cap technology.
""".strip()
    return {"final_report": report}


def build_graph():
    """建立並編譯 LangGraph。

    add_node 定義有哪些節點。
    add_edge 定義節點執行順序。
    compile 會把 builder 轉成可執行的 graph。
    """

    builder = StateGraph(EconomicState)

    # 註冊 node 名稱與對應的 Python function。
    builder.add_node("gather_macro_context", gather_macro_context)
    builder.add_node("precious_metals_analyst", precious_metals_analyst)
    builder.add_node("fx_analyst", fx_analyst)
    builder.add_node("equity_index_analyst", equity_index_analyst)
    builder.add_node("portfolio_supervisor", portfolio_supervisor)

    # 定義 graph 執行順序。
    # START 和 END 是 LangGraph 提供的特殊節點。
    builder.add_edge(START, "gather_macro_context")
    builder.add_edge("gather_macro_context", "precious_metals_analyst")
    builder.add_edge("precious_metals_analyst", "fx_analyst")
    builder.add_edge("fx_analyst", "equity_index_analyst")
    builder.add_edge("equity_index_analyst", "portfolio_supervisor")
    builder.add_edge("portfolio_supervisor", END)

    return builder.compile()


def main() -> None:
    graph = build_graph()

    # invoke 的輸入就是初始 state。
    # 後續每個 node 會依序把自己的結果合併進這份 state。
    result = graph.invoke(
        {
            "question": (
                "在目前利率偏高、美元偏強但股市仍創高的環境下，"
                "如何看貴金屬、外匯與股價指數？"
            ),
            "macro_context": "",
            "market_data": {},
            "final_report": "",
        }
    )
    print(result["final_report"])


if __name__ == "__main__":
    main()
