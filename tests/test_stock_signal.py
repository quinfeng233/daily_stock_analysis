"""技术面体检模块的回归测试（不联网、不依赖 pandas）。"""

import math

import pytest

from src.stock_signal import analyze, build_signal_table, js_round, SignalRow


def _bars(n=120):
    bars = []
    price = 3.0
    for i in range(n):
        price = price * (1 + 0.02 * math.sin(i / 7.0) + 0.0003)
        high = price * 1.006
        low = price * 0.994
        bars.append(
            {
                "t": f"2025-01-{i % 28 + 1:02d}",
                "o": round(price * 0.999, 4),
                "h": round(high, 4),
                "l": round(low, 4),
                "c": round(price, 4),
                "v": 100000 + (i % 9) * 5000,
            }
        )
    return bars


def test_js_round_matches_javascript_half_up():
    assert js_round(-0.25, 1) == -0.2
    assert js_round(0.25, 1) == 0.3
    assert js_round(0.15, 1) == 0.2


def test_analyze_returns_bounded_score_and_known_verdict():
    reading = analyze(_bars())
    assert -10 <= reading["score"] <= 10
    assert reading["verdict"] in {"strong-buy", "buy", "hold", "sell", "strong-sell"}
    assert reading["indicators"]["ma20"] is not None
    assert reading["stats"]["buy"]["count"] >= 0


def test_kdj_rules_flag_only_adds_kdj_events():
    """原版因少传 eps，KDJ 金叉/死叉永远不会触发；开关只在这一点上生效。"""
    bars = _bars()
    fixed = analyze(bars, kdj_rules=True)
    upstream = analyze(bars, kdj_rules=False)
    assert fixed["events"] >= upstream["events"]


def test_analyze_rejects_empty_series():
    with pytest.raises(ValueError):
        analyze([])


def test_table_renders_error_row_and_happy_row():
    rows = [
        SignalRow(code="510880", name="红利ETF", price=3.395, score=-3.7, verdict="卖出信号", ma20=3.4, ma60=3.4),
        SignalRow(code="512890", name="512890", error="取数失败"),
    ]
    text = build_signal_table(rows)
    assert "技术面体检" in text
    assert "红利ETF(510880)" in text
    assert "取数失败" in text
    assert text.count("|") >= 3
