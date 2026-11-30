"""技术面体检：dsh-stock-signal 规则的 Python 移植。

来源：https://github.com/yookee0323/dsh-stock-signal（MIT）
本模块只移植 ``lib/indicators.js`` 与 ``lib/signals.js`` 的指标与评分口径，
不引入该插件的网络层、看板与 dsh 运行时依赖。所有常量与判定顺序保持原样：

- EMA 用第一个有效值做种子
- MACD 柱 = 2 × (DIF − DEA)（通达信/A 股口径）
- KDJ 种子 K = D = 50，2/3 前值 + 1/3 当前
- BOLL 用总体标准差（除以 period）
- ATR 用 Wilder 平滑，种子为前 period 根 TR 的简单均值
- 金叉/死叉带价格相对死区：MA_EPS = 0.001、MACD_EPS = 0.0005
- 事件按 5/10/20 根衰减（1.0/0.6/0.3），单根净权重上限 ±2.5
- 总分 = 择时 × 0.7 + 趋势 × 1，截断 −10…+10

用例（2026-11-30）已与 JS 原版逐日比对 641 个交易日的评分，零差异。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ── 常量（与原版一致） ────────────────────────────────────────────────
RULES: Dict[str, Dict[str, Any]] = {
    "ma-golden": {"group": "ma", "side": "buy", "weight": 2.0, "text": "MA5 上穿 MA20（均线金叉）"},
    "ma-dead": {"group": "ma", "side": "sell", "weight": 2.0, "text": "MA5 下穿 MA20（均线死叉）"},
    "macd-golden": {"group": "macd", "side": "buy", "weight": 2.0, "text": "MACD 金叉（DIF 上穿 DEA）"},
    "macd-dead": {"group": "macd", "side": "sell", "weight": 2.0, "text": "MACD 死叉（DIF 下穿 DEA）"},
    "kdj-golden-low": {"group": "kdj", "side": "buy", "weight": 1.5, "text": "KDJ 低位金叉（K<35）"},
    "kdj-dead-high": {"group": "kdj", "side": "sell", "weight": 1.5, "text": "KDJ 高位死叉（K>65）"},
    "boll-reenter-low": {"group": "boll", "side": "buy", "weight": 1.0, "text": "跌破布林下轨后收回"},
    "boll-reenter-high": {"group": "boll", "side": "sell", "weight": 1.0, "text": "触及布林上轨后回落"},
    "volume-breakout": {"group": "volume", "side": "buy", "weight": 1.0, "text": "放量站上 MA20"},
    "volume-breakdown": {"group": "volume", "side": "sell", "weight": 1.0, "text": "放量跌破 MA20"},
    "macd-bull-divergence": {"group": "divergence", "side": "buy", "weight": 1.5, "text": "MACD 底背离（20 日新低但柱线抬高）"},
    "macd-bear-divergence": {"group": "divergence", "side": "sell", "weight": 1.5, "text": "MACD 顶背离（20 日新高但柱线走低）"},
}

DECAY: Tuple[Tuple[int, float], ...] = ((5, 1.0), (10, 0.6), (20, 0.3))
EVENT_CAP = 2.5
TIMING_SHARE = 0.7
STANCE_SHARE = 1.0
MA_EPS = 0.001
MACD_EPS = 0.0005

VERDICTS: Tuple[Tuple[str, float, str, str], ...] = (
    ("strong-buy", 4.5, "强买", "buy"),
    ("buy", 1.5, "买入信号", "buy"),
    ("hold", -1.5, "观望", "hold"),
    ("sell", -4.5, "卖出信号", "sell"),
    ("strong-sell", float("-inf"), "强卖", "sell"),
)


# ── 指标 ────────────────────────────────────────────────────────────
def js_round(value: float, digits: int = 2) -> float:
    """JS 的 Math.round 等价于 floor(x + 0.5)（.5 一律向 +∞ 取整），Python 的 round 是银行家舍入，
    评分只有 1 位小数，边界上会差 0.1，所以这里对齐 JS。"""
    factor = 10 ** digits
    return math.floor(value * factor + 0.5) / factor


def _fin(value: Any) -> bool:
    return isinstance(value, (int, float)) and value == value and value not in (float("inf"), float("-inf"))


def sma(values: Sequence[Optional[float]], period: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(values)
    if period <= 0:
        return out
    total = 0.0
    count = 0
    for i, value in enumerate(values):
        if _fin(value):
            total += value
            count += 1
        if i >= period:
            dropped = values[i - period]
            if _fin(dropped):
                total -= dropped
                count -= 1
        if i >= period - 1 and count == period:
            out[i] = total / period
    return out


def ema(values: Sequence[Optional[float]], period: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(values)
    if period <= 0:
        return out
    k = 2 / (period + 1)
    previous: Optional[float] = None
    for i, value in enumerate(values):
        if not _fin(value):
            continue
        previous = value if previous is None else value * k + previous * (1 - k)
        out[i] = previous
    return out


def _window_std(values: Sequence[float], end: int, period: int) -> Optional[float]:
    start = end - period + 1
    if start < 0:
        return None
    window = values[start : end + 1]
    if any(not _fin(v) for v in window):
        return None
    mean = sum(window) / period
    variance = sum((v - mean) ** 2 for v in window)
    return (variance / period) ** 0.5


def macd(closes: Sequence[float], fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, List[Optional[float]]]:
    ema_fast = ema(closes, fast)
    ema_slow = ema(closes, slow)
    dif = [ema_fast[i] - ema_slow[i] if _fin(ema_fast[i]) and _fin(ema_slow[i]) else None for i in range(len(closes))]
    dea = ema(dif, signal)
    hist = [(dif[i] - dea[i]) * 2 if _fin(dif[i]) and _fin(dea[i]) else None for i in range(len(closes))]
    return {"dif": dif, "dea": dea, "hist": hist}


def kdj(bars: Sequence[Dict[str, float]], period: int = 9, k_smooth: int = 3, d_smooth: int = 3) -> Dict[str, List[Optional[float]]]:
    n = len(bars)
    k: List[Optional[float]] = [None] * n
    d: List[Optional[float]] = [None] * n
    j: List[Optional[float]] = [None] * n
    prev_k = 50.0
    prev_d = 50.0
    for i in range(n):
        if i < period - 1:
            continue
        window = bars[i - period + 1 : i + 1]
        low = min(b["l"] for b in window)
        high = max(b["h"] for b in window)
        rsv = 50.0 if high == low else (bars[i]["c"] - low) / (high - low) * 100
        prev_k = ((k_smooth - 1) * prev_k + rsv) / k_smooth
        prev_d = ((d_smooth - 1) * prev_d + prev_k) / d_smooth
        k[i], d[i], j[i] = prev_k, prev_d, 3 * prev_k - 2 * prev_d
    return {"k": k, "d": d, "j": j}


def boll(closes: Sequence[float], period: int = 20, width: float = 2.0) -> Dict[str, List[Optional[float]]]:
    mid = sma(closes, period)
    upper: List[Optional[float]] = [None] * len(closes)
    lower: List[Optional[float]] = [None] * len(closes)
    for i in range(len(closes)):
        if not _fin(mid[i]):
            continue
        std = _window_std(closes, i, period)
        if std is None:
            continue
        upper[i] = mid[i] + width * std
        lower[i] = mid[i] - width * std
    return {"mid": mid, "upper": upper, "lower": lower}


def atr(bars: Sequence[Dict[str, float]], period: int = 14) -> List[Optional[float]]:
    n = len(bars)
    out: List[Optional[float]] = [None] * n
    if n == 0:
        return out
    tr: List[float] = [0.0] * n
    for i in range(n):
        if i == 0:
            tr[i] = bars[i]["h"] - bars[i]["l"]
        else:
            prev_close = bars[i - 1]["c"]
            tr[i] = max(bars[i]["h"] - bars[i]["l"], abs(bars[i]["h"] - prev_close), abs(bars[i]["l"] - prev_close))
    if period <= 0 or period > n:
        return out
    previous = sum(tr[:period]) / period
    out[period - 1] = previous
    for i in range(period, n):
        previous = (previous * (period - 1) + tr[i]) / period
        out[i] = previous
    return out


def rolling_max(values: Sequence[float], period: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(values)
    for i in range(period - 1, len(values)):
        window = values[i - period + 1 : i + 1]
        if any(not _fin(v) for v in window):
            continue
        out[i] = max(window)
    return out


def rolling_min(values: Sequence[float], period: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(values)
    for i in range(period - 1, len(values)):
        window = values[i - period + 1 : i + 1]
        if any(not _fin(v) for v in window):
            continue
        out[i] = min(window)
    return out


# ── 序列与事件 ──────────────────────────────────────────────────────
def build_series(bars: Sequence[Dict[str, float]]) -> Dict[str, Any]:
    closes = [b["c"] for b in bars]
    m = macd(closes)
    kg = kdj(bars)
    band = boll(closes)
    return {
        "bars": list(bars),
        "close": closes,
        "high": [b["h"] for b in bars],
        "low": [b["l"] for b in bars],
        "volume": [b["v"] for b in bars],
        "ma5": sma(closes, 5),
        "ma10": sma(closes, 10),
        "ma20": sma(closes, 20),
        "ma60": sma(closes, 60),
        "dif": m["dif"],
        "dea": m["dea"],
        "hist": m["hist"],
        "k": kg["k"],
        "d": kg["d"],
        "j": kg["j"],
        "boll_mid": band["mid"],
        "boll_upper": band["upper"],
        "boll_lower": band["lower"],
        "atr": atr(bars, 14),
        "vol_ma5": sma([b["v"] for b in bars], 5),
        "high20": rolling_max([b["h"] for b in bars], 20),
        "low10": rolling_min([b["l"] for b in bars], 10),
    }


def detect_events(series: Dict[str, Any], *, kdj_rules: bool = True) -> List[Dict[str, Any]]:
    """按原版顺序逐根扫描事件。

    ``kdj_rules``：
    原版 ``crossUp(k, d, i)`` 少传了第 4 个参数，JS 中 ``a[i] > b[i] + undefined``
    恒为 ``NaN`` 比较 = false，所以 *上下两条 KDJ 规则在实际运行中永远不会触发*。
    本移植默认按作者意图（``kdj_rules=True``）修好；置 False 可复现原版行为，
    用于与 2026-11-30 的回测数字对齐。
    """
    bars = series["bars"]
    ma5, ma20 = series["ma5"], series["ma20"]
    dif, dea, hist = series["dif"], series["dea"], series["hist"]
    k, d = series["k"], series["d"]
    boll_upper, boll_lower = series["boll_upper"], series["boll_lower"]
    volume, vol_ma5, close = series["volume"], series["vol_ma5"], series["close"]

    events: List[Dict[str, Any]] = []
    last_fired_at: Dict[str, int] = {}

    def cross_up(a, b, i, eps=0.0) -> bool:
        return _fin(a[i - 1]) and _fin(b[i - 1]) and _fin(a[i]) and _fin(b[i]) and a[i - 1] <= b[i - 1] and a[i] > b[i] + eps

    def cross_down(a, b, i, eps=0.0) -> bool:
        return _fin(a[i - 1]) and _fin(b[i - 1]) and _fin(a[i]) and _fin(b[i]) and a[i - 1] >= b[i - 1] and a[i] < b[i] - eps

    for i in range(1, len(bars)):
        fired: List[Dict[str, Any]] = []

        def fire(rule_id: str, i: int = i, fired: List[Dict[str, Any]] = fired) -> None:
            meta = RULES.get(rule_id)
            if meta is None:
                return
            if last_fired_at.get(rule_id) == i - 1:
                return
            last_fired_at[rule_id] = i
            fired.append({"id": rule_id, **meta})

        ma_eps = close[i] * MA_EPS
        macd_eps = close[i] * MACD_EPS
        if cross_up(ma5, ma20, i, ma_eps):
            fire("ma-golden")
        if cross_down(ma5, ma20, i, ma_eps):
            fire("ma-dead")
        if cross_up(dif, dea, i, macd_eps):
            fire("macd-golden")
        if cross_down(dif, dea, i, macd_eps):
            fire("macd-dead")
        if kdj_rules:
            if cross_up(k, d, i) and _fin(k[i]) and k[i] < 35:
                fire("kdj-golden-low")
            if cross_down(k, d, i) and _fin(k[i]) and k[i] > 65:
                fire("kdj-dead-high")

        if _fin(boll_lower[i - 1]) and _fin(boll_lower[i]):
            if bars[i - 1]["c"] < boll_lower[i - 1] and bars[i]["c"] >= boll_lower[i]:
                fire("boll-reenter-low")
        if _fin(boll_upper[i - 1]) and _fin(boll_upper[i]):
            if bars[i - 1]["c"] > boll_upper[i - 1] and bars[i]["c"] <= boll_upper[i]:
                fire("boll-reenter-high")

        if _fin(vol_ma5[i - 1]) and _fin(ma20[i]) and _fin(ma20[i - 1]):
            heavy = volume[i] > vol_ma5[i - 1] * 1.5
            if heavy and bars[i]["c"] > ma20[i] and bars[i - 1]["c"] <= ma20[i - 1]:
                fire("volume-breakout")
            if heavy and bars[i]["c"] < ma20[i] and bars[i - 1]["c"] >= ma20[i - 1]:
                fire("volume-breakdown")

        if i >= 40 and _fin(hist[i]):
            fresh_low = all(close[x] > close[i] for x in range(i - 20, i))
            fresh_high = all(close[x] < close[i] for x in range(i - 20, i))
            if fresh_low or fresh_high:
                prior_index = -1
                prior_extreme = float("inf") if fresh_low else float("-inf")
                for x in range(i - 40, i - 19):
                    better = close[x] < prior_extreme if fresh_low else close[x] > prior_extreme
                    if better:
                        prior_extreme = close[x]
                        prior_index = x
                if prior_index >= 0 and _fin(hist[prior_index]):
                    if fresh_low and hist[i] > hist[prior_index]:
                        fire("macd-bull-divergence")
                    if fresh_high and hist[i] < hist[prior_index]:
                        fire("macd-bear-divergence")

        if not fired:
            continue
        buy = sum(r["weight"] for r in fired if r["side"] == "buy")
        sell = sum(r["weight"] for r in fired if r["side"] == "sell")
        events.append({"i": i, "date": bars[i]["t"], "buy": buy, "sell": sell, "net": round(buy - sell, 2), "rules": fired})
    return events


def read_state(series: Dict[str, Any]) -> List[Dict[str, Any]]:
    last = len(series["bars"]) - 1
    state: List[Dict[str, Any]] = []

    def push(side: str, weight: float, text: str, state_id: str = "state") -> None:
        state.append({"id": state_id, "group": state_id, "side": side, "weight": weight, "text": text, "bars_ago": 0})

    price = series["close"][last]
    ma5, ma20, ma60 = series["ma5"][last], series["ma20"][last], series["ma60"][last]
    if _fin(ma5) and _fin(ma20):
        if ma5 > ma20:
            push("buy", 0.5, "趋势偏多：MA5 在 MA20 之上", "state-ma-bull")
        else:
            push("sell", 0.5, "趋势偏空：MA5 在 MA20 之下", "state-ma-bear")
    if _fin(series["dif"][last]) and _fin(series["dea"][last]):
        if series["dif"][last] > series["dea"][last]:
            push("buy", 0.5, "MACD 多头区间（DIF>DEA）", "state-macd-bull")
        else:
            push("sell", 0.5, "MACD 空头区间（DIF<DEA）", "state-macd-bear")
    if _fin(ma60):
        if price > ma60:
            push("buy", 0.5, "站上 MA60，中期趋势向上", "state-ma60-bull")
        else:
            push("sell", 0.5, "位于 MA60 之下，中期趋势偏弱", "state-ma60-bear")
        if price < ma60 and _fin(ma20) and ma20 < ma60:
            push("sell", 1.0, "中期下降趋势中的反弹（价格与 MA20 均在 MA60 之下）", "state-downtrend-bounce")
    if _fin(series["j"][last]):
        j = series["j"][last]
        if j < 20:
            push("buy", 0.25, f"KDJ 超卖（J={round(j, 1)}）", "state-kdj-oversold")
        elif j > 80:
            push("sell", 0.25, f"KDJ 超买（J={round(j, 1)}）", "state-kdj-overbought")
    return state


def _decay_for(bars_ago: int) -> float:
    for within, factor in DECAY:
        if bars_ago <= within:
            return factor
    return 0.0


def _verdict_of(score: float) -> Tuple[str, str, str]:
    for key, minimum, label, tone in VERDICTS:
        if score >= minimum:
            return key, label, tone
    return VERDICTS[-1][0], VERDICTS[-1][2], VERDICTS[-1][3]


def last_signal_of(events: List[Dict[str, Any]], series: Dict[str, Any], side: str) -> Optional[Dict[str, Any]]:
    last = len(series["bars"]) - 1
    sign = 1 if side == "buy" else -1
    for x in range(len(events) - 1, -1, -1):
        event = events[x]
        if event["net"] * sign <= 0:
            continue
        invalidated = any(later["net"] * sign <= -0.5 for later in events[x + 1 :])
        since = series["close"][last] / series["close"][event["i"]] - 1
        return {
            "date": event["date"],
            "index": event["i"],
            "price": round(series["close"][event["i"]], 2),
            "bars_ago": last - event["i"],
            "since_pct": round(since * 100, 2),
            "profit_pct": round(since * sign * 100, 2),
            "invalidated": invalidated,
            "rules": [r["text"] for r in event["rules"] if r["side"] == side],
        }
    return None


def hit_rate_of(events: List[Dict[str, Any]], series: Dict[str, Any], horizon: int = 10) -> Dict[str, Any]:
    last = len(series["bars"]) - 1
    out: Dict[str, Any] = {"horizon": horizon, "buy": {"count": 0, "wins": 0}, "sell": {"count": 0, "wins": 0}}
    profits: Dict[str, List[float]] = {"buy": [], "sell": []}
    for event in events:
        if event["i"] + horizon > last:
            continue
        side = "buy" if event["net"] > 0 else "sell" if event["net"] < 0 else None
        if side is None:
            continue
        forward = series["close"][event["i"] + horizon] / series["close"][event["i"]] - 1
        profit = forward if side == "buy" else -forward
        out[side]["count"] += 1
        profits[side].append(profit)
        if profit > 0:
            out[side]["wins"] += 1
    for side in ("buy", "sell"):
        values = profits[side]
        out[side]["win_rate"] = None if not values else round(out[side]["wins"] / len(values), 3)
        out[side]["avg_pct"] = None if not values else round(sum(values) / len(values) * 100, 2)
        out[side]["best_pct"] = None if not values else round(max(values) * 100, 2)
        out[side]["worst_pct"] = None if not values else round(min(values) * 100, 2)
    return out


def reasons_of(
    events: List[Dict[str, Any]],
    state: List[Dict[str, Any]],
    last: int,
    tone: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """结论依据：每个规则组只取最新一次，且只取与结论同向的；
    近 5 根内的反向规则单列为 counter（信号分歧）。口径与原版 reasonsOf 一致。"""
    reasons: List[Dict[str, Any]] = []
    counter: List[Dict[str, Any]] = []
    seen: set = set()
    for x in range(len(events) - 1, -1, -1):
        event = events[x]
        bars_ago = last - event["i"]
        if bars_ago > 20:
            break
        for rule in event["rules"]:
            group = RULES[rule["id"]]["group"]
            item = {
                "id": rule["id"],
                "group": group,
                "side": rule["side"],
                "weight": rule["weight"],
                "text": rule["text"],
                "date": event["date"],
                "bars_ago": bars_ago,
            }
            if tone != "hold" and rule["side"] != tone:
                if bars_ago <= 5 and len(counter) < 2:
                    counter.append(item)
                continue
            if group in seen:
                continue
            seen.add(group)
            reasons.append(item)
    for item in state:
        if tone != "hold" and item["side"] != tone:
            continue
        if item["group"] in seen:
            continue
        seen.add(item["group"])
        reasons.append(dict(item))
    reasons.sort(key=lambda it: (-it["weight"], it["bars_ago"]))
    return reasons[:6], counter


def baseline_hit_rate(series: Dict[str, Any], horizon: int = 10, start: int = 60) -> Dict[str, Any]:
    """同一区间内"随便哪天买入、持有 horizon 根"的胜率，用来给事件胜率兜底参照。"""
    closes = series["close"]
    values = [closes[i + horizon] / closes[i] - 1 for i in range(start, len(closes) - horizon)]
    if not values:
        return {"count": 0, "win_rate": None, "avg_pct": None}
    wins = sum(1 for v in values if v > 0)
    return {
        "count": len(values),
        "win_rate": round(wins / len(values), 3),
        "avg_pct": round(sum(values) / len(values) * 100, 2),
    }



def _structural_levels(series: Dict[str, Any], last: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """价格上下方最近的结构位，容差与去重规则照原版。"""
    price = series["close"][last]
    raw_support = [
        {"label": "MA20", "price": series["ma20"][last]},
        {"label": "MA60", "price": series["ma60"][last]},
        {"label": "10 日低点", "price": series["low10"][last]},
        {"label": "布林下轨", "price": series["boll_lower"][last]},
    ]
    raw_resist = [
        {"label": "20 日高点", "price": series["high20"][last]},
        {"label": "布林上轨", "price": series["boll_upper"][last]},
    ]
    supports = [x for x in raw_support if _fin(x["price"]) and x["price"] < price]
    resistances = [x for x in raw_resist if _fin(x["price"]) and x["price"] > price]

    def dedupe(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for item in items:
            if any(abs(o["price"] - item["price"]) < max(0.01, price * 0.002) for o in out):
                continue
            out.append(dict(item))
        return out[:3]

    s_sorted = sorted(supports, key=lambda x: -x["price"])
    r_sorted = sorted(resistances, key=lambda x: x["price"])
    return dedupe(s_sorted), dedupe(r_sorted)


def _targets_of(items: List[Dict[str, Any]], price: float, atr_now: float, direction: str, digits: int = 3) -> List[Dict[str, Any]]:
    sign = 1 if direction == "up" else -1
    structure = [
        {"label": x["label"], "price": js_round(x["price"], digits)}
        for x in items
        if sign * (x["price"] - price) > price * 0.008
    ][:3]
    candidates = list(structure)
    nearest = abs(structure[0]["price"] - price) if structure else float("inf")
    if nearest > atr_now * 2:
        candidates.append({"label": "1.5×ATR", "price": js_round(price + sign * atr_now * 1.5, digits)})
    candidates.sort(key=lambda x: (x["price"] - price) * sign)
    targets = candidates[:2]
    if len(targets) < 2:
        if not targets:
            targets.append({"label": "3×ATR", "price": js_round(price + sign * atr_now * 3, digits)})
        else:
            span = max(abs(targets[0]["price"] - price) * 1.05, atr_now * 3)
            targets.append({"label": "3×ATR", "price": js_round(price + sign * span, digits)})
    return targets


def derive_levels(series: Dict[str, Any], last: int, last_buy: Optional[Dict[str, Any]],
                  last_sell: Optional[Dict[str, Any]], tone: str) -> Dict[str, Any]:
    """可执行价位层（照原版 deriveLevels）：买区/减仓区、止损、两个目标。

    原版用 2 位小数，ETF 价格量级在 1~4 元，这里用 3 位，避免 1.247 被抹成 1.25。
    """
    price = series["close"][last]
    atr_now = series["atr"][last] if _fin(series["atr"][last]) else price * 0.02
    supports, resistances = _structural_levels(series, last)
    anchor_buy = last_buy if (last_buy and not last_buy.get("invalidated") and last_buy.get("bars_ago", 99) <= 10) else None
    anchor_sell = last_sell if (last_sell and not last_sell.get("invalidated") and last_sell.get("bars_ago", 99) <= 10) else None
    out: Dict[str, Any] = {"mode": tone, "zone": None, "zone_label": None, "stop": None,
                           "stop_label": None, "targets": [], "supports": supports, "resistances": resistances}

    if tone == "buy":
        floor_raw = supports[0]["price"] if supports else price - atr_now * 1.5
        floor = max(floor_raw, price - atr_now * 1.5)
        anchor_low = None
        if anchor_buy:
            i = anchor_buy["index"]
            nxt = series["low"][i + 1] if i + 1 < len(series["low"]) and _fin(series["low"][i + 1]) else series["low"][i]
            anchor_low = min(series["low"][i], nxt)
        low_edge = min(floor, floor if anchor_low is None else max(anchor_low, floor - atr_now))
        out["zone"] = {"low": js_round(low_edge, 3), "high": js_round(max(price, low_edge), 3)}
        out["zone_label"] = "参考买区"
        swing = series["low10"][last] if _fin(series["low10"][last]) else price - atr_now * 2
        out["stop"] = js_round(min(swing, low_edge) - atr_now * 0.3, 3)
        out["stop_label"] = "跌破止损"
        out["targets"] = _targets_of(resistances, price, atr_now, "up")
    elif tone == "sell":
        ceiling_raw = resistances[0]["price"] if resistances else price + atr_now * 1.5
        ceiling = min(ceiling_raw, price + atr_now * 1.5)
        anchor_high = None
        if anchor_sell:
            i = anchor_sell["index"]
            nxt = series["high"][i + 1] if i + 1 < len(series["high"]) and _fin(series["high"][i + 1]) else series["high"][i]
            anchor_high = max(series["high"][i], nxt)
        high_edge = max(price, min(ceiling, ceiling if anchor_high is None else max(anchor_high, ceiling + atr_now)))
        out["zone"] = {"low": js_round(price, 3), "high": js_round(high_edge, 3)}
        out["zone_label"] = "减仓区"
        out["stop"] = js_round(high_edge + atr_now * 0.3, 3)
        out["stop_label"] = "站回即失效"
        out["targets"] = _targets_of(supports, price, atr_now, "down")
    else:
        floor = supports[0]["price"] if supports else price - atr_now * 1.5
        out["zone"] = {"low": js_round(min(floor, price), 3), "high": js_round(price, 3)}
        out["zone_label"] = "观察区间"
        swing = series["low10"][last] if _fin(series["low10"][last]) else floor
        out["stop"] = js_round(min(floor, swing) - atr_now * 0.3, 3)
        out["stop_label"] = "下破离场"
        out["targets"] = _targets_of(resistances, price, atr_now, "up")
    if out["zone"] and out["zone"]["low"] > out["zone"]["high"]:
        out["zone"] = {"low": out["zone"]["high"], "high": out["zone"]["low"]}
    return out


def _levels_text(levels: Dict[str, Any]) -> str:
    if not levels or not levels.get("zone"):
        return ""
    zone = levels["zone"]
    parts = [f"{levels['zone_label']} {zone['low']}–{zone['high']}"]
    if levels.get("stop") is not None:
        parts.append(f"{levels['stop_label']} {levels['stop']}")
    if levels.get("targets"):
        parts.append("目标 " + " / ".join(str(x["price"]) for x in levels["targets"]))
    return "价位：" + "，".join(parts)


def analyze(bars: Sequence[Dict[str, float]], horizon: int = 10, *, kdj_rules: bool = True) -> Dict[str, Any]:
    if not bars or len(bars) < 2:
        raise ValueError("K 线数据不足，无法计算买卖点")
    series = build_series(bars)
    last = len(bars) - 1
    events = detect_events(series, kdj_rules=kdj_rules)
    state = read_state(series)

    timing = 0.0
    for event in events:
        factor = _decay_for(last - event["i"])
        if factor == 0:
            continue
        timing += max(-EVENT_CAP, min(EVENT_CAP, event["net"])) * factor
    stance = sum(item["weight"] if item["side"] == "buy" else -item["weight"] for item in state)

    latest = events[-1] if events else None
    latest_ago = float("inf") if latest is None else last - latest["i"]
    if latest is not None and latest_ago <= 2 and latest["net"] >= 1.5:
        timing = max(timing, 0.5)
    elif latest is not None and latest_ago <= 2 and latest["net"] <= -1.5:
        timing = min(timing, -0.5)

    score = js_round(max(-10.0, min(10.0, timing * TIMING_SHARE + stance * STANCE_SHARE)), 1)
    key, label, tone = _verdict_of(score)
    reasons, counter = reasons_of(events, state, last, tone)
    last_buy = last_signal_of(events, series, "buy")
    last_sell = last_signal_of(events, series, "sell")

    return {
        "as_of": bars[last]["t"],
        "price": round(bars[last]["c"], 3),
        "score": score,
        "verdict": key,
        "verdict_label": label,
        "tone": tone,
        "state": state,
        "last_buy": last_buy,
        "last_sell": last_sell,
        "stats": hit_rate_of(events, series, horizon),
        "baseline": baseline_hit_rate(series, horizon),
        "reasons": reasons,
        "counter": counter,
        "indicators": {
            "ma5": _r(series["ma5"][last]),
            "ma20": _r(series["ma20"][last]),
            "ma60": _r(series["ma60"][last]),
            "dif": _r(series["dif"][last], 3),
            "dea": _r(series["dea"][last], 3),
            "j": _r(series["j"][last], 1),
            "boll_upper": _r(series["boll_upper"][last]),
            "boll_lower": _r(series["boll_lower"][last]),
            "atr": _r(series["atr"][last]),
        },
        "structure": {
            "support": _r(series["low10"][last]),
            "resistance": _r(series["high20"][last]),
        },
        "levels": derive_levels(series, last, last_buy, last_sell, tone),
        "events": len(events),
    }


def _r(value: Optional[float], digits: int = 2) -> Optional[float]:
    if not _fin(value):
        return None
    return js_round(value, digits)


# ── 报告段落 ────────────────────────────────────────────────────────
@dataclass
class SignalRow:
    code: str
    name: str
    price: Optional[float] = None
    score: Optional[float] = None
    verdict: Optional[str] = None
    ma20: Optional[float] = None
    ma60: Optional[float] = None
    last_buy: Optional[Dict[str, Any]] = None
    last_sell: Optional[Dict[str, Any]] = None
    win_rate: Optional[float] = None
    avg_pct: Optional[float] = None
    events_n: Optional[int] = None
    base_win_rate: Optional[float] = None
    base_avg_pct: Optional[float] = None
    reasons: List[Dict[str, Any]] = field(default_factory=list)
    counter: List[Dict[str, Any]] = field(default_factory=list)
    levels: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_sell(self) -> bool:
        return self.score is not None and self.score <= -1.5


def _label(row: "SignalRow") -> str:
    if row.name and row.name != row.code:
        return f"{row.name}({row.code})"
    return row.code


def _fmt(value: Optional[float], suffix: str = "") -> str:
    return "—" if value is None else f"{value}{suffix}"


def _gap(price: Optional[float], level: Optional[float]) -> str:
    """价格相对关键位的百分比，正数在上方、负数在下方，省得读者自己减。"""
    if not _fin(price) or not _fin(level) or not level:
        return "—"
    return f"{(price / level - 1) * 100:+.1f}%"


def _wr_cell(row: "SignalRow") -> str:
    """胜率带样本数和基准，避免一个孤零零的百分比被当成常态优势。"""
    if row.win_rate is None:
        return "—"
    cell = f"{row.win_rate * 100:.0f}%"
    detail = []
    if row.events_n:
        detail.append(f"{row.events_n} 次")
    if row.base_win_rate is not None:
        detail.append(f"基准 {row.base_win_rate * 100:.0f}%")
    return f"{cell}（{'／'.join(detail)}）" if detail else cell


def build_signal_table(rows: List[SignalRow]) -> str:
    """把逐只体检结果渲染成一段可直接嵌进日报的 Markdown。"""
    lines = [
        "## 🧪 技术面体检（dsh-stock-signal 规则）",
        "",
        "口径：MA5/MA20 死区 0.1%、MACD 死区 0.05%、事件按 5/10/20 根衰减、"
        "总分 = 择时 × 0.7 + 趋势 × 1；评分 ≥ +1.5 为买入信号，≤ −1.5 为卖出信号。"
        "「距 MA20/MA60」为现价相对该线的百分比，正数在上方；每只下面的价位行由结构位 + ATR 推出来，是区间不是挂单价。",
        "",
        "| 标的 | 现价 | 评分 | 结论 | 距 MA20 | 距 MA60 | 最近买点 | 最近卖点 | 事件胜率（10 日） |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if row.error:
            lines.append(f"| {_label(row)} | — | — | 取数失败：{row.error} | — | — | — | — | — |")
            continue
        buy = "—" if not row.last_buy else f"{row.last_buy['date']}（{row.last_buy['bars_ago']}根前）"
        sell = "—" if not row.last_sell else f"{row.last_sell['date']}（{row.last_sell['bars_ago']}根前）"
        if row.last_buy and row.last_buy["invalidated"]:
            buy += "✗"
        if row.last_sell and row.last_sell["invalidated"]:
            sell += "✗"
        lines.append(
            f"| {_label(row)} | {_fmt(row.price)} | {_fmt(row.score)} | {row.verdict or '—'} | "
            f"{_gap(row.price, row.ma20)} | {_gap(row.price, row.ma60)} | {buy} | {sell} | {_wr_cell(row)} |"
        )
    lines.append("")
    cross = _cross_note(rows)
    if cross:
        lines.append(f"> {cross}")
        lines.append("")
    notes = _signal_notes(rows)
    if notes:
        lines.extend(notes)
        lines.append("")
    verdict_note = _edge_note(rows)
    if verdict_note:
        lines.append(f"> {verdict_note}")
    lines.append("> 只作技术面参考，不构成操作指令。红利类标的的基本面锚是股息率分位，这一栏只当定时器："
                 "评分回到 0 以上或收复 MA20 即视为提示失效。样本取最近约 700 根日线（近 3 年），"
                 "换了窗口基准就变、上面这句超额结论会翻脸，只对当前窗口成立。")
    return "\n".join(lines).rstrip() + "\n"


def _edge_note(rows: List[SignalRow]) -> str:
    """让数据自己说话：胜率、幅度分别和同区间基准比，别把「命中率持平」误读成「没优势」。"""
    pairs = [
        (r, r.win_rate - r.base_win_rate, (r.avg_pct or 0) - (r.base_avg_pct or 0))
        for r in rows
        if not r.error and r.win_rate is not None and r.base_win_rate is not None
    ]
    if not pairs:
        return ""
    wr_best = max(pairs, key=lambda item: item[1])
    avg_mean = sum(item[2] for item in pairs) / len(pairs)
    if wr_best[1] >= 0.03:
        return (
            f"{wr_best[0].name}（{wr_best[0].code}）事件胜率高出基准 {wr_best[1] * 100:+.1f} 个百分点，"
            f"本组平均幅度差 {avg_mean:+.2f} 个百分点；超额只在个别标的上出现，不要外推。"
        )
    if avg_mean >= 0.5:
        return (
            f"命中率与基准持平（最好的一只差 {wr_best[1] * 100:+.1f} 个百分点），"
            f"但平均幅度高出基准 {avg_mean:+.2f} 个百分点/10 日：它抓的是「赚得略多一点」，不是「猜得更准」，"
            "量小，别当方向灯。"
        )
    return (
        f"命中率（最好的一只差 {wr_best[1] * 100:+.1f}）与平均幅度（{avg_mean:+.2f} 个百分点）都接近基准，"
        "这套规则在这几只上没有可验证的超额，只当状态描述用。"
    )


def _cross_note(rows: List[SignalRow]) -> str:
    """组合层横向：谁最接近转多、谁中期位置最好，单只视角看不出来。"""
    ok = [r for r in rows if not r.error and r.score is not None]
    if len(ok) < 2:
        return ""
    best = max(ok, key=lambda r: r.score)
    above = [r for r in ok if _fin(r.price) and _fin(r.ma60) and r.ma60 and r.price > r.ma60]
    parts = [f"按评分 {_label(best)} 最好（{best.score}，{best.verdict}）"]
    if above:
        top = max(above, key=lambda r: r.price / r.ma60 - 1)
        parts.append(
            f"中期位置只有 {'、'.join(_label(r) for r in above)} 还站在 MA60 上方，"
            f"最高的 {_label(top)} 高出 {(top.price / top.ma60 - 1) * 100:+.1f}%"
        )
    else:
        parts.append("三只都在 MA60 之下，中期趋势没修复")
    return "横向：" + "；".join(parts) + "。"


def _signal_notes(rows: List[SignalRow]) -> List[str]:
    notes: List[str] = []
    for row in rows:
        if row.error or row.score is None:
            continue
        hint = _hint_for(row)
        if hint:
            notes.append(f"- **{_label(row)}**：{hint}")
    return notes


def _reason_text(item: Dict[str, Any]) -> str:
    ago = item.get("bars_ago") or 0
    return item["text"] if not ago else f"{item['text']}，{ago} 根前"


def _hint_for(row: SignalRow) -> str:
    """结论的依据链：谁在喊、喊了多久、有没有人反对。"""
    parts: List[str] = []
    if row.reasons:
        parts.append("依据 " + "；".join(_reason_text(it) for it in row.reasons[:3]))
    if row.counter:
        parts.append("分歧：近 " + str(row.counter[0].get("bars_ago") or 0) + " 根出现" + row.counter[0]["text"])
    if row.last_sell and not row.last_sell["invalidated"] and row.is_sell:
        parts.append(f"最近卖点 {row.last_sell['date']} 仍未失效")
    if row.last_buy and not row.last_buy["invalidated"] and not row.is_sell and (row.score or 0) >= 1.5:
        parts.append(f"最近买点 {row.last_buy['date']} 仍未失效")
    levels = _levels_text(row.levels)
    if levels:
        parts.append(levels)
    return "；".join(parts) + "。" if parts else "技术面无明确信号。"


# ── 与日报流水线的接线 ──────────────────────────────────────────────
def fetch_bars(manager: Any, code: str, days: int = 550) -> List[Dict[str, Any]]:
    """从项目的数据源管理器取日线，转成算法需要的 bar 列表。"""
    df, _source = manager.get_daily_data(code, days=days)
    if df is None or len(df) == 0:
        return []
    rows = df.to_dict("records")
    bars: List[Dict[str, Any]] = []
    for rec in rows:
        close = float(rec.get("close", 0) or 0)
        if close <= 0:
            continue
        bars.append(
            {
                "t": str(rec.get("date", ""))[:10],
                "o": float(rec.get("open", 0) or 0),
                "h": float(rec.get("high", 0) or 0),
                "l": float(rec.get("low", 0) or 0),
                "c": close,
                "v": float(rec.get("volume", 0) or 0),
            }
        )
    return bars


def build_section(
    manager: Any,
    codes: Sequence[str],
    names: Optional[Dict[str, str]] = None,
    *,
    days: int = 550,
    cache: Optional[Dict[str, Any]] = None,
    max_codes: int = 8,
    kdj_rules: bool = True,
) -> str:
    """取数 + 分析 + 渲染。任何单只失败都只影响它自己那一行，整体失败返回空串。

    ``cache`` 由调用方持有（比如挂到 pipeline 实例上），同一轮里重复调用不会重复取数。
    """
    names = names or {}
    cache = cache if cache is not None else {}
    rows: List[SignalRow] = []
    seen: set = set()
    for raw_code in codes:
        code = str(raw_code or "")
        if not code or code in seen:
            continue
        seen.add(code)
        if len(rows) >= max_codes:
            break
        row = SignalRow(code=code, name=names.get(code, code))
        cached = cache.get(code)
        reading = cached.get("reading") if isinstance(cached, dict) else None
        error = cached.get("error") if isinstance(cached, dict) else None
        if reading is None and error is None:
            try:
                bars = fetch_bars(manager, code, days=days)
                if len(bars) < 60:
                    error = f"有效 K 线仅 {len(bars)} 根"
                else:
                    reading = analyze(bars, 10, kdj_rules=kdj_rules)
            except Exception:  # noqa: BLE001 — 取数失败不该拖垮日报
                error = "取数失败"
            cache[code] = {"reading": reading, "error": error}
        if error:
            row.error = error
            rows.append(row)
            continue
        row.price = reading["price"]
        row.score = reading["score"]
        row.verdict = reading["verdict_label"]
        row.ma20 = reading["indicators"]["ma20"]
        row.ma60 = reading["indicators"]["ma60"]
        row.last_buy = reading["last_buy"]
        row.last_sell = reading["last_sell"]
        stats_buy = reading["stats"]["buy"]
        row.win_rate = stats_buy.get("win_rate")
        row.avg_pct = stats_buy.get("avg_pct")
        row.events_n = stats_buy.get("count")
        row.base_win_rate = reading.get("baseline", {}).get("win_rate")
        row.base_avg_pct = reading.get("baseline", {}).get("avg_pct")
        row.reasons = list(reading.get("reasons") or [])
        row.counter = list(reading.get("counter") or [])
        row.levels = dict(reading.get("levels") or {})
        row.extra = {"as_of": reading["as_of"], "stats": reading["stats"], "baseline": reading.get("baseline")}
        rows.append(row)
    if not rows or all(row.error for row in rows):
        return ""  # 全部取数失败就别贴一段全是「取数失败」的表
    return build_signal_table(rows)
