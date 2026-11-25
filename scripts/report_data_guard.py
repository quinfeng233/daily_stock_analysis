#!/usr/bin/env python3
"""报告数字校验：把 market_review 报告里的指数表格，与 Baostock 真实收盘逐格比对。

用法：
    python scripts/verify_report_data.py            # 只校验、只写校验文件
    python scripts/verify_report_data.py --notify   # 校验不通过时额外发一封告警邮件

设计原则：
- 只比对「指数表格」里的收盘点位与涨跌幅，这两项最容易出现模型幻觉。
- 容差：点位差 <= max(1.0, 0.05% × 点位)，涨跌幅差 <= 0.2 个百分点。
- 无论通过与否都以退出码 0 结束，不阻塞工作流；异常写进 reports/data_verification_*.md。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import smtplib
import ssl
import sys
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

TZ = timezone(timedelta(hours=8))

INDEX_MAP = {
    "上证指数": "sh.000001",
    "上证50": "sh.000016",
    "沪深300": "sh.000300",
    "科创50": "sh.000688",
    "中证500": "sh.000905",
    "深证成指": "sz.399001",
    "创业板指": "sz.399006",
    "北证50": "bj.899050",
}

CLOSE_TOL_ABS = 1.0
CLOSE_TOL_REL = 0.0005
PCT_TOL = 0.2


def latest_market_review(reports_dir: Path) -> Path | None:
    files = sorted(reports_dir.glob("market_review_*.md"))
    return files[-1] if files else None


def parse_table(md_text: str) -> dict[str, dict]:
    """从 markdown 表格里抽出 {指数名: {close, pct}}。"""
    rows: dict[str, dict] = {}
    for line in md_text.splitlines():
        if not line.strip().startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 3:
            continue
        name = cells[0].replace("*", "").strip()
        if name not in INDEX_MAP:
            continue
        try:
            close = float(re.sub(r"[^\d.\-]", "", cells[1]))
        except ValueError:
            continue
        pct_raw = cells[2]
        pct_match = re.search(r"(-?\d+(?:\.\d+)?)\s*%", pct_raw)
        if not pct_match:
            continue
        rows[name] = {"close": close, "pct": float(pct_match.group(1))}
    return rows


def _tencent_code(code: str) -> str:
    """sh.000001 -> sh000001"""
    return code.replace(".", "")


def fetch_real_tencent(codes: list[str]) -> dict[str, dict]:
    """腾讯行情接口（无需登录，境外 runner 通常可访问）。"""
    import urllib.request

    url = "https://qt.gtimg.cn/q=" + ",".join(_tencent_code(c) for c in codes)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("gbk", errors="ignore")

    out: dict[str, dict] = {}
    for line in raw.splitlines():
        if "=" not in line:
            continue
        var, payload = line.split("=", 1)
        tc = var.strip().replace("v_", "")
        fields = payload.strip().strip('";').split("~")
        if len(fields) < 6:
            continue
        try:
            close = float(fields[3])
            pre = float(fields[4])
        except ValueError:
            continue
        pct = ((close - pre) / pre * 100) if pre else 0.0
        for code in codes:
            if _tencent_code(code) == tc:
                out[code] = {"date": fields[30][:8] if len(fields) > 30 else "", "close": close, "pct": pct}
    return out


def fetch_real(codes: list[str]) -> dict[str, dict]:
    try:
        got = fetch_real_tencent(codes)
        if got:
            print(f"   真实行情来源：腾讯行情（{len(got)}/{len(codes)} 个指数）")
            return got
    except Exception as exc:  # noqa: BLE001
        print(f"   ⚠️ 腾讯行情不可用，转用 Baostock：{exc}")

    import baostock as bs

    out: dict[str, dict] = {}
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed: {lg.error_msg}")
    try:
        today = datetime.now(TZ).strftime("%Y-%m-%d")
        start = (datetime.now(TZ) - timedelta(days=15)).strftime("%Y-%m-%d")
        for code in codes:
            rs = bs.query_history_k_data_plus(
                code,
                "date,close,preclose,amount",
                start_date=start,
                end_date=today,
                frequency="d",
                adjustflag="3",
            )
            if rs.error_code != "0":
                continue
            last = None
            while rs.next():
                last = rs.get_row_data()
            if not last or not last[1]:
                continue
            close = float(last[1])
            pre = float(last[2]) if last[2] else 0.0
            pct = ((close - pre) / pre * 100) if pre else 0.0
            out[code] = {"date": last[0], "close": close, "pct": pct}
    finally:
        bs.logout()
    return out


def compare(reported: dict[str, dict], real: dict[str, dict]) -> list[dict]:
    issues: list[dict] = []
    for name, rep in reported.items():
        code = INDEX_MAP[name]
        act = real.get(code)
        if not act:
            issues.append({"index": name, "issue": "真实数据缺失（无法校验）", "reported": rep, "actual": None})
            continue
        tol = max(CLOSE_TOL_ABS, abs(act["close"]) * CLOSE_TOL_REL)
        if abs(rep["close"] - act["close"]) > tol:
            issues.append({"index": name, "issue": "收盘点位不符", "reported": rep, "actual": act})
        if abs(rep["pct"] - act["pct"]) > PCT_TOL:
            issues.append({"index": name, "issue": "涨跌幅不符", "reported": rep, "actual": act})
    return issues


def send_alert(issues: list[dict], report_name: str) -> bool:
    sender = os.getenv("EMAIL_SENDER", "").strip()
    password = os.getenv("EMAIL_PASSWORD", "").strip()
    receivers = [r.strip() for r in os.getenv("EMAIL_RECEIVERS", "").split(",") if r.strip()]
    if not (sender and password and receivers):
        print("⚠️ 邮件配置不全，跳过告警邮件")
        return False

    lines = [f"报告文件：{report_name}", "", "以下数字与真实收盘行情不符：", ""]
    for it in issues:
        act = it["actual"] or {}
        lines.append(
            f"- {it['index']}：{it['issue']}｜报告 {it['reported']['close']}"
            f"（{it['reported']['pct']:+.2f}%）"
            f"｜真实 {act.get('close', '缺失')}（{act.get('pct', 0):+.2f}%）"
        )
    lines += ["", "说明：报告由模型撰写，数据源在境外网络下可能拿不到全部行情。",
              "收到本邮件时，请以下列行情软件的数字为准，切勿直接采用报告表格。"]

    msg = EmailMessage()
    msg["Subject"] = f"⚠️数据校验不通过｜{report_name}"
    msg["From"] = sender
    msg["To"] = ", ".join(receivers)
    msg.set_content("\n".join(lines))

    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.qq.com", 465, context=ctx, timeout=30) as s:
        s.login(sender, password)
        s.send_message(msg)
    print(f"✅ 告警邮件已发送：{receivers}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notify", action="store_true", help="校验不通过时发告警邮件")
    ap.add_argument("--reports-dir", default="reports")
    args = ap.parse_args()

    reports_dir = Path(args.reports_dir)
    review = latest_market_review(reports_dir)
    if review is None:
        print("⚪ 未找到大盘复盘报告，跳过校验")
        return 0

    reported = parse_table(review.read_text(encoding="utf-8"))
    if not reported:
        print(f"⚪ {review.name} 里没有可解析的指数表格，跳过校验")
        return 0

    print(f"📄 校验对象：{review.name}")
    print("   解析到指数：" + "、".join(reported.keys()))

    try:
        real = fetch_real(list({INDEX_MAP[n] for n in reported}))
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️ 拉取真实行情失败，本次跳过校验：{exc}")
        return 0

    issues = compare(reported, real)
    stamp = datetime.now(TZ).strftime("%Y%m%d")
    out_file = reports_dir / f"data_verification_{stamp}.md"

    if not issues:
        msg = f"# 数据校验通过\n\n- 报告：{review.name}\n- 校验时间：{datetime.now(TZ):%Y-%m-%d %H:%M}\n- 比对指数：{len(reported)} 个，全部一致\n"
        out_file.write_text(msg, encoding="utf-8")
        print("✅ 校验通过：表格数字与真实行情一致")
        return 0

    lines = [
        f"# ⚠️ 数据校验不通过：{review.name}",
        "",
        f"- 校验时间：{datetime.now(TZ):%Y-%m-%d %H:%M}",
        f"- 问题条目：{len(issues)}",
        "",
        "| 指数 | 问题 | 报告值 | 真实值 |",
        "|---|---|---|---|",
    ]
    for it in issues:
        act = it["actual"] or {}
        lines.append(
            f"| {it['index']} | {it['issue']} | {it['reported']['close']}（{it['reported']['pct']:+.2f}%） "
            f"| {act.get('close', '缺失')}（{act.get('pct', 0):+.2f}%） |"
        )
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"❌ 校验不通过，{len(issues)} 处不符，明细写入 {out_file}")
    for it in issues:
        print(f"   - {it['index']} {it['issue']}")

    if args.notify:
        try:
            send_alert(issues, review.name)
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ 告警邮件发送失败：{exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
